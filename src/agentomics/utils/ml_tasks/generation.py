from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
import tempfile

from agentomics.datasets.data_contract import INPUT_DIR_NAME, TRAIN_SPLIT, VALIDATION_SPLIT, validate_input_structure
from agentomics.datasets.generation_manifest import (
    PREDICTIONS_FILE_NAME,
    REFERENCES_FILE_NAME,
    REQUESTS_FILE_NAME,
    GenerationRequest,
    ManifestRecord,
    output_count,
    read_manifest,
    validate_output_counts,
    write_manifest,
)
from agentomics.datasets.generation_output_schema import validate_output_requirements, validate_output_values
from agentomics.datasets.generation_split import (
    GenerationSplit,
    read_generation_references,
    read_generation_requests,
    read_generation_split,
    read_request_selection,
    replace_with_generation_splits,
    request_selection_instructions,
)
from agentomics.runtime.filesystem import restore_host_ownership
from agentomics.utils.metrics import Metric
from agentomics.utils.ml_tasks.base import MLTask


_OUTPUT_FORMAT_INSTRUCTIONS = {
    "inline": "Store each generated sample inline as a JSON value.",
    "file": "Store each generated sample as a file and write its path relative to the prediction manifest.",
    "either": "Store each generated sample as an inline JSON value or a path relative to the prediction manifest.",
}


def _output_format(metadata: dict) -> str:
    output_format = metadata.get("output_format", "inline")
    if not isinstance(output_format, str) or output_format not in _OUTPUT_FORMAT_INSTRUCTIONS:
        raise ValueError("task_metadata.output_format must be inline, file, or either")
    if "output_schema" in metadata and output_format != "inline":
        raise ValueError("task_metadata.output_schema requires inline output_format")
    return output_format


@dataclass(frozen=True)
class GenerationScorer:
    """Score records with file paths resolved against their respective manifests."""

    default_metric: str
    metrics: dict[str, Metric]
    score: Callable[[GenerationSplit, dict[str, ManifestRecord]], dict[str, float]]
    validate_split: Callable[[GenerationSplit], None]
    supports_file_predictions: bool = True


def _validate_exact_match_split(split: GenerationSplit) -> None:
    references = split.references
    if any(reference.path is not None for reference in references.values()):
        raise ValueError(f"{split.directory}: exact_match requires inline reference values")
    referenced_ids = {reference.request_id for reference in references.values()}
    for request_id in sorted(split.requests.keys() - referenced_ids):
        raise ValueError(f"{split.directory}: exact_match requires a reference for request {request_id!r}")


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _exact_match(split: GenerationSplit, predictions: dict[str, ManifestRecord]) -> float:
    if any(record.path is not None for records in (split.references, predictions) for record in records.values()):
        raise ValueError("exact_match requires inline reference and prediction values")
    references = defaultdict(list)
    for record in split.references.values():
        references[record.request_id].append(record.value)
    matches = defaultdict(list)
    for record in predictions.values():
        matches[record.request_id].append(any(
            _json_equal(record.value, reference) for reference in references[record.request_id]
        ))
    return sum(sum(group) / len(group) for group in matches.values()) / len(split.requests)


def _score_exact_match(split: GenerationSplit, predictions: dict[str, ManifestRecord]) -> dict[str, float]:
    return {"EXACT_MATCH": _exact_match(split, predictions)}


GENERATION_SCORERS: dict[str, GenerationScorer] = {
    "exact_match": GenerationScorer(
        default_metric="EXACT_MATCH",
        metrics={"EXACT_MATCH": Metric(_exact_match, needs_probabilities=False, higher_is_better=True)},
        score=_score_exact_match,
        validate_split=_validate_exact_match_split,
        supports_file_predictions=False,
    ),
}


class GenerationTask(MLTask):
    """Generate outputs for each request, scored by the scorer that `task_metadata["scorer"]` names."""

    name = "generation"
    reference_filename = REFERENCES_FILE_NAME
    prediction_filename = PREDICTIONS_FILE_NAME

    def metrics(self) -> dict[str, Metric]:
        return {name: metric for scorer in GENERATION_SCORERS.values() for name, metric in scorer.metrics.items()}

    def validation_metrics(self, task_metadata: dict) -> tuple[str, dict[str, Metric]]:
        scorer = self._get_scorer(task_metadata)
        return scorer.default_metric, scorer.metrics

    @staticmethod
    def _get_scorer(task_metadata: dict) -> GenerationScorer:
        name = task_metadata.get("scorer")
        if not isinstance(name, str) or name not in GENERATION_SCORERS:
            choices = ", ".join(GENERATION_SCORERS)
            raise ValueError(f"task_metadata.scorer must name a registered generation scorer ({choices})")
        return GENERATION_SCORERS[name]

    def _prepare_metadata(self, task_metadata: dict) -> dict:
        if not isinstance(task_metadata, dict):
            raise ValueError("task_metadata must be a JSON object")
        scorer = self._get_scorer(task_metadata)
        output_format = _output_format(task_metadata)
        if output_format != "inline" and not scorer.supports_file_predictions:
            raise ValueError(f"{task_metadata['scorer']} requires inline output_format")
        validate_output_requirements(task_metadata)
        return {**task_metadata, "output_count": output_count(task_metadata.get("output_count", 1))}

    def _validate_split(self, split_dir: Path, task_metadata: dict) -> GenerationSplit:
        split = read_generation_split(split_dir)
        self._get_scorer(task_metadata).validate_split(split)
        return split

    def _read_predictions(
        self, requests: dict[str, GenerationRequest], predictions_path: Path, task_metadata: dict,
    ) -> dict[str, ManifestRecord]:
        predictions = read_manifest(predictions_path, allow_file_payloads=True)
        validate_output_counts(requests, predictions, task_metadata["output_count"])
        validate_output_values(predictions.values(), task_metadata)
        output_format = _output_format(task_metadata)
        for record in predictions.values():
            if output_format == "inline" and record.path is not None:
                raise ValueError(f"sample {record.id!r} must have an inline value")
            if output_format == "file" and record.path is None:
                raise ValueError(f"sample {record.id!r} must have a file path")
        return predictions

    def prepare_splits(
        self, source_splits: dict[str, Path], destination_dir: Path, task_metadata: dict,
        *, input_structure: list[str], fit: bool, options: dict, copy_input: bool = False,
    ) -> tuple[dict[str, int], dict]:
        task_metadata = self._prepare_metadata(task_metadata)
        splits = {name: self._validate_split(path, task_metadata) for name, path in source_splits.items()}
        for split in splits.values():
            validate_input_structure(split.directory / INPUT_DIR_NAME, input_structure)
        if TRAIN_SPLIT in splits and VALIDATION_SPLIT in splits:
            overlaps = splits[TRAIN_SPLIT].requests.keys() & splits[VALIDATION_SPLIT].requests.keys()
            if overlaps:
                raise ValueError(f"Train and validation requests have overlapping IDs: {sorted(overlaps)[:10]}")
        destination_dir.mkdir(parents=True, exist_ok=True)
        replace_with_generation_splits(
            {destination_dir / name: (split, set(split.requests)) for name, split in splits.items()}, destination_dir,
        )
        return {f"{name}_rows": len(split.requests) for name, split in splits.items()}, task_metadata

    def prepare_inference_split(
        self, input_path: Path, staging_dir: Path, task_metadata: dict, *, label_column: str | None,
    ) -> Path:
        self._prepare_metadata(task_metadata)
        split_dir = super().prepare_inference_split(input_path, staging_dir, task_metadata, label_column=label_column)
        # Fail before the model runs: the requests, and the references when present, must be valid.
        if (split_dir / self.reference_filename).exists():
            self._validate_split(split_dir, task_metadata)
        else:
            read_generation_requests(split_dir / INPUT_DIR_NAME)
        return split_dir

    def validate_predictions(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> None:
        self._read_predictions(read_generation_requests(split_dir / INPUT_DIR_NAME), predictions_path, task_metadata)

    @contextmanager
    def stage_prediction_output(self, output_path: Path) -> Iterator[Path]:
        with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
            staged = Path(directory) / output_path.name
            yield staged
            if staged.is_symlink():
                raise ValueError(f"{staged}: prediction manifest must be a regular file")
            if not staged.is_file():
                return

            records = read_manifest(staged, allow_file_payloads=True)
            payloads = {record.path for record in records.values() if record.path is not None}
            if not payloads:
                staged.replace(output_path)
                return

            payload_dir = Path(tempfile.mkdtemp(prefix=f"{output_path.stem}_files_", dir=output_path.parent))
            try:
                for path in payloads:
                    destination = payload_dir / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(staged.parent / path, destination)
                write_manifest(staged, [
                    record if record.path is None else replace(record, path=Path(payload_dir.name) / record.path)
                    for record in records.values()
                ])
                restore_host_ownership(payload_dir)
                staged.replace(output_path)
            except BaseException:
                shutil.rmtree(payload_dir)
                raise

    def private_reference_paths(self, references_path: Path) -> tuple[Path, ...]:
        return (references_path, *(
            references_path.parent / record.path
            for record in read_generation_references(references_path).values()
            if record.path is not None
        ))

    def score_predictions(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> dict[str, float]:
        split = self._validate_split(split_dir, task_metadata)
        predictions = self._read_predictions(split.requests, predictions_path, task_metadata)
        split = replace(
            split,
            requests=_resolve_payload_paths(split.requests, split_dir / INPUT_DIR_NAME),
            references=_resolve_payload_paths(split.references, split_dir),
        )
        predictions = _resolve_payload_paths(predictions, predictions_path.parent)
        return self._get_scorer(task_metadata).score(split, predictions)

    def count_split_samples(self, split_dir: Path) -> int | None:
        input_dir = split_dir / INPUT_DIR_NAME
        return len(read_generation_requests(input_dir)) if (input_dir / REQUESTS_FILE_NAME).is_file() else None

    def validate_and_read_split_ids(
        self, split_dirs: dict[str, Path], agent_written: set[Path],
        *, dataset_dir: Path, step_dir: Path, task_metadata: dict,
    ) -> dict[str, set[str]]:
        split_ids = {
            name: read_request_selection(path, step_dir) if path in agent_written
            else set(self._validate_split(path, task_metadata).requests)
            for name, path in split_dirs.items()
        }
        if split_dirs[TRAIN_SPLIT] in agent_written:
            all_ids = set(self._validate_split(dataset_dir / TRAIN_SPLIT, task_metadata).requests)
            if split_ids[TRAIN_SPLIT] | split_ids[VALIDATION_SPLIT] != all_ids:
                raise ValueError("Train and validation selections must partition the original requests")
        return split_ids

    def write_agent_splits(
        self, agent_written: set[Path], *, dataset_dir: Path, step_dir: Path, task_metadata: dict,
    ) -> None:
        source = self._validate_split(dataset_dir / TRAIN_SPLIT, task_metadata)
        replace_with_generation_splits(
            {path: (source, read_request_selection(path, step_dir)) for path in agent_written}, step_dir,
        )

    def split_layout_description(self) -> str:
        return (
            f"Each split contains {INPUT_DIR_NAME}/{REQUESTS_FILE_NAME} and {self.reference_filename} "
            f"alongside {INPUT_DIR_NAME}/. "
            "Each request has a unique id and optional input, condition and output_count. "
            "Each input or condition contains exactly one of value (inline JSON) or path (relative to input/). "
            "If both are absent, generate unconditionally. References link to requests by request_id "
            "and store value or path directly. Reference files must stay outside input/."
        )

    def split_artifact_instructions(self, train_split_path: Path, *, mini_train_only: bool) -> str:
        instructions = request_selection_instructions(train_split_path)
        if mini_train_only:
            return instructions
        return (
            f"{instructions}\n"
            "Partition the original request IDs into disjoint train and validation sets. "
            "Select mini_train request IDs from the new train split."
        )

    def inference_output_description(self, metadata: dict) -> str:
        constraints = {
            key: value for key, value in metadata.items()
            if key.startswith("output_") and key not in {"output_count", "output_format"}
        }
        output_format = _output_format(metadata)
        payload_instructions = _OUTPUT_FORMAT_INSTRUCTIONS[output_format]
        if output_format != "inline":
            payload_instructions += " Write payload files into the manifest directory or one of its subdirectories."
        return (
            "Write a JSON Lines manifest, with an explicit unique string id and request_id on every output. "
            f"Read request IDs from {INPUT_DIR_NAME}/{REQUESTS_FILE_NAME} and honor each request's output_count, "
            f"using {metadata['output_count']} as the default. "
            + payload_instructions
            + (f" Follow these output constraints: {constraints}." if constraints else "")
        )

    def validate_collection_classes(self, classes: list[str] | None) -> None:
        raise ValueError("Data collection does not support generation datasets")


def _resolve_payload_paths[T: GenerationRequest | ManifestRecord](
    records: dict[str, T], directory: Path,
) -> dict[str, T]:
    return {key: record.resolved(directory) for key, record in records.items()}
