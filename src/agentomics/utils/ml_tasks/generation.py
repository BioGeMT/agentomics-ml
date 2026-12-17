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
    Payload,
    output_count,
    parse_output_format,
    read_manifest,
    validate_output_counts,
    write_manifest,
)
from agentomics.datasets.generation_output_schema import validate_output_requirements, validate_output_values
from agentomics.datasets.generation_split import (
    GenerationSplit,
    SplitMode,
    detect_selection_split_mode,
    flexible_selection_instructions,
    infer_split_mode,
    parse_split_mode,
    read_generation_references,
    read_generation_requests,
    read_generation_split,
    read_request_selection,
    read_sample_selection,
    replace_with_generation_splits,
    request_selection_instructions,
    sample_selection_instructions,
    select_generation_subset,
)
from agentomics.runtime.filesystem import get_file_hash, remove_path
from agentomics.utils.metrics import Metric
from agentomics.utils.ml_tasks.base import MLTask
from agentomics.utils.ml_tasks.generation_distribution import (
    DISTRIBUTION_METRICS,
    distribution_output_description,
    distribution_task_knowledge,
    prepare_distribution_metadata,
    score_distribution,
    validate_distribution_predictions,
    validate_distribution_split,
)


_OUTPUT_FORMAT_INSTRUCTIONS = {
    "inline": "Store each generated sample inline as a JSON value.",
    "file": "Store each generated sample as a file and write its path relative to the prediction manifest.",
    "either": "Store each generated sample as an inline JSON value or a path relative to the prediction manifest.",
}


def _output_format(metadata: dict) -> str:
    output_format = parse_output_format(metadata)
    if "output_schema" in metadata and output_format != "inline":
        raise ValueError("task_metadata.output_schema requires inline output_format")
    return output_format


@dataclass(frozen=True)
class GenerationScorer:
    """Score records with file paths resolved against their respective manifests."""

    default_metric: str
    metrics: dict[str, Metric]
    score: Callable[[GenerationSplit, dict[str, ManifestRecord], dict], dict[str, float]]
    validate_split: Callable[[GenerationSplit, dict], None]
    supports_file_predictions: bool = True
    prepare_metadata: Callable[[dict[str, GenerationSplit], dict, bool], dict] | None = None
    validate_predictions: Callable[
        [dict[str, GenerationRequest], dict[str, ManifestRecord], Path, dict], None
    ] | None = None
    task_knowledge: Callable[[dict], str] | None = None
    output_description: Callable[[dict], str] | None = None


def _validate_exact_match_split(split: GenerationSplit, task_metadata: dict) -> None:
    references = split.references
    if any(reference.path is not None for reference in references.values()):
        raise ValueError(f"{split.directory}: exact_match requires inline reference values")
    referenced_ids = {reference.request_id for reference in references.values()}
    for request_id in sorted(split.requests.keys() - referenced_ids):
        raise ValueError(f"{split.directory}: exact_match requires a reference for request {request_id!r}")
    validate_output_values(references.values(), task_metadata)


def _json_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_json_equal(value, right[key]) for key, value in left.items())
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _payloads_equal(left: Payload | None, left_dir: Path, right: Payload | None, right_dir: Path) -> bool:
    if left is None or right is None:
        return left is right
    if left.path is None and right.path is None:
        return _json_equal(left.value, right.value)
    if left.path is not None and right.path is not None:
        return get_file_hash(left_dir / left.path) == get_file_hash(right_dir / right.path)
    return False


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


def _score_exact_match(
    split: GenerationSplit, predictions: dict[str, ManifestRecord], task_metadata: dict,
) -> dict[str, float]:
    return {"EXACT_MATCH": _exact_match(split, predictions)}


GENERATION_SCORERS: dict[str, GenerationScorer] = {
    "exact_match": GenerationScorer(
        default_metric="EXACT_MATCH",
        metrics={"EXACT_MATCH": Metric(_exact_match, needs_probabilities=False, higher_is_better=True)},
        score=_score_exact_match,
        validate_split=_validate_exact_match_split,
        supports_file_predictions=False,
    ),
    "distribution": GenerationScorer(
        default_metric="MMD",
        metrics=DISTRIBUTION_METRICS,
        score=score_distribution,
        validate_split=validate_distribution_split,
        supports_file_predictions=True,
        prepare_metadata=prepare_distribution_metadata,
        validate_predictions=validate_distribution_predictions,
        task_knowledge=distribution_task_knowledge,
        output_description=distribution_output_description,
    ),
}


def _verify_owned_artifacts_dir(output_path: Path, artifacts_dir: Path) -> bool:
    """Verify destination safety and whether an existing artifacts directory belongs to `output_path`."""
    if output_path.is_symlink():
        raise ValueError(f"Prediction output path must not be a symlink: {output_path}")
    if output_path.is_dir():
        raise IsADirectoryError(output_path)
    if artifacts_dir.is_symlink():
        raise ValueError(f"Prediction artifacts directory must not be a symlink: {artifacts_dir}")
    if not artifacts_dir.exists():
        return False
    if not artifacts_dir.is_dir():
        raise ValueError(f"Prediction artifacts path must be a directory: {artifacts_dir}")
    if not output_path.is_file():
        raise ValueError(
            f"Refusing to remove existing artifacts directory without an owning manifest: {artifacts_dir}"
        )
    try:
        records = read_manifest(output_path)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"Refusing to remove existing artifacts directory for unreadable manifest {output_path}: {error}"
        ) from error
    artifacts_root = artifacts_dir.resolve()
    expected_files: set[Path] = set()
    for record in records.values():
        if record.path is None:
            continue
        resolved = (output_path.parent / record.path).resolve()
        if not resolved.is_relative_to(artifacts_root):
            raise ValueError(
                f"Refusing to remove artifacts directory: manifest {output_path} references payload outside {artifacts_dir}"
            )
        expected_files.add(resolved)
    actual_files: set[Path] = set()
    for entry in artifacts_dir.rglob("*"):
        if entry.is_symlink():
            raise ValueError(f"Refusing to remove artifacts directory containing symlink: {entry}")
        if entry.is_file():
            actual_files.add(entry.resolve())
    if not expected_files or not actual_files.issubset(expected_files):
        raise ValueError(
            f"Refusing to remove artifacts directory containing files not owned by {output_path}: {artifacts_dir}"
        )
    return True


class GenerationTask(MLTask):
    """Generate outputs for each request, scored by the scorer that `task_metadata["scorer"]` names."""

    name = "generation"
    reference_filename = REFERENCES_FILE_NAME
    prediction_filename = PREDICTIONS_FILE_NAME

    def metrics(self) -> dict[str, Metric]:
        merged: dict[str, Metric] = {}
        for scorer_name, scorer in GENERATION_SCORERS.items():
            for metric_name, metric in scorer.metrics.items():
                if metric_name in merged:
                    raise ValueError(f"Duplicate generation metric name {metric_name!r} in scorer {scorer_name!r}")
                merged[metric_name] = metric
        return merged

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
        parse_split_mode(task_metadata)
        validate_output_requirements(task_metadata)
        return {**task_metadata, "output_count": output_count(task_metadata.get("output_count", 1))}

    def _validate_split(self, split_dir: Path, task_metadata: dict) -> GenerationSplit:
        split = read_generation_split(split_dir)
        self._get_scorer(task_metadata).validate_split(split, task_metadata)
        return split

    def _read_predictions(
        self, requests: dict[str, GenerationRequest], predictions_path: Path, task_metadata: dict,
    ) -> dict[str, ManifestRecord]:
        predictions = read_manifest(predictions_path)
        validate_output_counts(requests, predictions, task_metadata["output_count"])
        validate_output_values(predictions.values(), task_metadata)
        output_format = _output_format(task_metadata)
        for record in predictions.values():
            if output_format == "inline" and record.path is not None:
                raise ValueError(f"sample {record.id!r} must have an inline value")
            if output_format == "file" and record.path is None:
                raise ValueError(f"sample {record.id!r} must have a file path")
        scorer_name = task_metadata.get("scorer")
        if isinstance(scorer_name, str) and scorer_name in GENERATION_SCORERS:
            validator = GENERATION_SCORERS[scorer_name].validate_predictions
            if validator is not None:
                validator(requests, predictions, predictions_path.parent, task_metadata)
        return predictions

    def prepare_splits(
        self, source_splits: dict[str, Path], destination_dir: Path, task_metadata: dict,
        *, input_structure: list[str], fit: bool, options: dict, copy_input: bool = False,
    ) -> tuple[dict[str, int], dict]:
        task_metadata = self._prepare_metadata(task_metadata)
        split_mode = parse_split_mode(task_metadata)
        scorer = self._get_scorer(task_metadata)
        splits = {name: read_generation_split(path) for name, path in source_splits.items()}
        if scorer.prepare_metadata is not None:
            task_metadata = scorer.prepare_metadata(splits, task_metadata, fit)
        for split in splits.values():
            scorer.validate_split(split, task_metadata)
            validate_input_structure(split.directory / INPUT_DIR_NAME, input_structure)
        if TRAIN_SPLIT in splits and VALIDATION_SPLIT in splits:
            if split_mode is None:
                split_mode = infer_split_mode(splits[TRAIN_SPLIT], splits[VALIDATION_SPLIT])
                task_metadata = {**task_metadata, "split_mode": split_mode.value}
            self._validate_train_validation_overlap(splits[TRAIN_SPLIT], splits[VALIDATION_SPLIT], split_mode)
        destination_dir.mkdir(parents=True, exist_ok=True)
        replace_with_generation_splits(
            {destination_dir / name: (split, set(split.requests)) for name, split in splits.items()},
            destination_dir,
            split_mode=SplitMode.BY_REQUEST,
        )
        counts = {
            f"{name}_rows": len(split.references) if split_mode is SplitMode.BY_SAMPLE else len(split.requests)
            for name, split in splits.items()
        }
        return counts, task_metadata

    @staticmethod
    def _validate_train_validation_overlap(
        train_split: GenerationSplit, validation_split: GenerationSplit, split_mode: SplitMode,
    ) -> None:
        if split_mode is SplitMode.BY_REQUEST:
            overlaps = train_split.requests.keys() & validation_split.requests.keys()
            if overlaps:
                raise ValueError(f"Train and validation requests have overlapping IDs: {sorted(overlaps)[:10]}")
            return

        ref_overlaps = train_split.references.keys() & validation_split.references.keys()
        if ref_overlaps:
            raise ValueError(
                f"Train and validation references have overlapping sample IDs: {sorted(ref_overlaps)[:10]}"
            )
        shared_requests = train_split.requests.keys() & validation_split.requests.keys()
        train_input_dir = train_split.directory / INPUT_DIR_NAME
        val_input_dir = validation_split.directory / INPUT_DIR_NAME
        for request_id in sorted(shared_requests):
            train_req = train_split.requests[request_id]
            val_req = validation_split.requests[request_id]
            if (
                not _payloads_equal(train_req.input, train_input_dir, val_req.input, val_input_dir)
                or not _payloads_equal(train_req.condition, train_input_dir, val_req.condition, val_input_dir)
            ):
                raise ValueError(
                    f"Shared request {request_id!r} has different input or condition between train and validation"
                )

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

    def prediction_artifacts_path(self, predictions_path: Path) -> Path:
        return predictions_path.with_name(f"{predictions_path.name}.files")

    def cleanup_prediction_output(self, output_path: Path) -> None:
        artifacts_dir = self.prediction_artifacts_path(output_path)
        remove_artifacts = _verify_owned_artifacts_dir(output_path, artifacts_dir)
        remove_path(output_path)
        if remove_artifacts:
            remove_path(artifacts_dir)

    @contextmanager
    def stage_prediction_output(self, output_path: Path) -> Iterator[Path]:
        artifacts_dir = self.prediction_artifacts_path(output_path)
        _verify_owned_artifacts_dir(output_path, artifacts_dir)
        with tempfile.TemporaryDirectory(dir=output_path.parent) as directory:
            staged = Path(directory) / output_path.name
            yield staged
            if staged.is_symlink():
                raise ValueError(f"{staged}: prediction manifest must be a regular file")
            if not staged.is_file():
                return

            records = read_manifest(staged)
            payloads = {record.path for record in records.values() if record.path is not None}
            remove_old_artifacts = _verify_owned_artifacts_dir(output_path, artifacts_dir)
            if not payloads:
                staged.replace(output_path)
                if remove_old_artifacts:
                    remove_path(artifacts_dir)
                return

            staged_payloads = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.files.", dir=output_path.parent))
            staged_payloads.chmod(0o755)
            published_artifacts = False
            try:
                for path in payloads:
                    destination = staged_payloads / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(staged.parent / path, destination)
                write_manifest(staged, [
                    record if record.path is None else replace(record, path=Path(artifacts_dir.name) / record.path)
                    for record in records.values()
                ])
                if remove_old_artifacts:
                    remove_path(artifacts_dir)
                staged_payloads.rename(artifacts_dir)
                published_artifacts = True
                staged.replace(output_path)
            except BaseException:
                if published_artifacts:
                    remove_path(artifacts_dir)
                else:
                    remove_path(staged_payloads)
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
        return self._get_scorer(task_metadata).score(split, predictions, task_metadata)

    def count_split_samples(self, split_dir: Path) -> int | None:
        input_dir = split_dir / INPUT_DIR_NAME
        return len(read_generation_requests(input_dir)) if (input_dir / REQUESTS_FILE_NAME).is_file() else None

    def get_task_knowledge(self, metadata: dict) -> str:
        scorer_name = metadata.get("scorer")
        if isinstance(scorer_name, str) and scorer_name in GENERATION_SCORERS:
            knowledge_fn = GENERATION_SCORERS[scorer_name].task_knowledge
            if knowledge_fn is not None:
                return knowledge_fn(metadata)
        return ""

    def validate_and_read_split_ids(
        self, split_dirs: dict[str, Path], agent_written: set[Path],
        *, dataset_dir: Path, step_dir: Path, task_metadata: dict,
    ) -> dict[str, set[str]]:
        split_mode = parse_split_mode(task_metadata)
        scorer = self._get_scorer(task_metadata)
        source = self._validate_split(dataset_dir / TRAIN_SPLIT, task_metadata) if agent_written else None
        existing_splits = {
            name: self._validate_split(path, task_metadata)
            for name, path in split_dirs.items()
            if path not in agent_written
        }
        if split_mode is None:
            if agent_written:
                detected_mode = detect_selection_split_mode(agent_written)
                if TRAIN_SPLIT in existing_splits and VALIDATION_SPLIT in existing_splits:
                    inferred_mode = infer_split_mode(existing_splits[TRAIN_SPLIT], existing_splits[VALIDATION_SPLIT])
                    if detected_mode is not inferred_mode:
                        raise ValueError(
                            f"Selection format {detected_mode.value!r} does not match the provided "
                            f"train/validation split ({inferred_mode.value!r})"
                        )
                split_mode = detected_mode
            else:
                split_mode = infer_split_mode(existing_splits[TRAIN_SPLIT], existing_splits[VALIDATION_SPLIT])

        split_ids: dict[str, set[str]] = {}
        for name, path in split_dirs.items():
            if path in agent_written:
                assert source is not None
                selected = (
                    read_sample_selection(path, step_dir)
                    if split_mode is SplitMode.BY_SAMPLE
                    else read_request_selection(path, step_dir)
                )
                subset = select_generation_subset(source, selected, split_mode=split_mode)
                scorer.validate_split(subset, task_metadata)
                split_ids[name] = selected
            else:
                existing = existing_splits[name]
                split_ids[name] = set(existing.references if split_mode is SplitMode.BY_SAMPLE else existing.requests)

        if split_dirs[TRAIN_SPLIT] in agent_written:
            assert source is not None
            if split_mode is SplitMode.BY_SAMPLE:
                all_ids = set(source.references)
                if split_ids[TRAIN_SPLIT] | split_ids[VALIDATION_SPLIT] != all_ids:
                    raise ValueError("Train and validation selections must partition the original reference samples")
            else:
                all_ids = set(source.requests)
                if split_ids[TRAIN_SPLIT] | split_ids[VALIDATION_SPLIT] != all_ids:
                    raise ValueError("Train and validation selections must partition the original requests")
        return split_ids

    def write_agent_splits(
        self, agent_written: set[Path], *, dataset_dir: Path, step_dir: Path, task_metadata: dict,
    ) -> None:
        split_mode = parse_split_mode(task_metadata) or detect_selection_split_mode(agent_written)
        source = self._validate_split(dataset_dir / TRAIN_SPLIT, task_metadata)
        read_selection = read_sample_selection if split_mode is SplitMode.BY_SAMPLE else read_request_selection
        replace_with_generation_splits(
            {path: (source, read_selection(path, step_dir)) for path in agent_written},
            step_dir,
            split_mode=split_mode,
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

    def split_artifact_instructions(
        self, train_split_path: Path, *, mini_train_only: bool, task_metadata: dict,
    ) -> str:
        split_mode = parse_split_mode(task_metadata)
        if split_mode is None:
            return flexible_selection_instructions(train_split_path, mini_train_only=mini_train_only)
        if split_mode is SplitMode.BY_SAMPLE:
            instructions = sample_selection_instructions(train_split_path)
            if mini_train_only:
                return instructions
            return (
                f"{instructions}\n"
                "Partition the original reference sample IDs into disjoint train and validation sets. "
                "Select mini_train reference sample IDs from the new train split."
            )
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
        scorer_instructions = ""
        scorer_name = metadata.get("scorer")
        if isinstance(scorer_name, str) and scorer_name in GENERATION_SCORERS:
            desc_fn = GENERATION_SCORERS[scorer_name].output_description
            if desc_fn is not None:
                scorer_instructions = " " + desc_fn(metadata)
        return (
            "Write a JSON Lines manifest, with an explicit unique string id and request_id on every output. "
            f"Read request IDs from {INPUT_DIR_NAME}/{REQUESTS_FILE_NAME} and honor each request's output_count, "
            f"using {metadata['output_count']} as the default. "
            + payload_instructions
            + scorer_instructions
            + (f" Follow these output constraints: {constraints}." if constraints else "")
        )

    def validate_collection_classes(self, classes: list[str] | None) -> None:
        raise ValueError("Data collection does not support generation datasets")


def _resolve_payload_paths[T: GenerationRequest | ManifestRecord](
    records: dict[str, T], directory: Path,
) -> dict[str, T]:
    return {key: record.resolved(directory) for key, record in records.items()}
