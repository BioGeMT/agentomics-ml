from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.datasets.generation_manifest import (
    PREDICTIONS_FILE_NAME,
    REFERENCES_FILE_NAME,
    REQUESTS_FILE_NAME,
    ManifestRecord,
    output_count,
    read_manifest,
    validate_output_counts,
)
from agentomics.datasets.generation_payloads import validate_output_requirements, validate_payloads
from agentomics.datasets.generation_split import (
    GenerationSplit,
    read_generation_requests,
    read_generation_split,
    request_selection_instructions,
)
from agentomics.utils.metrics import Metric
from agentomics.utils.ml_tasks.base import MLTask


@dataclass(frozen=True)
class GenerationScorer:
    default_metric: str
    metrics: dict[str, Metric]
    score: Callable[[GenerationSplit, Path, dict[str, ManifestRecord], dict], dict[str, float]]
    validate_split: Callable[[GenerationSplit], None]
    requires_references: bool = False


def _validate_exact_match_split(split: GenerationSplit) -> None:
    references = split.references or {}
    if any(reference.path is not None for reference in references.values()):
        raise ValueError(f"{split.directory}: exact_match requires inline JSON references")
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
    references = defaultdict(list)
    for record in (split.references or {}).values():
        references[record.request_id].append(record.value)
    matches = defaultdict(list)
    for record in predictions.values():
        if record.path is not None:
            raise ValueError("exact_match requires inline JSON predictions")
        matches[record.request_id].append(any(
            _json_equal(record.value, reference) for reference in references[record.request_id]
        ))
    return sum(sum(group) / len(group) for group in matches.values()) / len(split.requests)


def _score_exact_match(
    split: GenerationSplit, predictions_path: Path, predictions: dict[str, ManifestRecord], metadata: dict,
) -> dict[str, float]:
    return {"EXACT_MATCH": _exact_match(split, predictions)}


GENERATION_SCORERS: dict[str, GenerationScorer] = {
    "exact_match": GenerationScorer(
        default_metric="EXACT_MATCH",
        metrics={"EXACT_MATCH": Metric(_exact_match, needs_probabilities=False, higher_is_better=True)},
        score=_score_exact_match,
        validate_split=_validate_exact_match_split,
        requires_references=True,
    ),
}


class ConditionalGenerationTask(MLTask):
    name = "conditional_generation"
    uses_request_manifests = True
    reference_filename = REFERENCES_FILE_NAME
    prediction_filename = PREDICTIONS_FILE_NAME

    def metrics(self) -> dict[str, Metric]:
        return {name: metric for scorer in GENERATION_SCORERS.values() for name, metric in scorer.metrics.items()}

    def default_validation_metric(self) -> str:
        return GENERATION_SCORERS["exact_match"].default_metric

    def validation_metrics(self, metadata: dict) -> tuple[str, dict[str, Metric]]:
        scorer = self.get_scorer(metadata)
        return scorer.default_metric, scorer.metrics

    @staticmethod
    def get_scorer(metadata: dict) -> GenerationScorer:
        name = metadata.get("scorer")
        if not isinstance(name, str) or name not in GENERATION_SCORERS:
            choices = ", ".join(GENERATION_SCORERS)
            raise ValueError(f"task_metadata.scorer must name a registered generation scorer ({choices})")
        return GENERATION_SCORERS[name]

    def prepare_metadata(self, metadata: dict) -> dict:
        if not isinstance(metadata, dict):
            raise ValueError("task_metadata must be a JSON object")
        scorer = self.get_scorer(metadata)
        validate_output_requirements(metadata)
        if scorer is GENERATION_SCORERS["exact_match"] and "output_format" in metadata:
            raise ValueError("exact_match requires inline JSON predictions and cannot use output_format")
        return {**metadata, "output_count": output_count(metadata.get("output_count", 1))}

    def validate_split(
        self, directory: Path, metadata: dict, *, allow_missing_references: bool = False,
    ) -> GenerationSplit:
        scorer = self.get_scorer(metadata)
        split = read_generation_split(
            directory, require_references=scorer.requires_references and not allow_missing_references,
        )
        if split.references is not None or not scorer.requires_references:
            scorer.validate_split(split)
        return split

    def read_predictions(
        self, input_dir: Path, predictions_path: Path, metadata: dict,
        *, requests: dict[str, ManifestRecord] | None = None,
    ) -> dict[str, ManifestRecord]:
        if requests is None:
            requests = read_generation_requests(input_dir)
        predictions = read_manifest(predictions_path)
        validate_output_counts(requests, predictions, metadata.get("output_count", 1))
        validate_payloads(predictions.values(), predictions_path.parent, metadata)
        return predictions

    def score_artifacts(self, split_dir: Path, predictions_path: Path, metadata: dict) -> dict[str, float]:
        split = self.validate_split(split_dir, metadata)
        predictions = self.read_predictions(
            split_dir / INPUT_DIR_NAME, predictions_path, metadata, requests=split.requests,
        )
        return self.get_scorer(metadata).score(split, predictions_path, predictions, metadata)

    def split_layout_description(self) -> str:
        return (
            f"Each split contains {INPUT_DIR_NAME}/{REQUESTS_FILE_NAME} and may contain {self.reference_filename} "
            f"alongside {INPUT_DIR_NAME}/. Keep request payloads inside {INPUT_DIR_NAME}/. "
            "Reference samples link to requests by request_id. Each record stores "
            "its payload as an inline value or a relative path with an optional record_key."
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
        constraints = {key: value for key, value in metadata.items() if key.startswith("output_") and key != "output_count"}
        return (
            "Write a JSON Lines manifest, with an explicit unique string id and request_id on every output. "
            "Read request IDs from input/requests.jsonl and honor each request's output_count, "
            f"using {metadata.get('output_count', 1)} as the default. Store each generated sample "
            "as an inline value or a relative path from the output manifest, with optional record_key. "
            "Keep files for this manifest in a dedicated subdirectory named after the output stem."
            + (f" Follow these output constraints: {constraints}." if constraints else "")
        )

    def validate_collection_classes(self, classes: list[str] | None) -> None:
        raise ValueError("Data collection does not support conditional generation datasets")
