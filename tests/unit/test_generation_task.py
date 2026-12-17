import json
from unittest.mock import patch

import pytest

from agentomics.datasets.dataset_preparation import check_dataset
from agentomics.runtime.evaluate_result import get_metrics
from agentomics.utils.metrics import Metric
from agentomics.utils.ml_tasks import GENERATION_SCORERS, GenerationScorer, get_task, resolve_val_metric
from tests.helpers import write_jsonl

TASK = get_task("generation")
METADATA = {"scorer": "exact_match"}
PREPARED_METADATA = {**METADATA, "output_count": 1}
ROOT_SCHEMA_ID = "https://example.org/root.json"


def _write_generation_dataset(dataset_dir, task_metadata):
    write_jsonl(dataset_dir / "train/input/requests.jsonl", [{"id": "a", "input": {"value": "input"}}])
    write_jsonl(dataset_dir / "train/references.jsonl", [{"id": "ref", "request_id": "a", "value": "answer"}])
    (dataset_dir / "metadata.json").write_text(
        json.dumps({"task_type": TASK.name, "task_metadata": task_metadata}), encoding="utf-8",
    )


def test_exact_match_weights_requests_equally_and_accepts_any_reference(tmp_path):
    split = tmp_path / "validation"
    write_jsonl(split / "input/requests.jsonl", [
        {"id": "a", "output_count": 2},
        {"id": "b", "condition": {"value": "b"}},
    ])
    write_jsonl(split / "references.jsonl", [
        {"id": "first", "request_id": "a", "value": [1]},
        {"id": "second", "request_id": "a", "value": {"a": 2, "b": False}},
        {"id": "third", "request_id": "b", "value": "yes"},
    ])
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, [
        {"id": "first", "request_id": "a", "value": {"b": False, "a": 2}},
        {"id": "second", "request_id": "a", "value": [True]},
        {"id": "third", "request_id": "b", "value": "yes"},
    ])

    assert resolve_val_metric(TASK.name, None, METADATA) == "EXACT_MATCH"
    assert get_metrics(predictions, split, TASK.name, task_metadata=PREPARED_METADATA) == {"EXACT_MATCH": 0.75}


@pytest.mark.parametrize(
    ("references", "error"),
    [
        (None, r"references\.jsonl: required reference manifest is missing"),
        ([], "exact_match requires a reference for request 'a'"),
        ([{"id": "ref", "request_id": "a", "value": "answer"}], None),
    ],
)
def test_dataset_check_requires_a_reference_for_each_scored_request(tmp_path, references, error):
    write_jsonl(tmp_path / "train/input/requests.jsonl", [{"id": "a", "input": {"value": "input"}}])
    if references is not None:
        write_jsonl(tmp_path / "train/references.jsonl", references)
    (tmp_path / "metadata.json").write_text(
        json.dumps({"task_type": TASK.name, "task_metadata": METADATA}), encoding="utf-8",
    )

    if error is not None:
        with pytest.raises(ValueError, match=error):
            check_dataset(tmp_path)
        return
    prepared = check_dataset(tmp_path)
    assert prepared["splits"]["train_rows"] == 1
    assert prepared["task_metadata"]["output_count"] == 1


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "https://example.org/schema.json"},
        {"$dynamicRef": "#missing"},
        {
            "$id": ROOT_SCHEMA_ID,
            "$defs": {"answer": {"type": "string"}, "sub": {"$id": "sub.json", "$ref": "#/$defs/answer"}},
            "$ref": "sub.json",
        },
    ],
)
def test_output_schema_references_that_leave_the_schema_are_rejected(tmp_path, schema):
    _write_generation_dataset(tmp_path, {**METADATA, "output_schema": schema})

    with pytest.raises(ValueError, match="does not resolve within the schema"):
        check_dataset(tmp_path)


@pytest.mark.parametrize(
    "schema",
    [
        {
            "$ref": "#/$defs/answer",
            "$defs": {"answer": {"type": "string"}},
            "examples": [{"$ref": "https://example.org/schema.json"}],
        },
        {
            "$id": ROOT_SCHEMA_ID,
            "$defs": {"sub": {"$id": "sub.json", "$defs": {"answer": {"type": "string"}}, "$ref": "#/$defs/answer"}},
            "$ref": "sub.json",
        },
    ],
)
def test_output_schema_references_within_the_schema_are_accepted(tmp_path, schema):
    _write_generation_dataset(tmp_path, {**METADATA, "output_schema": schema})

    assert check_dataset(tmp_path)["task_metadata"]["output_schema"] == schema


def test_predictions_must_follow_the_output_schema(tmp_path):
    split = tmp_path / "test"
    write_jsonl(split / "input/requests.jsonl", [{"id": "a", "input": {"value": "input"}}])
    write_jsonl(tmp_path / "predictions.jsonl", [{"id": "p", "request_id": "a", "value": [1]}])
    task_metadata = {**PREPARED_METADATA, "output_schema": {"type": "array", "minItems": 2}}

    with pytest.raises(ValueError, match="violates output_schema"):
        TASK.validate_predictions(split, tmp_path / "predictions.jsonl", task_metadata)


def test_exact_match_rejects_file_references_before_training_and_inference(tmp_path):
    _write_generation_dataset(tmp_path, METADATA)
    split = tmp_path / "train"
    (split / "target.txt").write_text("answer", encoding="utf-8")
    write_jsonl(split / "references.jsonl", [{"id": "r", "request_id": "a", "path": "target.txt"}])

    with pytest.raises(ValueError, match="exact_match requires inline reference values"):
        check_dataset(tmp_path)
    with pytest.raises(ValueError, match="exact_match requires inline reference values"):
        TASK.prepare_inference_split(split, tmp_path, PREPARED_METADATA, label_column=None)


def test_registered_scorer_selects_the_metric_and_scores(tmp_path):
    split = tmp_path / "test"
    write_jsonl(split / "input/requests.jsonl", [
        {"id": "a", "input": {"path": "request.bin"}, "condition": {"path": "style.bin"}},
    ])
    (split / "input/style.bin").write_bytes(b"style")
    (split / "input/request.bin").write_bytes(b"input")
    write_jsonl(split / "references.jsonl", [{"id": "r", "request_id": "a", "path": "target.bin"}])
    (split / "target.bin").write_bytes(b"target")
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, [{"id": "p", "request_id": "a", "path": "sample.bin"}])
    (tmp_path / "sample.bin").write_bytes(b"sample")
    scored = []

    def score(batch, samples, _metadata):
        scored.append((
            batch.requests["a"].input.path.read_bytes(),
            batch.requests["a"].condition.path.read_bytes(),
            batch.references["r"].path.read_bytes(),
            samples["p"].path.read_bytes(),
        ))
        return {"SCORE": 0.5}

    scorer = GenerationScorer("SCORE", {"SCORE": Metric(None, False, True)}, score, lambda batch, _metadata: None)
    metadata = {"scorer": "example", "output_count": 1, "output_format": "file"}
    with patch.dict(GENERATION_SCORERS, {"example": scorer}):
        assert resolve_val_metric(TASK.name, None, metadata) == "SCORE"
        assert TASK.score_predictions(split, predictions, metadata) == {"SCORE": 0.5}
    assert scored == [(b"input", b"style", b"target", b"sample")]
    write_jsonl(predictions, [{"id": "p", "request_id": "a", "value": "answer"}])
    with pytest.raises(ValueError, match="exact_match requires inline"):
        TASK.score_predictions(split, predictions, PREPARED_METADATA)


def test_prediction_prompt_uses_output_format_without_a_scorer():
    assert "inline as a JSON value" in TASK.inference_output_description({"output_count": 1})
    assert "as a file" in TASK.inference_output_description({"output_count": 1, "output_format": "file"})
    assert "JSON value or a path" in TASK.inference_output_description({"output_count": 1, "output_format": "either"})


@pytest.mark.parametrize(
    ("metadata", "error"),
    [
        ({"output_format": []}, "output_format must be inline, file, or either"),
        ({"output_format": "file"}, "exact_match requires inline output_format"),
        ({"output_format": "either", "output_schema": {}}, "output_schema requires inline output_format"),
    ],
)
def test_dataset_check_rejects_incompatible_output_format(tmp_path, metadata, error):
    _write_generation_dataset(tmp_path, {**METADATA, **metadata})
    with pytest.raises(ValueError, match=error):
        check_dataset(tmp_path)


@pytest.mark.parametrize(
    ("output_format", "payload", "error"),
    [
        ("inline", {"path": "sample.bin"}, "must have an inline value"),
        ("file", {"value": "answer"}, "must have a file path"),
        ("either", {"path": "sample.bin"}, None),
        ("either", {"value": "answer"}, None),
    ],
)
def test_predictions_follow_output_format(tmp_path, output_format, payload, error):
    split = tmp_path / "test"
    write_jsonl(split / "input/requests.jsonl", [{"id": "a", "input": {"value": "input"}}])
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, [{"id": "p", "request_id": "a", **payload}])
    (tmp_path / "sample.bin").write_bytes(b"sample")
    metadata = {"output_count": 1, "output_format": output_format}
    if error is None:
        TASK.validate_predictions(split, predictions, metadata)
    else:
        with pytest.raises(ValueError, match=error):
            TASK.validate_predictions(split, predictions, metadata)


def test_file_backed_prediction_is_not_a_json_null(tmp_path):
    split = tmp_path / "test"
    write_jsonl(split / "input/requests.jsonl", [{"id": "a", "input": {"value": "input"}}])
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, [{"id": "p", "request_id": "a", "path": "sample.bin"}])
    (tmp_path / "sample.bin").write_bytes(b"sample")

    with pytest.raises(ValueError, match="must have an inline value to satisfy output_schema"):
        TASK.validate_predictions(split, predictions, {**PREPARED_METADATA, "output_schema": {"type": "null"}})


def test_exact_match_references_must_follow_output_schema(tmp_path):
    _write_generation_dataset(tmp_path, {**METADATA, "output_schema": {"type": "integer"}})
    with pytest.raises(ValueError, match="violates output_schema"):
        check_dataset(tmp_path)


def test_by_sample_split_allows_shared_requests_with_disjoint_references(tmp_path):
    for split, ref_id, val in (("train", "r1", "a"), ("validation", "r2", "b")):
        write_jsonl(tmp_path / f"{split}/input/requests.jsonl", [{"id": "u", "condition": {"value": "cat"}}])
        write_jsonl(tmp_path / f"{split}/references.jsonl", [{"id": ref_id, "request_id": "u", "value": val}])
    (tmp_path / "metadata.json").write_text(
        json.dumps({"task_type": TASK.name, "task_metadata": {**METADATA, "split_mode": "by_sample"}}),
        encoding="utf-8",
    )
    prepared = check_dataset(tmp_path)
    assert prepared["splits"]["train_rows"] == 1
    assert prepared["splits"]["validation_rows"] == 1


def test_by_sample_split_rejects_overlapping_references_or_mismatched_shared_requests(tmp_path):
    for split in ("train", "validation"):
        write_jsonl(tmp_path / f"{split}/input/requests.jsonl", [{"id": "u", "condition": {"value": "cat"}}])
        write_jsonl(tmp_path / f"{split}/references.jsonl", [{"id": "dup", "request_id": "u", "value": "a"}])
    (tmp_path / "metadata.json").write_text(
        json.dumps({"task_type": TASK.name, "task_metadata": {**METADATA, "split_mode": "by_sample"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlapping sample IDs"):
        check_dataset(tmp_path)

    write_jsonl(tmp_path / "validation/references.jsonl", [{"id": "r2", "request_id": "u", "value": "b"}])
    write_jsonl(tmp_path / "validation/input/requests.jsonl", [{"id": "u", "condition": {"value": "dog"}}])
    with pytest.raises(ValueError, match="different input or condition"):
        check_dataset(tmp_path)


def test_duplicate_generation_metric_names_are_rejected():
    dup = GenerationScorer("EXACT_MATCH", {"EXACT_MATCH": Metric(None, False, True)}, lambda *_: {}, lambda *_: None)
    with patch.dict(GENERATION_SCORERS, {"duplicate": dup}):
        with pytest.raises(ValueError, match="Duplicate generation metric name"):
            TASK.metrics()


def test_omitted_split_mode_infers_by_sample_from_provided_validation(tmp_path):
    for split, ref_id, val in (("train", "r1", "a"), ("validation", "r2", "b")):
        write_jsonl(tmp_path / f"{split}/input/requests.jsonl", [{"id": "u", "condition": {"value": "cat"}}])
        write_jsonl(tmp_path / f"{split}/references.jsonl", [{"id": ref_id, "request_id": "u", "value": val}])
    (tmp_path / "metadata.json").write_text(
        json.dumps({"task_type": TASK.name, "task_metadata": METADATA}), encoding="utf-8",
    )

    prepared = check_dataset(tmp_path)
    assert prepared["task_metadata"]["split_mode"] == "by_sample"
    assert prepared["splits"]["train_rows"] == 1
    assert prepared["splits"]["validation_rows"] == 1

    # Explicit by_request still rejects shared request IDs.
    (tmp_path / "metadata.json").write_text(
        json.dumps({"task_type": TASK.name, "task_metadata": {**METADATA, "split_mode": "by_request"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlapping IDs"):
        check_dataset(tmp_path)


def test_omitted_split_mode_infers_by_request_for_disjoint_validation_and_stays_unset_without_validation(tmp_path):
    _write_generation_dataset(tmp_path, METADATA)
    prepared_train_only = check_dataset(tmp_path)
    assert "split_mode" not in prepared_train_only["task_metadata"]

    write_jsonl(tmp_path / "validation/input/requests.jsonl", [{"id": "b", "input": {"value": "other"}}])
    write_jsonl(tmp_path / "validation/references.jsonl", [{"id": "ref-b", "request_id": "b", "value": "ans"}])
    prepared_with_val = check_dataset(tmp_path)
    assert prepared_with_val["task_metadata"]["split_mode"] == "by_request"
    assert prepared_with_val["splits"]["train_rows"] == 1
    assert prepared_with_val["splits"]["validation_rows"] == 1
