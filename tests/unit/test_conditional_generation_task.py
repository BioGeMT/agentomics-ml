import json
from unittest.mock import patch

import pytest

from agentomics.datasets.dataset_preparation import check_dataset
from agentomics.runtime.evaluate_result import get_metrics
from agentomics.utils.metrics import Metric
from agentomics.utils.ml_tasks import GENERATION_SCORERS, GenerationScorer, get_task, resolve_val_metric
from tests.helpers import write_jsonl

TASK = get_task("conditional_generation")
METADATA = {"scorer": "exact_match"}
ROOT_SCHEMA_ID = "https://example.org/root.json"


def test_exact_match_weights_requests_equally_and_accepts_any_reference(tmp_path):
    split = tmp_path / "validation"
    write_jsonl(split / "input/requests.jsonl", [
        {"id": "a", "value": "a", "output_count": 2},
        {"id": "b", "value": "b"},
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
    assert get_metrics(predictions, split, TASK.name, task_metadata=METADATA) == {"EXACT_MATCH": 0.75}


@pytest.mark.parametrize(
    ("references", "error"),
    [
        (None, r"references\.jsonl: required reference manifest is missing"),
        ([], "exact_match requires a reference for request 'a'"),
        ([{"id": "ref", "request_id": "a", "value": "answer"}], None),
    ],
)
def test_dataset_check_requires_a_reference_for_each_scored_request(tmp_path, references, error):
    write_jsonl(tmp_path / "train/input/requests.jsonl", [{"id": "a", "value": "input"}])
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
def test_output_schema_references_that_leave_the_schema_are_rejected(schema):
    with pytest.raises(ValueError, match="does not resolve within the schema"):
        TASK.prepare_metadata({**METADATA, "output_schema": schema})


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
def test_output_schema_references_within_the_schema_are_accepted(schema):
    assert TASK.prepare_metadata({**METADATA, "output_schema": schema})["output_schema"] == schema


def test_registered_scorer_selects_the_metric_and_scores(tmp_path):
    split = tmp_path / "test"
    write_jsonl(split / "input/requests.jsonl", [{"id": "a", "value": "input"}])
    write_jsonl(split / "references.jsonl", [{"id": "r", "request_id": "a", "value": "answer"}])
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, [{"id": "p", "request_id": "a", "value": "answer"}])
    scored = []

    def score(batch, path, samples, metadata):
        scored.append((set(batch.references), path, set(samples)))
        return {"SCORE": 0.5}

    scorer = GenerationScorer("SCORE", {"SCORE": Metric(None, False, True)}, score, lambda batch: None)
    metadata = {"scorer": "example"}
    with patch.dict(GENERATION_SCORERS, {"example": scorer}):
        assert resolve_val_metric(TASK.name, None, metadata) == "SCORE"
        assert TASK.score_predictions(split, predictions, metadata) == {"SCORE": 0.5}
    assert scored == [({"r"}, predictions, {"p"})]
