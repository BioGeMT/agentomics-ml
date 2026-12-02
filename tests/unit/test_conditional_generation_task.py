import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agentomics.datasets.dataset_preparation import check_dataset
from agentomics.runtime.evaluate_result import get_metrics
from agentomics.utils.metrics import Metric
from agentomics.utils.ml_tasks import GENERATION_SCORERS, GenerationScorer, get_task, resolve_val_metric


def write_manifest(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


class ConditionalGenerationTaskTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.task = get_task("conditional_generation")
        self.metadata = {"scorer": "exact_match"}

    def test_exact_match_weights_requests_equally_and_accepts_any_reference(self):
        split = self.root / "validation"
        write_manifest(split / "input/requests.jsonl", [
            {"id": "a", "value": "a", "output_count": 2},
            {"id": "b", "value": "b"},
        ])
        references = split / "references.jsonl"
        write_manifest(references, [
            {"id": "first", "request_id": "a", "value": [1]},
            {"id": "second", "request_id": "a", "value": {"a": 2, "b": False}},
            {"id": "third", "request_id": "b", "value": "yes"},
        ])
        predictions = self.root / "predictions.jsonl"
        write_manifest(predictions, [
            {"id": "first", "request_id": "a", "value": {"b": False, "a": 2}},
            {"id": "second", "request_id": "a", "value": [True]},
            {"id": "third", "request_id": "b", "value": "yes"},
        ])

        self.assertEqual(resolve_val_metric(self.task.name, None, self.metadata), "EXACT_MATCH")
        self.assertEqual(get_metrics(predictions, split, self.task.name, task_metadata=self.metadata), {
            "EXACT_MATCH": 0.75,
        })

    def test_dataset_check_requires_a_reference_for_each_scored_request(self):
        split = self.root / "train"
        write_manifest(split / "input/requests.jsonl", [{"id": "a", "value": "input"}])
        (self.root / "metadata.json").write_text(json.dumps({
            "task_type": self.task.name, "task_metadata": self.metadata,
        }), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, r"references\.jsonl: required reference manifest is missing"):
            check_dataset(self.root)

        write_manifest(split / "references.jsonl", [])
        with self.assertRaisesRegex(ValueError, "exact_match requires a reference for request 'a'"):
            check_dataset(self.root)

        write_manifest(split / "references.jsonl", [{"id": "ref", "request_id": "a", "value": "answer"}])
        prepared = check_dataset(self.root)
        self.assertEqual(prepared["splits"]["train_rows"], 1)
        self.assertEqual(prepared["task_metadata"]["output_count"], 1)

    def test_output_schema_references_must_resolve_within_the_schema(self):
        root = "https://example.org/root.json"
        unresolvable_schemas = [
            {"$ref": "https://example.org/schema.json"},
            {"$dynamicRef": "#missing"},
            {"$id": root, "$defs": {"answer": {"type": "string"}, "sub": {"$id": "sub.json", "$ref": "#/$defs/answer"}}, "$ref": "sub.json"},
        ]
        for schema in unresolvable_schemas:
            with self.subTest(schema=schema), self.assertRaisesRegex(ValueError, "does not resolve within the schema"):
                self.task.prepare_metadata({**self.metadata, "output_schema": schema})

        local_schemas = [
            {
                "$ref": "#/$defs/answer",
                "$defs": {"answer": {"type": "string"}},
                "examples": [{"$ref": "https://example.org/schema.json"}],
            },
            {"$id": root, "$defs": {"sub": {"$id": "sub.json", "$defs": {"answer": {"type": "string"}}, "$ref": "#/$defs/answer"}}, "$ref": "sub.json"},
        ]
        for schema in local_schemas:
            with self.subTest(schema=schema):
                prepared = self.task.prepare_metadata({**self.metadata, "output_schema": schema})
                self.assertEqual(prepared["output_schema"], schema)

    def test_registered_scorer_selects_the_metric_and_scores(self):
        split = self.root / "test"
        write_manifest(split / "input/requests.jsonl", [{"id": "a", "value": "input"}])
        write_manifest(split / "references.jsonl", [{"id": "r", "request_id": "a", "value": "answer"}])
        predictions = self.root / "predictions.jsonl"
        write_manifest(predictions, [{"id": "p", "request_id": "a", "value": "answer"}])

        def score(batch, path, samples, metadata):
            self.assertEqual(set(batch.references), {"r"})
            self.assertEqual(path, predictions)
            self.assertEqual(set(samples), {"p"})
            return {"SCORE": 0.5}

        def validate(batch):
            self.assertEqual(set(batch.requests), {"a"})

        scorer = GenerationScorer("SCORE", {"SCORE": Metric(None, False, True)}, score, validate)
        metadata = {"scorer": "example"}
        with patch.dict(GENERATION_SCORERS, {"example": scorer}):
            self.assertEqual(resolve_val_metric(self.task.name, None, metadata), "SCORE")
            self.assertEqual(self.task.score_predictions(split, predictions, metadata), {"SCORE": 0.5})
