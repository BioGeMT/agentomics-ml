import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from agentomics.cli.inference import _run_generation_in_docker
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

        self.assertEqual(resolve_val_metric(self.task.name, task_metadata=self.metadata), "EXACT_MATCH")
        self.assertEqual(get_metrics(predictions, references, self.task.name, task_metadata=self.metadata), {
            "EXACT_MATCH": 0.75,
        })
        with self.assertRaisesRegex(ValueError, "Expected references.jsonl"):
            get_metrics(predictions, split / "reference.jsonl", self.task.name, task_metadata=self.metadata)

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

    def test_docker_inference_mounts_test_inputs_before_scoring(self):
        split = self.root / "test"
        write_manifest(split / "input/requests.jsonl", [{"id": "a", "value": "input"}])
        write_manifest(split / "references.jsonl", [{"id": "ref", "request_id": "a", "value": "answer"}])
        arguments = Namespace(
            input_path=split, agent_dir=self.root / "agent", output=self.root / "output/predictions.jsonl",
            iteration_dir=Path("best"), artifacts_dir=None, label_col=None, all_iterations=False,
            cpu_only=True, image="test", wandb_prefix=None,
        )
        with (
            patch("agentomics.cli.inference.run_python_in_docker", return_value=0) as docker,
            patch.dict(os.environ, {"HTTPS_PROXY": "http://proxy.example:80"}),
        ):
            self.assertEqual(_run_generation_in_docker(arguments, self.task, self.metadata), 0)

        model, evaluation = [call.kwargs for call in docker.call_args_list]
        self.assertIn("HTTPS_PROXY", evaluation["docker_arguments"])
        self.assertIn(f"type=bind,src={split}/input,dst=/inference-input/input,readonly", model["mounts"])
        self.assertFalse(any(f"src={split}," in mount for mount in model["mounts"]))
        self.assertIn(f"type=bind,src={split},dst=/evaluation-split,readonly", evaluation["mounts"])

        (split / "references.jsonl").unlink()
        with patch("agentomics.cli.inference.run_python_in_docker", return_value=0) as docker:
            arguments.wandb_prefix = "standalone"
            self.assertEqual(_run_generation_in_docker(arguments, self.task, self.metadata), 0)
            docker.assert_called_once()
            docker.reset_mock()

            arguments.wandb_prefix = None
            with patch("sys.stderr", new_callable=io.StringIO) as stderr:
                self.assertEqual(_run_generation_in_docker(arguments, self.task, self.metadata, require_evaluation=True), 1)
            self.assertRegex(stderr.getvalue(), r"references\.jsonl: required reference manifest is missing")
            docker.assert_not_called()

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

    def test_registered_scorer_can_evaluate_without_references(self):
        split = self.root / "test"
        write_manifest(split / "input/requests.jsonl", [{"id": "a", "value": "input"}])
        predictions = self.root / "predictions.jsonl"
        write_manifest(predictions, [{"id": "p", "request_id": "a", "value": "answer"}])

        def score(batch, path, samples, metadata):
            self.assertIsNone(batch.references)
            self.assertEqual(path, predictions)
            self.assertEqual(set(samples), {"p"})
            return {"SCORE": 0.5}

        def validate(batch):
            self.assertEqual(set(batch.requests), {"a"})

        scorer = GenerationScorer("SCORE", {"SCORE": Metric(None, False, True)}, score, validate)
        metadata = {"scorer": "example"}
        with patch.dict(GENERATION_SCORERS, {"example": scorer}):
            self.assertEqual(resolve_val_metric(self.task.name, task_metadata=metadata), "SCORE")
            self.assertEqual(self.task.score_artifacts(split, predictions, metadata), {"SCORE": 0.5})
