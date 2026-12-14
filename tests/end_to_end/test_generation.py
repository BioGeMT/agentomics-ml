import json

from agentomics.datasets.generation_manifest import GenerationRequest, ManifestRecord, Payload, write_manifest
from tests.support.cli import scripted_run_arguments


def test_generation_runs_with_split_and_held_out_evaluation(cli, tmp_path):
    dataset = tmp_path / "datasets" / "commands"
    samples = {
        "train": [("jump twice", "JUMP JUMP"), ("walk twice", "WALK WALK"), ("jump two times", "JUMP JUMP")],
        "test": [("walk two times", "WALK WALK")],
    }
    for split, rows in samples.items():
        directory = dataset / split
        (directory / "input").mkdir(parents=True)
        requests, references = [], []
        for number, (command, answer) in enumerate(rows):
            request_id = f"{split}-{number}"
            requests.append(GenerationRequest(id=request_id, input=Payload(value=command), output_count=2))
            references.append(ManifestRecord(id=f"ref-{number}", request_id=request_id, value=answer))
        write_manifest(directory / "input" / "requests.jsonl", requests)
        write_manifest(directory / "references.jsonl", references)
    (dataset / "metadata.json").write_text(json.dumps({
        "task_type": "generation",
        "task_metadata": {"scorer": "exact_match", "output_schema": {"type": "string"}},
    }), encoding="utf-8")

    workspace = tmp_path / "workspace"
    cli(scripted_run_arguments(dataset, workspace, "scripted-generation", val_metric="EXACT_MATCH"), tmp_path)

    snapshot = workspace / "best_iteration_snapshot"
    prediction_path = snapshot / "eval_predictions_test.jsonl"
    predictions = list(map(json.loads, prediction_path.read_text(encoding="utf-8").splitlines()))
    assert [row["request_id"] for row in predictions] == ["test-0", "test-0"]
    assert json.loads(prediction_path.with_suffix(".metrics.json").read_text()) == {"EXACT_MATCH": 1.0}
    report = (workspace / "reports" / "best_iteration.md").read_text()
    assert "## Test Metrics" in report
    assert "EXACT_MATCH" in report
