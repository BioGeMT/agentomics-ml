import os
from argparse import Namespace
from pathlib import Path
import re
from unittest.mock import patch

import pytest

from agentomics.cli.inference import build_parser, run_inference_in_docker
from agentomics.datasets.generation_manifest import read_manifest
from agentomics.runtime.inference_workflow import run_inference_workflow
from agentomics.runtime.read_write_utils import save_config_to_file
from agentomics.utils.ml_tasks import GENERATION_SCORERS, GenerationScorer, get_task
from tests.helpers import write_jsonl, write_split_folder


@pytest.mark.parametrize(
    ("path_kind", "expected_error"),
    [("missing", FileNotFoundError), ("file", NotADirectoryError)],
)
def test_inference_rejects_invalid_artifact_directories_before_execution(
    tmp_path: Path, path_kind: str, expected_error: type[Exception],
):
    artifacts = tmp_path / "artifacts"
    if path_kind == "file":
        artifacts.write_text("not a directory", encoding="utf-8")
    arguments = build_parser().parse_args([
        "--agent-dir", str(tmp_path), "--input", str(tmp_path),
        "--output", str(tmp_path / "predictions.csv"),
        "--artifacts-dir", str(artifacts),
    ])

    with pytest.raises(expected_error, match=re.escape(str(artifacts))):
        run_inference_in_docker(arguments)


def test_inference_requires_one_iteration_when_artifacts_are_supplied(tmp_path: Path):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()

    with pytest.raises(SystemExit) as error:
        build_parser().parse_args([
            "--agent-dir", str(tmp_path), "--input", str(tmp_path),
            "--output", str(tmp_path / "predictions.csv"),
            "--artifacts-dir", str(artifacts), "--all-iterations",
        ])

    assert error.value.code == 2


def _write_split(split: Path, task_type: str) -> None:
    if task_type == "conditional_generation":
        (split / "input").mkdir(parents=True)
        (split / "input" / "requests.jsonl").write_text('{"id": "a", "value": "input"}\n', encoding="utf-8")
        (split / "references.jsonl").write_text('{"id": "r", "request_id": "a", "value": "x"}\n', encoding="utf-8")
    else:
        write_split_folder(split)


@pytest.fixture(params=["regression", "conditional_generation"])
def inference_arguments(request, tmp_path: Path, config_factory):
    task = get_task(request.param)
    task_metadata = {"scorer": "exact_match"} if task.name == "conditional_generation" else {}
    config = config_factory(task_type=task.name, task_metadata=task_metadata)
    save_config_to_file(config)
    split = tmp_path / "test"
    _write_split(split, task.name)
    (tmp_path / "output").mkdir()
    return build_parser().parse_args([
        "--agent-dir", config.workspace_dir, "--input", str(split),
        "--output", str(tmp_path / "output" / task.prediction_filename),
    ]), split.resolve(), task


def test_inference_shows_the_model_only_the_input_folder_and_scores_separately(inference_arguments):
    arguments, split, _ = inference_arguments
    with (
        patch("agentomics.cli.inference.run_python_in_docker", return_value=0) as docker,
        patch.dict(os.environ, {"HTTPS_PROXY": "http://proxy.example:80"}),
    ):
        assert run_inference_in_docker(arguments, require_evaluation=True) == 0

    model, evaluation = [call.kwargs for call in docker.call_args_list]
    assert f"type=bind,src={split}/input,dst=/inference-input/input,readonly" in model["mounts"]
    assert not any(f"src={split}," in mount for mount in model["mounts"])
    assert f"type=bind,src={split},dst=/evaluation-split,readonly" in evaluation["mounts"]
    assert "HTTPS_PROXY" in evaluation["docker_arguments"]


def test_inference_without_references_skips_scoring_unless_evaluation_is_required(inference_arguments, capsys):
    arguments, split, task = inference_arguments
    (split / task.reference_filename).unlink()
    with patch("agentomics.cli.inference.run_python_in_docker", return_value=0) as docker:
        assert run_inference_in_docker(arguments) == 0
        docker.assert_called_once()
        docker.reset_mock()

        assert run_inference_in_docker(arguments, require_evaluation=True) == 1
        docker.assert_not_called()
    assert f"Evaluation requires the reference file {split / task.reference_filename}" in capsys.readouterr().err


def test_inference_refuses_references_that_the_model_container_could_read(inference_arguments, capsys):
    arguments, split, task = inference_arguments
    arguments.output = split / task.prediction_filename
    with patch("agentomics.cli.inference.run_python_in_docker", return_value=0) as docker:
        assert run_inference_in_docker(arguments) == 1
        docker.assert_not_called()
    assert "outside input/, --agent-dir, --artifacts-dir and the --output folder" in capsys.readouterr().err


def test_inference_refuses_reference_payload_in_output_mount(tmp_path, config_factory, capsys, monkeypatch):
    scorer = GenerationScorer("SCORE", {}, lambda split, predictions: {}, lambda split: None)
    monkeypatch.setitem(GENERATION_SCORERS, "file_scorer", scorer)
    config = config_factory(task_type="conditional_generation", task_metadata={"scorer": "file_scorer"})
    save_config_to_file(config)
    split = tmp_path / "test"
    _write_split(split, "conditional_generation")
    output_dir = split / "files"
    output_dir.mkdir()
    (output_dir / "target.bin").write_bytes(b"target")
    write_jsonl(split / "references.jsonl", [{"id": "r", "request_id": "a", "path": "files/target.bin"}])
    arguments = build_parser().parse_args([
        "--agent-dir", config.workspace_dir, "--input", str(split),
        "--output", str(output_dir / "predictions.jsonl"),
    ])
    with patch("agentomics.cli.inference.run_python_in_docker", return_value=0) as docker:
        assert run_inference_in_docker(arguments) == 1
        docker.assert_not_called()
    assert "target.bin outside input/" in capsys.readouterr().err


def test_reinference_isolates_prediction_files_on_reused_output_path(tmp_path, config_factory, monkeypatch):
    config = config_factory(
        task_type="conditional_generation", task_metadata={"output_format": "file", "output_count": 1},
    )
    save_config_to_file(config)
    iteration = Path("run/iteration_1")
    script = Path(config.workspace_dir) / iteration / "model_inference/inference.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.touch()
    guesses = tmp_path / "predictions.jsonl"

    def generate(*, input_path, output_path, **kwargs):
        request_id, = read_manifest(input_path / "requests.jsonl", requests=True)
        if request_id != "missing":
            (output_path.parent / "result.bin").write_text(request_id, encoding="utf-8")
        write_jsonl(output_path, [{"id": "p", "request_id": request_id, "path": "result.bin"}])

    monkeypatch.setattr("agentomics.runtime.inference_workflow.restore_iteration_environment", lambda *args: tmp_path)
    monkeypatch.setattr("agentomics.runtime.inference_workflow.run_inference_script", generate)
    payloads = []
    for request_id in ("first", "second", "missing"):
        split = tmp_path / request_id
        write_jsonl(split / "input/requests.jsonl", [{"id": request_id, "value": "input"}])
        arguments = Namespace(
            agent_dir=Path(config.workspace_dir), input_path=split, output=guesses,
            iteration_dir=iteration, artifacts_dir=None, all_iterations=False, cpu_only=True,
        )
        if request_id == "missing":
            with pytest.raises(ValueError, match="path must name a file"):
                run_inference_workflow(arguments)
            assert not guesses.exists()
            continue
        run_inference_workflow(arguments)
        record = read_manifest(guesses, allow_file_payloads=True)["p"]
        assert record.request_id == request_id
        payloads.append(guesses.parent / record.path)

    assert payloads[0] != payloads[1]
    assert [path.read_text(encoding="utf-8") for path in payloads] == ["first", "second"]
