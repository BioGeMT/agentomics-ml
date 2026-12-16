import os
from argparse import Namespace
from pathlib import Path
import re
from unittest.mock import patch

import pytest

from agentomics.cli.inference import build_parser, run_inference_in_docker
from agentomics.datasets.generation_manifest import read_manifest, read_requests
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
    if task_type == "generation":
        (split / "input").mkdir(parents=True)
        (split / "input" / "requests.jsonl").write_text('{"id": "a", "input": {"value": "input"}}\n', encoding="utf-8")
        (split / "references.jsonl").write_text('{"id": "r", "request_id": "a", "value": "x"}\n', encoding="utf-8")
    else:
        write_split_folder(split)


@pytest.fixture(params=["regression", "generation"])
def inference_arguments(request, tmp_path: Path, config_factory):
    task = get_task(request.param)
    task_metadata = {"scorer": "exact_match"} if task.name == "generation" else {}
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
    scorer = GenerationScorer("SCORE", {}, lambda split, predictions, _metadata: {}, lambda split, _metadata: None)
    monkeypatch.setitem(GENERATION_SCORERS, "file_scorer", scorer)
    config = config_factory(task_type="generation", task_metadata={"scorer": "file_scorer"})
    save_config_to_file(config)
    split = tmp_path / "test"
    _write_split(split, "generation")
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


def test_reinference_replaces_and_cleans_owned_prediction_files(tmp_path, config_factory, monkeypatch):
    config = config_factory(
        task_type="generation", task_metadata={"output_format": "either", "output_count": 1},
    )
    save_config_to_file(config)
    iteration = Path("run/iteration_1")
    script = Path(config.workspace_dir) / iteration / "model_inference/inference.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.touch()
    guesses = tmp_path / "predictions.jsonl"
    artifacts_dir = tmp_path / "predictions.jsonl.files"

    def generate(*, input_path, output_path, **kwargs):
        request_id, = read_requests(input_path / "requests.jsonl")
        if request_id == "inline":
            write_jsonl(output_path, [{"id": "p", "request_id": request_id, "value": "ok"}])
            return
        if request_id != "missing":
            (output_path.parent / f"{request_id}.bin").write_text(request_id, encoding="utf-8")
        write_jsonl(output_path, [{"id": "p", "request_id": request_id, "path": f"{request_id}.bin"}])

    monkeypatch.setattr("agentomics.runtime.inference_workflow.restore_iteration_environment", lambda *args: tmp_path)
    monkeypatch.setattr("agentomics.runtime.inference_workflow.run_inference_script", generate)

    def run_for(request_id: str) -> None:
        split = tmp_path / request_id
        write_jsonl(split / "input/requests.jsonl", [{"id": request_id, "input": {"value": "input"}}])
        arguments = Namespace(
            agent_dir=Path(config.workspace_dir), input_path=split, output=guesses,
            iteration_dir=iteration, artifacts_dir=None, all_iterations=False, cpu_only=True,
        )
        run_inference_workflow(arguments)

    run_for("first")
    assert sorted(p.name for p in artifacts_dir.iterdir()) == ["first.bin"]
    assert (guesses.parent / read_manifest(guesses)["p"].path).read_text(encoding="utf-8") == "first"

    run_for("second")
    assert sorted(p.name for p in artifacts_dir.iterdir()) == ["second.bin"]
    assert (guesses.parent / read_manifest(guesses)["p"].path).read_text(encoding="utf-8") == "second"

    run_for("inline")
    assert not artifacts_dir.exists()
    assert read_manifest(guesses)["p"].value == "ok"

    run_for("third")
    assert sorted(p.name for p in artifacts_dir.iterdir()) == ["third.bin"]

    with pytest.raises(ValueError, match="path must name a file"):
        run_for("missing")
    assert not guesses.exists()
    assert not artifacts_dir.exists()


def test_reinference_refuses_to_delete_unowned_artifacts_directory(tmp_path, config_factory, monkeypatch):
    config = config_factory(
        task_type="generation", task_metadata={"output_format": "file", "output_count": 1},
    )
    save_config_to_file(config)
    iteration = Path("run/iteration_1")
    script = Path(config.workspace_dir) / iteration / "model_inference/inference.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.touch()
    guesses = tmp_path / "predictions.jsonl"
    artifacts_dir = tmp_path / "predictions.jsonl.files"
    artifacts_dir.mkdir()
    user_file = artifacts_dir / "keep.txt"
    user_file.write_text("important", encoding="utf-8")

    split = tmp_path / "split"
    write_jsonl(split / "input/requests.jsonl", [{"id": "a", "input": {"value": "input"}}])
    arguments = Namespace(
        agent_dir=Path(config.workspace_dir), input_path=split, output=guesses,
        iteration_dir=iteration, artifacts_dir=None, all_iterations=False, cpu_only=True,
    )
    with pytest.raises(ValueError, match="Refusing to remove existing artifacts directory"):
        run_inference_workflow(arguments)
    assert user_file.read_text(encoding="utf-8") == "important"
