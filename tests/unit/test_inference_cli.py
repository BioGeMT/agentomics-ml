import os
from pathlib import Path
import re
from unittest.mock import patch

import pytest

from agentomics.cli.inference import build_parser, run_inference_in_docker
from agentomics.runtime.read_write_utils import save_config_to_file
from agentomics.utils.ml_tasks import get_task
from tests.helpers import write_split_folder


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
