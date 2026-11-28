import argparse
import importlib
import pathlib
import sys

import pytest

from agentomics.cli import inference, retrain, run


@pytest.fixture
def run_on_windows(monkeypatch: pytest.MonkeyPatch):
    """The CLI module as imported on Windows, where pathlib.Path follows Windows path rules."""
    monkeypatch.setattr(pathlib, "Path", pathlib.PureWindowsPath)
    yield importlib.reload(run)
    monkeypatch.undo()
    importlib.reload(run)


def test_container_paths_keep_forward_slashes_on_windows(run_on_windows):
    assert str(run_on_windows.CONTAINER_WORKSPACE_DIRECTORY) == "/workspace"
    assert str(run_on_windows.CONTAINER_FORK_SOURCE_DIRECTORY) == "/fork-source"
    assert str(run_on_windows.CONTAINER_CODEX_DIRECTORY) == "/mnt/codex-host"
    # A dataset entry's mount point, as build_dataset_mounts makes it from a Windows dataset folder.
    dataset = pathlib.PureWindowsPath(r"C:\Users\me\datasets\toy")
    assert str(run_on_windows.CONTAINER_DATASETS_DIRECTORY / dataset.name / "train.csv") == "/datasets/toy/train.csv"


def test_inference_passes_the_iteration_folder_with_forward_slashes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[dict] = []
    monkeypatch.setattr(inference, "run_python_in_docker", lambda **kwargs: calls.append(kwargs) or 0)
    (tmp_path / "agent").mkdir()
    (tmp_path / "input.csv").touch()
    arguments = argparse.Namespace(
        image="image",
        agent_dir=tmp_path / "agent",
        input_path=tmp_path / "input.csv",
        output=tmp_path / "predictions.csv",
        iteration_dir=pathlib.PureWindowsPath(r"run\iteration_1"),
        artifacts_dir=None,
        label_col=None,
        all_iterations=False,
        cpu_only=True,
        wandb_prefix=None,
    )

    inference.run_inference_in_docker(arguments)

    python_arguments = calls[0]["python_arguments"]
    assert python_arguments[python_arguments.index("--iteration-dir") + 1] == "run/iteration_1"


def test_retrain_passes_the_iteration_folder_with_forward_slashes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[dict] = []
    monkeypatch.setattr(retrain, "run_python_in_docker", lambda **kwargs: calls.append(kwargs) or 0)
    (tmp_path / "agent").mkdir()
    (tmp_path / "dataset").mkdir()
    # On Windows, --iteration-dir parses to a path with backslashes; the Windows CI job catches that case.
    monkeypatch.setattr(sys, "argv", [
        "agentomics-retrain",
        "--agent-dir", str(tmp_path / "agent"),
        "--dataset-dir", str(tmp_path / "dataset"),
        "--artifacts-dir", str(tmp_path / "artifacts"),
        "--iteration-dir", "run/iteration_1",
    ])

    retrain.main()

    python_arguments = calls[0]["python_arguments"]
    assert python_arguments[python_arguments.index("--iteration-dir") + 1] == "run/iteration_1"
