import argparse
import pathlib
import sys

import pytest

from agentomics.cli import inference, retrain, run
from agentomics.runtime.read_write_utils import save_config_to_file


def test_agent_container_gets_its_paths_with_forward_slashes(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # Only catches backslashes when run on Windows; the Windows CI job runs it.
    datasets = tmp_path / "datasets"
    (datasets / "toy").mkdir(parents=True)
    (datasets / "toy" / "train.csv").touch()
    calls: list[dict] = []
    monkeypatch.setattr(run, "run_python_in_docker", lambda **kwargs: calls.append(kwargs) or 0)
    monkeypatch.setattr(sys, "argv", [
        "agentomics-run", "--dataset", "toy", "--model", "gpt", "--cpu-only",
        "--datasets-dir", str(datasets), "--workspace-dir", str(tmp_path / "workspace"),
    ])

    run.main()

    agent_container = calls[0]
    python_arguments = agent_container["python_arguments"]
    assert python_arguments[python_arguments.index("--workspace-dir") + 1] == "/workspace"
    assert python_arguments[python_arguments.index("--datasets-dir") + 1] == "/datasets"
    assert any(mount.endswith(",dst=/workspace") for mount in agent_container["mounts"])
    assert any(",dst=/datasets/toy/train.csv," in mount for mount in agent_container["mounts"])


def test_inference_passes_the_iteration_folder_with_forward_slashes(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, config_factory,
):
    calls: list[dict] = []
    monkeypatch.setattr(inference, "run_python_in_docker", lambda **kwargs: calls.append(kwargs) or 0)
    config = config_factory(workspace_dir=str(tmp_path / "agent"))
    save_config_to_file(config)
    (tmp_path / "input.csv").write_text("id,feature\n1,0\n", encoding="utf-8")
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

    assert inference.run_inference_in_docker(arguments) == 0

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
