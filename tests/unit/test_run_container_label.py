import sys
from pathlib import Path

import pytest

from agentomics.cli import run
from agentomics.runtime.read_write_utils import save_config_to_file


def test_every_container_of_a_run_is_labelled_with_its_workspace_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config_factory,
):
    datasets = tmp_path / "datasets"
    (datasets / "toy" / "test_holdout").mkdir(parents=True)
    workspace = tmp_path / "toy-20261103-091800"
    save_config_to_file(config_factory(workspace_dir=str(workspace)))
    docker_arguments: list[list[str]] = []
    monkeypatch.setattr(run, "run_python_in_docker", lambda **kwargs: docker_arguments.append(kwargs["docker_arguments"]) or 0)
    monkeypatch.setattr(
        run,
        "run_inference_in_docker",
        lambda arguments, extra_docker_arguments=(), *, require_evaluation=False: docker_arguments.append(list(extra_docker_arguments)) or 0,
    )
    monkeypatch.setattr(sys, "argv", [
        "agentomics-run", "--dataset", "toy", "--model", "gpt", "--cpu-only",
        "--datasets-dir", str(datasets), "--workspace-dir", str(workspace),
    ])

    assert run.main() == 0

    # The agent, the test evaluation and the reporting containers.
    assert len(docker_arguments) == 3
    for arguments in docker_arguments:
        assert arguments[arguments.index("--label") + 1] == "agentomics.workspace=toy-20261103-091800"
