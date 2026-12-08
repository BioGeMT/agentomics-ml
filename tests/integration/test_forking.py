import argparse
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from agentomics.cli.run_arguments import add_run_arguments
from agentomics.datasets.data_contract import PREPARED_DATASETS_DIR_NAME
from agentomics.run_agent import initialize_run
from agentomics.runtime import run_workflow, setup_fork
from agentomics.runtime.git_checkpoints import (
    commit_iteration_end,
    commit_step_checkpoint,
    initialize_repo_if_needed,
)
from agentomics.runtime.read_write_utils import (
    get_next_iteration_index,
    load_config_from_run_dir,
    load_dataset_metadata,
    save_config_to_file,
)
from agentomics.runtime.setup_fork import fork_run
from agentomics.utils.config import Config


def test_fork_creates_isolated_workspace_from_checkpoint(
    tmp_path: Path,
    config_factory,
):
    source_workspace = tmp_path / "source-workspace"
    target_workspace = tmp_path / "target-workspace"
    source_config = config_factory(
        agent_id="source",
        workspace_dir=str(source_workspace),
    )
    dataset_metadata = {
        "task_type": "classification",
        "input_structure": ["input"],
        "task_metadata": {"label_to_scalar": {"negative": 0, "positive": 1}},
    }
    initialize_run(source_config, dataset_metadata)
    source_config.wandb_run_id = "source-wandb-run"
    save_config_to_file(source_config)

    descriptor = source_config.shared_dir / Config.ENVIRONMENT_DESCRIPTOR_FILENAME
    descriptor.write_text(
        "channels:\n"
        "  - conda-forge\n"
        "dependencies:\n"
        "  - python=3.12\n",
        encoding="utf-8",
    )
    script = source_config.shared_dir / "train.py"
    checkpoint_script = f'data = "{source_workspace}/run/shared/data.csv"\n'
    script.write_text(checkpoint_script, encoding="utf-8")

    dataset_file = tmp_path / "datasets" / "toy" / "train" / "input" / "image.png"
    dataset_file.parent.mkdir(parents=True)
    dataset_file.write_text("pixel data", encoding="utf-8")
    split_input = source_config.splits_dir / "split_0" / "train" / "input"
    split_input.mkdir(parents=True)
    split_link = split_input / dataset_file.name
    split_link.symlink_to(dataset_file)

    commit_step_checkpoint(source_config, iteration=0, step_id="data_split")

    script.write_text("uncommitted source change\n", encoding="utf-8")
    transient_dataset = (
        source_workspace
        / PREPARED_DATASETS_DIR_NAME
        / "converted"
        / "marker.txt"
    )
    transient_dataset.parent.mkdir(parents=True)
    transient_dataset.write_text("transient", encoding="utf-8")
    report = source_workspace / "reports" / "markdown" / "report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("report", encoding="utf-8")
    log = source_workspace / "logs" / "run_logs" / "latest.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("log", encoding="utf-8")
    # A later iteration's folder must not appear in a fork from an earlier checkpoint,
    # even when it holds only gitignored files such as __pycache__/.
    leftover_pycache = (
        source_config.iteration_dir(1) / "helpers" / "__pycache__" / "training_reporter.cpython-312.pyc"
    )
    leftover_pycache.parent.mkdir(parents=True)
    leftover_pycache.touch()

    fork_run(
        source_workspace_dir=source_workspace,
        target_agent_id="target",
        target_workspace_dir=target_workspace,
        fork_from_step="data_split",
        fork_from_iteration=0,
    )

    target_config = load_config_from_run_dir(target_workspace / Config.RUN_DIRNAME)
    assert target_config.agent_id == "target"
    assert target_config.workspace_dir == str(target_workspace)
    assert target_config.wandb_run_id is None
    assert load_dataset_metadata(target_config) == dataset_metadata

    target_script = target_config.shared_dir / script.name
    assert target_script.read_text(encoding="utf-8") == (
        f'data = "{target_workspace}/run/shared/data.csv"\n'
    )
    assert script.read_text(encoding="utf-8") == "uncommitted source change\n"

    target_split_link = (
        target_config.splits_dir / "split_0" / "train" / "input" / dataset_file.name
    )
    assert target_split_link.is_symlink()
    assert os.readlink(target_split_link) == str(dataset_file)
    assert target_split_link.read_text(encoding="utf-8") == "pixel data"

    assert not (target_workspace / PREPARED_DATASETS_DIR_NAME).exists()
    assert not (target_workspace / "reports").exists()
    assert not (target_workspace / "logs").exists()
    assert not target_config.iteration_dir(1).exists()


@pytest.mark.parametrize(
    ("fork_options", "expected_next_index", "expected_limit", "expected_message"),
    [
        pytest.param([], None, None, "Add --iterations 1", id="exhausted"),
        pytest.param(["--iterations", "2"], 5, 7, "", id="extend"),
        pytest.param(
            ["--fork-from-iteration", "2", "--fork-from-step", "end"],
            3,
            5,
            "2 of 5 planned iterations remaining",
            id="earlier-checkpoint",
        ),
        pytest.param(
            ["--iterations", "0"], None, None, "must be a positive number", id="zero"
        ),
        pytest.param(
            ["--iterations", "-1"], None, None, "must be a positive number", id="negative"
        ),
    ],
)
def test_fork_workflow_iteration_budget(
    tmp_path,
    config_factory,
    monkeypatch,
    capsys,
    fork_options,
    expected_next_index,
    expected_limit,
    expected_message,
):
    source_workspace = tmp_path / "source"
    target_workspace = tmp_path / "fork"
    source_config = config_factory(
        agent_id="source", workspace_dir=str(source_workspace), iterations=5
    )
    save_config_to_file(source_config)
    initialize_repo_if_needed(source_config)

    snapshot_metadata = (
        source_config.best_iteration_snapshot_dir
        / Config.RUNTIME_INFO_DIRNAME
        / Config.ITERATION_METADATA_FILENAME
    )
    snapshot_metadata.parent.mkdir(parents=True)
    snapshot_metadata.write_text("{}", encoding="utf-8")
    for iteration in range(5):
        iteration_dir = source_config.iteration_dir(iteration)
        iteration_dir.mkdir()
        (iteration_dir / "checkpoint.txt").touch()
        commit_iteration_end(source_config, iteration)

    monkeypatch.setenv("AGENT_ID", "fork")
    monkeypatch.setenv("AGENTOMICS_VERBOSITY", "default")
    monkeypatch.setattr(run_workflow, "prepare_codex_credentials", Mock())
    monkeypatch.setattr(setup_fork, "ensure_environment_from_descriptor", Mock())
    provision_key = Mock(return_value="test-key-hash")
    monkeypatch.setattr(run_workflow, "_create_temporary_api_key", provision_key)
    monkeypatch.setattr(run_workflow, "_finalize_temporary_api_key", Mock())
    run_agent = Mock(return_value=0)
    monkeypatch.setattr(run_workflow, "run_agent_interactive", run_agent)

    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    arguments = parser.parse_args([
        "--fork-from-run", str(source_workspace),
        "--workspace-dir", str(target_workspace),
        "--use-provisioning-key",
        *fork_options,
    ])
    exit_code = run_workflow.run_workflow(arguments)
    output = capsys.readouterr()

    if expected_limit is None:
        assert exit_code == 2
        assert expected_message in output.err
        assert "Run finished" not in output.out
        provision_key.assert_not_called()
        run_agent.assert_not_called()
    else:
        assert exit_code == 0
        assert output.err == ""
        if expected_message:
            assert expected_message in output.out
        provision_key.assert_called_once()
        run_agent.assert_called_once()
        resolved_arguments, checkpoint_config = run_agent.call_args.args
        assert get_next_iteration_index(checkpoint_config) == expected_next_index
        assert resolved_arguments.iterations == expected_limit
