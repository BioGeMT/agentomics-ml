import math
from collections import Counter
from types import SimpleNamespace

import pytest

from agentomics.run_logging import logging_helpers
from agentomics.run_logging.logging_helpers import log_iteration_metrics, log_run_metrics
from agentomics.runtime.read_write_utils import (
    archive_current_iteration,
    get_last_successful_iteration,
    get_next_iteration_index,
    initialize_current_iteration_workspace,
    load_iteration_state,
    update_current_iteration_state,
)
from agentomics.runtime.run_lifecycle import prepare_iteration_workspace
from agentomics.runtime.step_outputs import save_step_output
from agentomics.utils.config import Config


def _create_archived_iteration(
    config: Config,
    iteration: int,
    *,
    status: str = "success",
) -> None:
    prepare_iteration_workspace(config, iteration=iteration)
    update_current_iteration_state(config, ended_at=110.0, status=status)
    archive_current_iteration(config, iteration)


def test_archive_moves_current_iteration_to_numbered_directory(initialized_run_config):
    _create_archived_iteration(initialized_run_config, iteration=0)

    assert initialized_run_config.iteration_dir(0).is_dir()
    assert not initialized_run_config.current_iteration_dir.exists()


def test_next_iteration_index_advances_after_each_archive(initialized_run_config):
    assert get_next_iteration_index(initialized_run_config) == 0

    _create_archived_iteration(initialized_run_config, iteration=0)
    assert get_next_iteration_index(initialized_run_config) == 1

    _create_archived_iteration(initialized_run_config, iteration=1)
    assert get_next_iteration_index(initialized_run_config) == 2


def test_last_successful_iteration_skips_failed_iterations(initialized_run_config):
    _create_archived_iteration(initialized_run_config, iteration=0, status="success")
    _create_archived_iteration(initialized_run_config, iteration=1, status="failed")

    assert get_last_successful_iteration(initialized_run_config) == 0


def test_last_successful_iteration_is_none_when_every_iteration_failed(
    initialized_run_config,
):
    _create_archived_iteration(initialized_run_config, iteration=0, status="failed")

    assert get_last_successful_iteration(initialized_run_config) is None


def test_iteration_state_updates_preserve_unchanged_fields(initialized_run_config):
    prepare_iteration_workspace(initialized_run_config, iteration=0)
    original_state = load_iteration_state(initialized_run_config.current_iteration_dir)

    update_current_iteration_state(initialized_run_config, status="running")
    update_current_iteration_state(initialized_run_config, ended_at=112.5)

    state = load_iteration_state(initialized_run_config.current_iteration_dir)
    assert state["started_at"] == original_state["started_at"]
    assert state["ended_at"] == 112.5
    assert state["status"] == "running"


def test_current_iteration_workspace_initialization_is_idempotent(
    initialized_run_config,
):
    initialize_current_iteration_workspace(initialized_run_config)
    initialize_current_iteration_workspace(initialized_run_config)

    assert initialized_run_config.current_iteration_dir.is_dir()


def test_architecture_table_retains_successful_and_failed_archived_iterations(initialized_run_config, monkeypatch):
    config = initialized_run_config
    prepare_iteration_workspace(config, iteration=0)
    save_step_output(config.current_iteration_dir / "model_architecture", "model_architecture", {
        "architecture": "Random forest", "hyperparameters": "100 trees",
        "categories": {"families": ["random_forest"], "is_ensemble": False},
    })
    save_step_output(config.current_iteration_dir / "model_training", "model_training", {
        "path_to_train_file": "train.py", "path_to_model_file": "training_artifacts/model.pkl",
        "path_to_artifacts_dir": "training_artifacts", "training_summary": "Used a linear fallback",
        "unresolved_issues": None,
        "trained_categories": {"families": ["linear"], "is_ensemble": False},
    })
    update_current_iteration_state(config, ended_at=110.0, status="success")
    archive_current_iteration(config, 0)

    prepare_iteration_workspace(config, iteration=1)
    save_step_output(config.current_iteration_dir / "model_architecture", "model_architecture", {
        "architecture": "Older CNN plan", "hyperparameters": "3 layers",
    })
    update_current_iteration_state(config, ended_at=120.0, status="failed", failed_step="model_training")
    archive_current_iteration(config, 1)

    logged = []
    monkeypatch.setattr(logging_helpers, "is_wandb_active", lambda: True)
    monkeypatch.setattr(logging_helpers.wandb, "log", lambda data, *, step: logged.append((data, step)))

    logging_helpers.log_architecture_table(config, iteration=1)

    payload, step = logged[0]
    table = payload["architectures"]
    assert step == 1
    assert table.columns == ["iteration", "planned", "trained", "ensemble", "architecture", "hyperparameters", "outcome"]
    assert table.data == [
        [0, "random_forest", "linear", False, "Random forest", "100 trees", "success"],
        [1, "", "", None, "Older CNN plan", "3 layers", "failed at model_training"],
    ]


def test_run_metrics_sum_tokens_over_all_steps_of_the_iteration():
    usage = {
        "data_exploration": Counter(input_tokens=300, output_tokens=40, tool_calls=3, cost=0.5),
        "model_training": Counter(input_tokens=200, output_tokens=10, tool_calls=2, cost=0.25),
    }

    values = log_run_metrics(
        iteration=0,
        iteration_state={"started_at": 100.0, "ended_at": 160.5, "status": "success"},
        usage=usage,
    )

    assert values == {
        "usage/input_tokens": 500,
        "usage/output_tokens": 50,
        "usage/tool_calls": 5,
        "usage/cost": 0.75,
        "usage/duration": 60.5,
        "iteration/failed": 0,
    }


def test_run_metrics_flag_a_failed_iteration():
    values = log_run_metrics(
        iteration=0,
        iteration_state={"started_at": 100.0, "ended_at": 101.0, "status": "failed"},
        usage={},
    )

    assert values["iteration/failed"] == 1


def test_run_metrics_cost_is_unknown_when_any_model_call_had_no_price():
    values = log_run_metrics(
        iteration=0,
        iteration_state={"started_at": 0.0, "ended_at": 1.0, "status": "success"},
        usage={
            "data_exploration": Counter(cost=0.5),
            "model_training": Counter(cost=0.25, unpriced_requests=1),
        },
    )

    assert math.isnan(values["usage/cost"])


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        pytest.param(
            {"validation/AUROC": 0.91, "validation/ACC": 0.8, "train/AUROC": 0.99},
            0.91,
            id="configured-validation-metric",
        ),
        pytest.param({"train/AUROC": 0.99}, math.nan, id="only-train-metric-reported"),
        pytest.param({}, math.nan, id="no-metrics-reported"),
    ],
)
def test_iteration_metrics_return_the_main_validation_metric(metrics, expected):
    value = log_iteration_metrics(metrics=metrics, iteration=0, task_type="classification", val_metric="AUROC")

    assert value == pytest.approx(expected, nan_ok=True)


def test_run_metrics_are_logged_to_wandb_under_usage_and_iteration_prefixes_with_running_totals(monkeypatch):
    logged = {}

    run = SimpleNamespace(summary={})

    def fake_log(payload, step):
        logged[step] = payload
        run.summary.update(payload)

    monkeypatch.setattr(logging_helpers.wandb, "run", run)
    monkeypatch.setattr(logging_helpers.wandb, "log", fake_log)

    for iteration, status in enumerate(["success", "failed"]):
        log_run_metrics(
            iteration=iteration,
            iteration_state={"started_at": 0.0, "ended_at": 10.0, "status": status},
            usage={"model_training": Counter(input_tokens=100, output_tokens=5, tool_calls=4, cost=0.5)},
        )

    assert logged[1] == {
        "usage/input_tokens": 100,
        "usage/output_tokens": 5,
        "usage/tool_calls": 4,
        "usage/cost": 0.5,
        "usage/duration": 10.0,
        "iteration/failed": 1,
        "usage/input_tokens_total": 200,
        "usage/output_tokens_total": 10,
        "usage/tool_calls_total": 8,
        "usage/cost_total": 1.0,
        "usage/duration_total": 20.0,
        "iteration/failed_total": 1,
        "usage/model_training/input_tokens": 100,
        "usage/model_training/output_tokens": 5,
        "usage/model_training/tool_calls": 4,
        "usage/model_training/cost": 0.5,
        "usage/model_training/input_tokens_total": 200,
        "usage/model_training/output_tokens_total": 10,
        "usage/model_training/tool_calls_total": 8,
        "usage/model_training/cost_total": 1.0,
    }
