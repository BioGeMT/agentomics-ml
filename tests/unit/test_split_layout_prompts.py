from unittest.mock import Mock, patch

import pytest

from agentomics.agents.prompt_builder import get_system_prompt
from agentomics.agents.steps.data_split import DataSplitOutput, DataSplitStep
from agentomics.agents.steps.model_training import ModelTrainingStep
from agentomics.utils.ml_tasks import get_task, get_task_names
from tests.helpers import create_runtime_step


@pytest.mark.parametrize("task_type", get_task_names())
def test_shared_prompts_use_the_task_split_layout(config_factory, task_type):
    config = config_factory(task_type=task_type, step_sequence=["model_training"], disable_training_reporting=True)
    split = DataSplitOutput(
        train_path=str(config.dataset_dir / "train"),
        val_path=str(config.dataset_dir / "validation"),
        mini_train_path=str(config.dataset_dir / "mini_train"),
        splitting_strategy="provided",
    )
    with (
        patch("agentomics.agents.prompt_builder.get_dataset_knowledge", return_value=""),
        patch("agentomics.agents.prompt_builder.check_gpu_availability", return_value=None),
        patch("agentomics.agents.prompt_builder.get_resources_summary", return_value="CPU"),
        patch("agentomics.agents.steps.model_training.check_gpu_availability", return_value=False),
        patch("agentomics.agents.steps.model_training.require_step_output", return_value=split),
    ):
        system_prompt = get_system_prompt(config)
        training_prompt = create_runtime_step(ModelTrainingStep, config, model=Mock()).step_prompt()

    layout = get_task(task_type).split_layout_description()
    assert system_prompt.count(layout) == 1
    assert training_prompt.count(layout) == 1


@pytest.mark.parametrize("mini_train_only", [False, True])
@pytest.mark.parametrize("task_type", get_task_names())
def test_split_prompt_includes_the_task_split_instructions(config_factory, task_type, mini_train_only):
    config = config_factory(task_type=task_type)
    task = get_task(task_type)
    step = create_runtime_step(DataSplitStep, config, model=Mock())
    with (
        patch("agentomics.agents.steps.data_split.load_current_iteration_index", return_value=1),
        patch.object(step, "_get_latest_split_dir", return_value=config.splits_dir / "split_0"),
        patch.object(step, "_is_mini_train_only", return_value=mini_train_only),
    ):
        prompt = step.step_prompt()

    artifacts = task.split_artifact_instructions(
        config.dataset_dir / "train", mini_train_only=mini_train_only, task_metadata=config.task_metadata,
    )
    validation_instructions, mini_train_instructions = task.split_instructions()
    assert prompt.count("\n            ".join(artifacts.splitlines())) == 1
    assert mini_train_instructions in prompt
    if validation_instructions:
        assert (validation_instructions in prompt) is not mini_train_only


@pytest.mark.parametrize("mini_train_only", [False, True])
def test_generation_split_prompt_switches_to_sample_ids_in_by_sample_mode(config_factory, mini_train_only):
    config = config_factory(
        task_type="generation",
        task_metadata={"scorer": "distribution", "split_mode": "by_sample", "output_count": 4, "distribution_scale": 1.0},
    )
    task = get_task("generation")
    artifacts = task.split_artifact_instructions(
        config.dataset_dir / "train", mini_train_only=mini_train_only, task_metadata=config.task_metadata,
    )
    assert "sample_ids.json" in artifacts
    assert "request_ids.json" not in artifacts


@pytest.mark.parametrize("mini_train_only", [False, True])
def test_generation_split_prompt_locks_to_request_ids_in_by_request_mode(config_factory, mini_train_only):
    config = config_factory(
        task_type="generation",
        task_metadata={"scorer": "exact_match", "split_mode": "by_request", "output_count": 1},
    )
    task = get_task("generation")
    artifacts = task.split_artifact_instructions(
        config.dataset_dir / "train", mini_train_only=mini_train_only, task_metadata=config.task_metadata,
    )
    assert "request_ids.json" in artifacts
    assert "sample_ids.json" not in artifacts


def test_generation_split_prompt_lets_agent_choose_when_split_mode_is_omitted(config_factory):
    config = config_factory(
        task_type="generation",
        task_metadata={"scorer": "distribution", "output_count": 4, "distribution_scale": 1.0},
    )
    task = get_task("generation")
    artifacts = task.split_artifact_instructions(
        config.dataset_dir / "train", mini_train_only=False, task_metadata=config.task_metadata,
    )
    assert "request_ids.json" in artifacts
    assert "sample_ids.json" in artifacts
    assert "dataset_description.md" in artifacts
    assert "never mix" in artifacts
