from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from agentomics.agents.prompt_builder import get_system_prompt
from agentomics.agents.steps.model_training import ModelTrainingStep
from agentomics.utils.ml_tasks import get_task


class SplitLayoutPromptTest(TestCase):
    def test_shared_prompts_use_the_registered_task_split_layout(self):
        with (
            TemporaryDirectory() as directory,
            patch("agentomics.agents.prompt_builder.get_dataset_knowledge", return_value=""),
            patch("agentomics.agents.prompt_builder.check_gpu_availability", return_value=None),
            patch("agentomics.agents.prompt_builder.get_resources_summary", return_value="CPU"),
            patch("agentomics.agents.steps.model_training.check_gpu_availability", return_value=False),
            patch("agentomics.agents.steps.model_training.require_step_output") as require_split,
        ):
            root = Path(directory)
            require_split.return_value = SimpleNamespace(
                train_path=root / "train",
                val_path=root / "validation",
                mini_train_path=root / "mini_train",
            )
            for task_type in ("classification", "regression", "conditional_generation"):
                with self.subTest(task_type=task_type):
                    config = SimpleNamespace(
                        task_type=task_type,
                        dataset_dir=root,
                        supplementary_dir=root / "supplementary",
                        step_sequence=["model_training"],
                        shared_environment_path=root / "env",
                        current_iteration_dir=root,
                        disable_training_reporting=True,
                    )
                    layout = get_task(task_type).split_layout_description()
                    system_prompt = get_system_prompt(config)
                    training_prompt = ModelTrainingStep.step_prompt(SimpleNamespace(config=config))

                    self.assertEqual(system_prompt.count(layout), 1)
                    self.assertEqual(training_prompt.count(layout), 1)
                    self.assertIn("The inference script receives only input/ from the split.", system_prompt)
