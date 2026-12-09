from __future__ import annotations

from collections.abc import Callable
import os
from tempfile import TemporaryDirectory
import traceback
from pathlib import Path

from pydantic import Field
from pydantic_ai import ModelRetry, RunContext
from agentomics.datasets.data_contract import (
    MINI_TRAIN_SPLIT,
    SUPPLEMENTARY_DIR_NAME,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)

from agentomics.agents.steps.base import AgentomicsAgenticStep, AgenticStepOutput
from agentomics.agents.steps.data_split import DataSplitStep
from agentomics.agents.steps.model_training import ModelTrainingStep
from agentomics.runtime.inference_runner import compute_metrics, run_inference_on_split
from agentomics.runtime.read_write_utils import (
    does_file_contain_iteration_pattern,
    does_file_contain_string,
    load_dataset_metadata,
)
from agentomics.runtime.step_outputs import require_step_output
from agentomics.utils.ml_tasks import get_task
from agentomics.utils.text_processing_utils import collapse_repeated_lines, concise_output


class ModelInferenceOutput(AgenticStepOutput):
    path_to_inference_file: str = Field(description="Absolute path to the generated inference.py")
    inference_summary: str = Field(description="Short summary of the inference implementation")
    unresolved_issues: str | None = Field(
        description=(
            "Issues that remain unresolved and could impact performance and/or metrics. "
            "(e.g. expected GPU to be available but is inaccessible during inference, "
            "foundation model could not be loaded, etc...). Can be empty."
        )
    )

class ModelInferenceStep(AgentomicsAgenticStep):
    step_id = "model_inference"
    display_name = "INFERENCE"
    output_type = ModelInferenceOutput

    def step_validators(self) -> list[Callable]:
        async def validate_inference(ctx: RunContext[dict], result: ModelInferenceOutput) -> ModelInferenceOutput:
            self._validate_inference_file(result.path_to_inference_file)
            self._validate_dry_run()
            return result
        return [validate_inference]

    def step_prompt(self) -> str:
        model_training = require_step_output(self.config, ModelTrainingStep.step_id, self.config.current_iteration_dir)
        task = get_task(self.config.task_type)
        output_file_description = task.inference_output_description(
            load_dataset_metadata(self.config)["task_metadata"],
        )

        return f"""
        Your next task: create inference.py file.
        If your model can be accelerated by GPU, implement the code to use GPU.
        The inference script must produce output for every single input sample. Don't skip any samples.
        The inference script must use the same architecture as your current trained model from 'train.py' and use the artifacts produced by that script (located at '{model_training.path_to_artifacts_dir}').
        The inference script will be taking the following named arguments:
        --input (a split input folder path). This folder has the same structure as train/input and contains no references, such as labels.
        --output (the output file path). {output_file_description}
        --artifacts-dir (the folder that contains training artifacts from the training step that are needed to run inference (for example model weights, tokenizers, etc..). The following dir should be used as a default: '{model_training.path_to_artifacts_dir}'. If a different path is provided, your script must adapt to the new source. You can assume the artifact files will always have the same name.
        The script must not accept any other parameters.
        """

    def _validate_inference_file(self, inference_file_path: str) -> None:
        self._validate_inference_file_exists(inference_file_path)
        self._validate_inference_file_location(inference_file_path)
        self._validate_inference_file_references(inference_file_path)

    def _validate_inference_file_exists(self, inference_file_path: str) -> None:
        if not os.path.exists(inference_file_path):
            raise ModelRetry(f"Inference file does not exist at {inference_file_path}")
        if os.path.islink(inference_file_path):
            raise ModelRetry(
                f"Inference file ({inference_file_path}) cannot be a symbolic link, create a non-symlinked copy of it."
            )

    def _validate_inference_file_location(self, inference_file_path: str) -> None:
        workspace_dir = self.config.current_step_dir
        workspace_root = workspace_dir.resolve(strict=False)
        candidate_path = Path(inference_file_path).expanduser().resolve(strict=False)
        if not candidate_path.is_relative_to(workspace_root):
            raise ModelRetry(f"{inference_file_path} must stay inside {workspace_dir}.")

    def _validate_inference_file_references(self, inference_file_path: str) -> None:
        if does_file_contain_iteration_pattern(inference_file_path):
            raise ModelRetry(
                "Inference file contains path containing a forbidden string 'iteration_' or references an "
                "iteration folder, which will not accessible during final testing. If you want to re-use "
                "a file from a past iteration, copy it into the current working directory and use its path."
            )
        reference_filename = get_task(self.config.task_type).reference_filename
        if does_file_contain_string(inference_file_path, reference_filename):
            raise ModelRetry(f"Inference file references {reference_filename}, which is outside the inference input.")
        dataset_supplementary_path = self.config.supplementary_dir
        if dataset_supplementary_path.is_dir() and does_file_contain_string(
            inference_file_path, SUPPLEMENTARY_DIR_NAME + "/"
        ):
            raise ModelRetry(
                "Inference file references supplementary/. "
                "The inference script receives only the input/ folder and must not depend on supplementary/."
            )
        data_split = require_step_output(self.config, DataSplitStep.step_id, self.config.current_iteration_dir)
        for split_name, split_path in [
            (TRAIN_SPLIT, data_split.train_path),
            (VALIDATION_SPLIT, data_split.val_path),
            (MINI_TRAIN_SPLIT, data_split.mini_train_path),
        ]:
            if does_file_contain_string(inference_file_path, split_path):
                raise ModelRetry(
                    f"Inference file references the {split_name} split path. "
                    "The inference script must not depend on any split data — it receives only --input and --artifacts-dir at runtime."
                )

    def _validate_dry_run(self) -> None:
        dataset_metadata = load_dataset_metadata(self.config)
        model_training = require_step_output(self.config, ModelTrainingStep.step_id, self.config.current_iteration_dir)
        data_split = require_step_output(self.config, DataSplitStep.step_id, self.config.current_iteration_dir)
        evaluation_stage = "dry_run"
        split_path = Path(data_split.mini_train_path)
        task = get_task(self.config.task_type)
        with TemporaryDirectory(dir=self.config.current_step_dir) as directory:
            output_path = Path(directory) / task.evaluation_filename(evaluation_stage)
            try:
                inference_result = run_inference_on_split(
                    split_path=split_path,
                    output_path=output_path,
                    conda_env_path=self.config.shared_environment_path,
                    inference_script_path=self.config.current_step_dir / "inference.py",
                    training_artifacts_dir=Path(model_training.path_to_artifacts_dir),
                    task=task,
                )
            except ValueError as error:
                raise ModelRetry(str(error)) from error
            if inference_result.returncode != 0:
                print("DRY RUN EVAL FAIL during inference:", inference_result.stderr)
                message = collapse_repeated_lines(f"Inference script validation failed: {str(inference_result)}")
                raise ModelRetry(concise_output(message))
            if not output_path.is_file():
                inference_summary = concise_output(collapse_repeated_lines(str(inference_result)))
                raise ModelRetry(f"Inference doesn't produce predictions. Stderr/stdout: {inference_summary}")
            try:
                task.validate_predictions(split_path, output_path, self.config.task_metadata)
            except ValueError as error:
                raise ModelRetry(str(error)) from error
            self._compute_dry_run_metrics(
                output_path=output_path,
                split_dir=split_path,
                task_type=dataset_metadata["task_type"],
                evaluation_stage=evaluation_stage,
            )
        print("DRY RUN EVAL SUCCESS")

    def _compute_dry_run_metrics(
        self,
        output_path: Path,
        split_dir: Path,
        task_type: str,
        evaluation_stage: str,
    ) -> None:
        try:
            compute_metrics(
                results_file=output_path,
                split_dir=split_dir,
                task_type=task_type,
                evaluation_stage=evaluation_stage,
                task_metadata=self.config.task_metadata,
            )
        except Exception:
            message = concise_output(collapse_repeated_lines(f"FAIL DURING DRY RUN METRICS COMPUTATION. {traceback.format_exc()}"))
            print(message)
            raise ModelRetry(message)
