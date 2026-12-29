from __future__ import annotations

from collections.abc import Callable
import os
import shutil
import traceback
from pathlib import Path

from pydantic import Field
from pydantic_ai import ModelRetry, RunContext

import agentomics.agents.injectables.training_reporter as _training_reporter_module
from agentomics.agents.steps.base import AgentomicsAgenticStep, AgenticStepOutput
from agentomics.agents.steps.data_split import DataSplitStep
from agentomics.agents.steps.model_architecture import ARCHITECTURE_NOTATION, Architecture
from agentomics.datasets.data_contract import SUPPLEMENTARY_DIR_NAME
from agentomics.runtime.conda_utils import run_python_in_environment
from agentomics.runtime.read_write_utils import does_file_contain_iteration_pattern, does_file_contain_string
from agentomics.runtime.step_outputs import require_step_output
from agentomics.runtime.system_resources import check_gpu_availability
from agentomics.runtime.filesystem import find_symlinks_in_dir
from agentomics.utils.text_processing_utils import collapse_repeated_lines, concise_output


class ModelTrainingOutput(AgenticStepOutput):
    path_to_train_file: str = Field(description="Absolute path to the generated 'train.py'")
    path_to_model_file: str = Field(description="Absolute path to the trained model file")
    path_to_artifacts_dir: str = Field(
        description=(
            "Absolute path to the folder with artifacts produced by training. "
            "Must be called 'training_artifacts'. "
            "(This folder should be the parent of path_to_model_file and a sibling to train.py)"
        )
    )
    training_summary: str = Field(
        description="Short summary of the training implementation. Don't include any metrics in this summary."
    )
    trained_architecture: Architecture = Field(
        description=f"Architecture you actually trained, which may differ from the plan. {ARCHITECTURE_NOTATION}",
    )
    unresolved_issues: str | None = Field(
        description=(
            "Issues that remain unresolved and could impact performance and/or metrics. "
            "(e.g. expected GPU to be available but is inaccessible during training, "
            "foundation model could not be loaded, etc...). Can be empty."
        )
    )

class ModelTrainingStep(AgentomicsAgenticStep):
    step_id = "model_training"
    display_name = "TRAINING"
    output_type = ModelTrainingOutput

    def injected_scripts(self) -> list[Path]:
        if self.config.disable_training_reporting:
            return []
        return [Path(_training_reporter_module.__file__)]

    def step_validators(self) -> list[Callable]:
        async def validate_training(ctx: RunContext[dict], result: ModelTrainingOutput) -> ModelTrainingOutput:
            if not os.path.exists(result.path_to_train_file):
                raise ModelRetry(f"Train file does not exist. {result.path_to_train_file}")
            if Path(result.path_to_train_file).name.strip() != "train.py":
                raise ModelRetry(f"Train file must be called 'train.py' , currently is named {Path(result.path_to_train_file).name.strip()}")
            if os.path.islink(result.path_to_train_file):
                raise ModelRetry(f"Train file ({result.path_to_train_file}) cannot be a symbolic link, create a non-symlinked copy of it.")
            if not os.path.exists(result.path_to_model_file):
                raise ModelRetry(f"Model file does not exist at {result.path_to_model_file}")
            workspace_dir = self.config.current_step_dir
            workspace_root = workspace_dir.resolve(strict=False)
            if Path(result.path_to_train_file).resolve().parent != workspace_root:
                raise ModelRetry(f"Train file must be created directly in {workspace_dir} as train.py.")
            for candidate_path in [result.path_to_train_file, result.path_to_artifacts_dir, result.path_to_model_file]:
                if not Path(candidate_path).expanduser().resolve(strict=False).is_relative_to(workspace_root):
                    raise ModelRetry(f"{candidate_path} must stay inside {workspace_dir}.")
            if Path(result.path_to_artifacts_dir).name.strip() != "training_artifacts":
                raise ModelRetry(f"The artifacts folder produced by training must be called 'training_artifacts', currently is named {Path(result.path_to_artifacts_dir).name.strip()}")
            if (Path(result.path_to_train_file).resolve().parent / "training_artifacts").resolve() != Path(result.path_to_artifacts_dir).resolve():
                raise ModelRetry("The artifacts folder produced by training must be a sibling to train.py.")
            if Path(result.path_to_artifacts_dir).resolve() not in Path(result.path_to_model_file).resolve().parents:
                raise ModelRetry(f"Model file ({result.path_to_model_file}) must be inside the artifacts folder ({result.path_to_artifacts_dir})")
            try:
                if does_file_contain_iteration_pattern(result.path_to_train_file):
                    raise ModelRetry(f"Train file ({result.path_to_train_file}) contains path containing a forbidden string 'iteration_' or references an iteration folder, which will not accessible during final testing. If you want to re-use a file from a past iteration, copy it into the current working directory and use its path.")
                dataset_supplementary_path = self.config.supplementary_dir
                if dataset_supplementary_path.is_dir() and does_file_contain_string(
                    result.path_to_train_file, SUPPLEMENTARY_DIR_NAME + "/"
                ):
                    raise ModelRetry(
                        "Train file references supplementary/. "
                        "Do not use supplementary/ directly in train.py. "
                        "If you need those files, copy them into your current working directory."
                    )
            except SyntaxError as error:
                raise ModelRetry(f"Train file ({result.path_to_train_file}) has invalid Python syntax: {error}") from error
            artifact_symlinks = [path.relative_to(result.path_to_artifacts_dir) for path in find_symlinks_in_dir(result.path_to_artifacts_dir)]
            if artifact_symlinks:
                raise ModelRetry(
                    f"training_artifacts/ must contain training outputs, not symlinks: {artifact_symlinks[:10]}"
                )
            mini_train_path = ctx.deps["mini_train_path"]
            model_relative_path = Path(result.path_to_model_file).resolve().relative_to(
                Path(result.path_to_artifacts_dir).resolve()
            )
            created_files_names = self._validate_training_run(
                train_data_path=mini_train_path, # Using mini train for both for quick validation
                valid_data_path=mini_train_path,
                train_script_path=result.path_to_train_file,
                model_relative_path=model_relative_path,
            )
            existing_files_names = [path.name for path in Path(result.path_to_artifacts_dir).iterdir()]

            if set(created_files_names) != set(existing_files_names):
                extras_in_submitted_folder = set(existing_files_names) - set(created_files_names)
                extras_in_retrain_folder = set(created_files_names) - set(existing_files_names)
                if extras_in_submitted_folder:
                    error_msg = "Artifacts directory contains extra files, probably from a previous failed training attempt.\n"
                    error_msg += f"Files created using the current training script: {created_files_names}\n"
                    error_msg += f"Files existing in artifacts directory: {existing_files_names}\n"
                    error_msg += f"Extra files that should be cleaned up: {list(extras_in_submitted_folder)}\n"
                    error_msg += f"Please clean up the artifacts directory at {result.path_to_artifacts_dir} and try again."
                    raise ModelRetry(error_msg)
                print(
                    "Warning: Training script creates some extra files compared to the submitted training artifacts: "
                    f"{extras_in_retrain_folder}"
                )

            return result
        return [validate_training]

    def step_prompt(self) -> str:
        reporting_requirement = "" if self.config.disable_training_reporting else f"""
        - Always report training status using the helpers package:
          from helpers.training_reporter import TrainingReporter
          reporter = TrainingReporter()
        - Use reporter.report_epoch(...) whenever your chosen training API naturally exposes epoch summaries or epoch callbacks.
        - You may also use reporter.report_batch(...) for long epochs when your chosen training API already exposes a true batch loop or batch callback and the extra reporting is cheap. Do not invent pseudo-batches or rewrite the training approach just to force batch-level reporting.
        - When you report a validation metric, pass val_metric_name="{self.config.val_metric}" and val_metric=<value> to reporter.report_epoch(...).
        - If your chosen library exposes useful callbacks for progress reporting, prefer using those callbacks instead of ad-hoc print statements.
        - If the chosen training API exposes no real epoch or batch progress hooks, call reporter.report_unavailable("...") once with a concrete reason, you must then call report_epoch(...) at the end of training to report final metrics.
        - If you implement early stopping and know how many epochs remain before stopping, include early_stopping_patience_remaining in reporter.report_epoch(...).
"""
        data_split = require_step_output(self.config, DataSplitStep.step_id, self.config.current_iteration_dir)
        return f"""
        Your next task: implement training code and train your model.
        Training guidelines:
        - Train until validation performance stops improving, and output the best checkpoint.
        - Save only artifacts needed for inference (model file, tokenizers, small preprocessing metadata, small copied source files needed by inference, etc...).
        - Do not save regenerable caches, intermediate data, downloaded resources, or diagnostic outputs in training_artifacts or leave them elsewhere in the step directory.
        - If large intermediate files are needed during training, keep them in a temporary cache directory under the current step directory, outside training_artifacts, and delete that cache before the script exits.
        - If you failed to implement your intended model, when you call the final_result tool, put into unresolved issues what went wrong.
        {"- If your model can be accelerated by GPU, implement the code to use GPU." if check_gpu_availability() else ""}
        {reporting_requirement}
        - Save the training script directly as train.py in the current step directory, not inside a nested folder.
        - Do not read supplementary/ directly from train.py. If you need files from there, copy them into your current step directory.
        The train script should take the following parameters
        --train-data (a path to the training split folder. This folder contains input/ with the data files and labels.csv with labels keyed by id.)
        --validation-data (a path to the validation split folder. This folder contains input/ with the data files and labels.csv with labels keyed by id. For example for the purposes of early-stopping. If the training script doesn't need validation data, still include the argument for compatibility and don't use it.)
        --artifacts-dir (path to a directory that will be populated by the training script with artifacts needed to use the trained model for predictions (e.g. produced model weights, produced tokenizers, ...). This directory should contain only final inference artifacts and must not contain training caches, full train/validation tensors, downloaded package caches, or other regenerable intermediate files. This directory should not contain any other external sources like imported scripts, conda packages, foundation models, etc..)
        The script must not accept any other parameters.

        Data paths:
        - Training split: {data_split.train_path}
        - Validation split: {data_split.val_path}
        - Mini train split (for quick debugging/test runs): {data_split.mini_train_path}
        Use the mini train split to quickly test your script while developing. The final submitted model must be an output of the training script when the --train-data uses the full training split.
        """

    def build_deps(self) -> dict[str, object]:
        data_split = require_step_output(self.config, DataSplitStep.step_id, self.config.current_iteration_dir)
        return {**super().build_deps(), "mini_train_path": data_split.mini_train_path}

    def _validate_training_run(
        self,
        train_data_path: str,
        valid_data_path: str,
        train_script_path: str,
        model_relative_path: Path,
    ) -> list[str]:
        run_dir = self.config.current_iteration_dir
        conda_path = self.config.shared_environment_path
        temp_artifacts_dir = run_dir / "temp_retrain_artifacts"

        try:
            temp_artifacts_dir.mkdir(parents=True, exist_ok=True)
            training_out = run_python_in_environment(
                conda_path,
                Path(train_script_path),
                [
                    "--train-data", str(train_data_path),
                    "--validation-data", str(valid_data_path),
                    "--artifacts-dir", str(temp_artifacts_dir),
                ],
                capture_output=True,
                check=False,
            )
            if training_out.returncode != 0:
                raise ModelRetry(
                    self._build_training_retry_message(
                        "Training script validation failed",
                        returncode=training_out.returncode,
                        stdout=training_out.stdout,
                        stderr=training_out.stderr,
                    )
                )

            expected_model_path = temp_artifacts_dir / model_relative_path
            if not expected_model_path.exists():
                raise ModelRetry(
                    self._build_training_retry_message(
                        f"Training script validation failed: model file '{model_relative_path}' was not created in the specified artifacts folder.",
                        returncode=training_out.returncode,
                        stdout=training_out.stdout,
                        stderr=training_out.stderr,
                    )
                )
            training_outputs = (
                training_out.stdout.decode("utf-8", errors="replace"),
                training_out.stderr.decode("utf-8", errors="replace"),
            )
            emitted_training_report = any(
                line.startswith("TRAINING_REPORT")
                for output in training_outputs
                for line in output.splitlines()
            )
            if not self.config.disable_training_reporting and not emitted_training_report:
                raise ModelRetry(
                    self._build_training_retry_message(
                        "Training script validation failed: training script did not emit any TRAINING_REPORT lines during validation. "
                        "Use TrainingReporter to emit at least one report event, or call reporter.report_unavailable(...) when no intermediate progress is available.",
                        returncode=training_out.returncode,
                        stdout=training_out.stdout,
                        stderr=training_out.stderr,
                    )
                )
            return [path.name for path in temp_artifacts_dir.iterdir()]
        except Exception as error:
            if isinstance(error, ModelRetry):
                raise
            traceback_msg = concise_output(collapse_repeated_lines(traceback.format_exc()))
            raise ModelRetry(f"Training script validation failed: {traceback_msg}") from error
        finally:
            if temp_artifacts_dir.exists():
                shutil.rmtree(temp_artifacts_dir)

    def _build_training_retry_message(self, prefix: str, returncode: int, stdout: bytes | str, stderr: bytes | str) -> str:
        message = f"{prefix}: Return code: {returncode}\nStderr: {stderr}, Stdout: {stdout}"
        return concise_output(collapse_repeated_lines(message))
