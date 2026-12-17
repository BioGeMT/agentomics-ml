from __future__ import annotations

from collections.abc import Callable
import shutil
import time
from pathlib import Path
from typing import cast

from pydantic import Field
from pydantic.json_schema import SkipJsonSchema
from pydantic_ai import ModelRetry, RunContext

from agentomics.agents.steps.base import AgentomicsAgenticStep, AgenticStepOutput
from agentomics.runtime.filesystem import (
    chown_tree_to_root,
    create_absolute_symlink,
    rewrite_symlinks_to_absolute,
)
from agentomics.utils.ml_tasks import get_task
from agentomics.runtime.read_write_utils import (
    get_archived_iterations,
    load_current_iteration_index,
    load_iteration_state,
    update_current_iteration_state,
)
from agentomics.runtime.step_outputs import load_step_output
from agentomics.run_logging.logging_helpers import log_split_is_allowed
from agentomics.datasets.data_contract import (
    MINI_TRAIN_SPLIT,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
)

class DataSplitOutput(AgenticStepOutput):
    train_path: str = Field(description="Path to generated train split folder")
    val_path: str = Field(description="Path to generated validation split folder")
    mini_train_path: str = Field(description="Path to generated mini_train split folder")
    splitting_strategy: str = Field(description="Detailed description of the splitting strategy used")
    split_changed: SkipJsonSchema[bool] = Field(
        default=False,
        description="Whether the train/validation split changed during this step. Populated programmatically.",
    )
    split_version: SkipJsonSchema[int] = Field(
        default=0,
        description="Version number of the split used in this step. Populated programmatically.",
    )

class DataSplitStep(AgentomicsAgenticStep):
    step_id = "data_split"
    display_name = "SPLITTING"
    output_type = DataSplitOutput

    def _get_split_strategy(self, split_version: int) -> str:
        for iteration in reversed(get_archived_iterations(self.config)):
            iteration_dir = self.config.iteration_dir(iteration)
            output = load_step_output(self.config, self.step_id, iteration_dir)
            if output is None or output.split_version != split_version:
                continue
            # Failed iterations delete changed splits, and their version numbers can be reused.
            if output.split_changed and load_iteration_state(iteration_dir).get("status") == "failed":
                continue
            return output.splitting_strategy

        raise RuntimeError(f"No recorded splitting strategy for split_{split_version}")

    def _get_latest_split_dir(self) -> Path | None:
        dirs = [d for d in self.config.splits_dir.iterdir() if d.is_dir()]
        return max(dirs, key=lambda d: int(d.name.split("_")[1])) if dirs else None

    def _get_next_split_dir(self) -> Path:
        latest = self._get_latest_split_dir()
        if latest is None:
            return self.config.splits_dir / "split_0"
        n = int(latest.name.split("_")[1])
        return self.config.splits_dir / f"split_{n + 1}"

    def _move_split_to_versioned_dir(self, result: DataSplitOutput, flag_as_changed: bool) -> DataSplitOutput:
        train_path = Path(result.train_path)
        val_path = Path(result.val_path)
        mini_train_path = Path(result.mini_train_path)
        next_split_dir = self._get_next_split_dir()
        next_split_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(train_path), next_split_dir / TRAIN_SPLIT)
        shutil.move(str(val_path), next_split_dir / VALIDATION_SPLIT)
        shutil.move(str(mini_train_path), next_split_dir / MINI_TRAIN_SPLIT)
        result.train_path = str(next_split_dir / TRAIN_SPLIT)
        result.val_path = str(next_split_dir / VALIDATION_SPLIT)
        result.mini_train_path = str(next_split_dir / MINI_TRAIN_SPLIT)
        result.split_changed = flag_as_changed
        result.split_version = int(next_split_dir.name.removeprefix("split_"))
        return result

    def _is_mini_train_only(self) -> bool:
        return load_iteration_state(self.config.current_iteration_dir)["only_mini_split_allowed_at_start"]

    def _get_generated_split_paths(self, result: DataSplitOutput) -> list[Path]:
        """Split folders the agent created in this step. Empty when the agent reused an existing split."""
        split_paths = [Path(result.train_path), Path(result.val_path), Path(result.mini_train_path)]
        if all(split_path.is_relative_to(self.config.splits_dir) for split_path in split_paths):
            return []
        if self._is_mini_train_only():
            return [Path(result.mini_train_path)]
        return split_paths

    def step_validators(self) -> list[Callable]:
        async def validate_split_dataset(ctx: RunContext[dict], result: AgenticStepOutput) -> AgenticStepOutput:
            result = cast(DataSplitOutput, result)
            train_path = Path(result.train_path)
            val_path = Path(result.val_path)
            mini_train_path = Path(result.mini_train_path)
            if train_path.name != TRAIN_SPLIT or val_path.name != VALIDATION_SPLIT or mini_train_path.name != MINI_TRAIN_SPLIT:
                raise ModelRetry(
                    f"Split folders must be named exactly: "
                    f"train_path='{TRAIN_SPLIT}', val_path='{VALIDATION_SPLIT}', mini_train_path='{MINI_TRAIN_SPLIT}'. "
                    f"Received: train_path='{train_path.name}', val_path='{val_path.name}', mini_train_path='{mini_train_path.name}'."
                )
            split_dirs = {TRAIN_SPLIT: train_path, VALIDATION_SPLIT: val_path, MINI_TRAIN_SPLIT: mini_train_path}
            agent_written = set(self._get_generated_split_paths(result))
            if agent_written and self._is_mini_train_only():
                for split_name in (TRAIN_SPLIT, VALIDATION_SPLIT):
                    provided_split = self.config.dataset_dir / split_name
                    if split_dirs[split_name].resolve() != provided_split.resolve():
                        raise ModelRetry(f"Use the provided split {provided_split}")
            try:
                split_ids = get_task(self.config.task_type).validate_and_read_split_ids(
                    split_dirs, agent_written,
                    dataset_dir=self.config.dataset_dir,
                    step_dir=self.config.current_step_dir,
                    task_metadata=self.config.task_metadata,
                )
            except (OSError, ValueError) as exc:
                raise ModelRetry(str(exc)) from exc
            train_ids, val_ids, mini_train_ids = (
                split_ids[split_name] for split_name in (TRAIN_SPLIT, VALIDATION_SPLIT, MINI_TRAIN_SPLIT)
            )

            overlapping_ids = train_ids & val_ids
            if overlapping_ids:
                raise ModelRetry(
                    "Train and validation splits have overlapping IDs. "
                    f"First overlaps: {list(overlapping_ids)[:20]}"
                )

            if not mini_train_ids.issubset(train_ids):
                extra_ids = mini_train_ids - train_ids
                raise ModelRetry(
                    f"mini_train IDs must be a subset of training IDs. "
                    f"Found {len(extra_ids)} IDs not in train: {list(extra_ids)[:10]}"
                )

            if self._is_mini_train_only():
                # finalize_output() creates these two as symlinks to the provided dataset splits.
                train_path = self.config.current_step_dir / TRAIN_SPLIT
                val_path = self.config.current_step_dir / VALIDATION_SPLIT
                result.train_path = str(train_path)
                result.val_path = str(val_path)

            if train_path.parent != val_path.parent or train_path.parent != mini_train_path.parent:
                raise ModelRetry("Train, validation, and mini_train split folders must be in the same directory.")
            if not self._get_generated_split_paths(result):
                result.split_changed = False
                result.split_version = int(train_path.parent.name.removeprefix("split_"))
                result.splitting_strategy = self._get_split_strategy(result.split_version)
            return result
        return [validate_split_dataset]

    def symlink_allowed_dirs(self, output: AgenticStepOutput) -> list[Path]:
        # Generated split folders link to dataset files. validate_split_dataset checks those symlinks.
        return self._get_generated_split_paths(cast(DataSplitOutput, output))

    def finalize_output(self, output: AgenticStepOutput) -> AgenticStepOutput:
        output = cast(DataSplitOutput, output)
        generated_split_paths = self._get_generated_split_paths(output)
        if not generated_split_paths:
            return output
        get_task(self.config.task_type).write_agent_splits(
            set(generated_split_paths),
            dataset_dir=self.config.dataset_dir,
            step_dir=self.config.current_step_dir,
            task_metadata=self.config.task_metadata,
        )
        is_mini_train_only = self._is_mini_train_only()
        if is_mini_train_only:
            for split_name in [TRAIN_SPLIT, VALIDATION_SPLIT]:
                create_absolute_symlink(self.config.dataset_dir / split_name, self.config.current_step_dir / split_name)
        for split_path in generated_split_paths:
            rewrite_symlinks_to_absolute(split_path)
        return self._move_split_to_versioned_dir(output, flag_as_changed=not is_mini_train_only)

    def step_prompt(self) -> str:
        iteration = load_current_iteration_index(self.config)
        latest_split_dir = self._get_latest_split_dir()
        train_split_path = self.config.dataset_dir / TRAIN_SPLIT
        current_step_dir = self.config.current_step_dir
        task = get_task(self.config.task_type)
        mini_train_only = self._is_mini_train_only()
        validation_instructions, mini_train_size_instructions = task.split_instructions()
        mini_train_instructions = (
            f"Additional mini-train instructions: {mini_train_size_instructions}"
            if mini_train_size_instructions else ""
        )
        artifact_instructions = task.split_artifact_instructions(
            train_split_path, mini_train_only=mini_train_only, task_metadata=self.config.task_metadata,
        )
        artifact_instructions = "\n            ".join(artifact_instructions.splitlines())

        if mini_train_only:
            validation_split_path = self.config.dataset_dir / VALIDATION_SPLIT
            return f"""
            Your next task: Create a '{MINI_TRAIN_SPLIT}' folder as a subset of the training data.

            The '{TRAIN_SPLIT}' and '{VALIDATION_SPLIT}' splits are already provided:
            - {TRAIN_SPLIT}: {train_split_path}
            - {VALIDATION_SPLIT}: {validation_split_path}
            Do NOT modify or recreate them. Only create the '{MINI_TRAIN_SPLIT}' folder in {current_step_dir}.

            '{MINI_TRAIN_SPLIT}': a subset of the training split ({train_split_path}) used solely for automatic system validation.
            {mini_train_instructions}
            {artifact_instructions}

            Return the absolute paths to all three split folders ('{TRAIN_SPLIT}', '{VALIDATION_SPLIT}', and '{MINI_TRAIN_SPLIT}').
            """

        if iteration != 0 and latest_split_dir is not None:
            extra_info = f"""
            Note: An existing split is already available at {latest_split_dir} ({TRAIN_SPLIT}/, {VALIDATION_SPLIT}/, and {MINI_TRAIN_SPLIT}/ folders).
            If you don't have a reason to change the splitting strategy, return those existing paths immediately and return an empty string for the splitting strategy.
            If you do create a new split, save '{TRAIN_SPLIT}', '{VALIDATION_SPLIT}', and '{MINI_TRAIN_SPLIT}' folders in {current_step_dir}.
            """
        else:
            extra_info = f"Save '{TRAIN_SPLIT}', '{VALIDATION_SPLIT}', and '{MINI_TRAIN_SPLIT}' folders in {current_step_dir}."

        return f"""
            Your next task: Split the training dataset ({train_split_path}) into '{TRAIN_SPLIT}', '{VALIDATION_SPLIT}', and '{MINI_TRAIN_SPLIT}' folders.
            {artifact_instructions}

            '{VALIDATION_SPLIT}': representative of new unseen data, used for optimizing architecture, hyperparameters, and training strategies.
            {validation_instructions}

            '{MINI_TRAIN_SPLIT}': a subset of the training split used solely for automatic system validation.
            {mini_train_instructions}

            Return the absolute paths to all three split folders.

            {extra_info}
            """

    def on_iteration_start(self, iteration: int) -> None:
        has_reusable = self._get_latest_split_dir() is not None
        if (self.config.dataset_dir / VALIDATION_SPLIT).exists():
            update_current_iteration_state(
                self.config,
                full_split_allowed_at_start=False,
                only_mini_split_allowed_at_start=not has_reusable,
            )
        else:
            if not has_reusable:
                full_split_allowed = True
            elif self.config.split_time_deadline is None:
                full_split_allowed = iteration < self.config.split_allowed_iterations
            else:
                full_split_allowed = time.time() < self.config.split_time_deadline
            update_current_iteration_state(
                self.config,
                full_split_allowed_at_start=full_split_allowed,
                only_mini_split_allowed_at_start=False,
            )

    def should_be_simulated(self) -> bool:
        state = load_iteration_state(self.config.current_iteration_dir)
        return not state["full_split_allowed_at_start"] and not state["only_mini_split_allowed_at_start"]

    def build_simulated_output(self) -> DataSplitOutput:
        latest_split_dir = self._get_latest_split_dir()
        reuse_existing_split = latest_split_dir is not None
        if latest_split_dir is None:
            validation_split = self.config.dataset_dir / VALIDATION_SPLIT
            mini_train_split = self.config.dataset_dir / MINI_TRAIN_SPLIT
            if not validation_split.exists() or not mini_train_split.exists():
                raise AssertionError(
                    "Agent did not have a chance to split data. "
                    "Provide a non-zero split budget or ensure split folders are available on disk."
                )
            latest_split_dir = self._get_next_split_dir()
            latest_split_dir.mkdir(parents=True, exist_ok=True)
            for split_name in [TRAIN_SPLIT, VALIDATION_SPLIT, MINI_TRAIN_SPLIT]:
                create_absolute_symlink(self.config.dataset_dir / split_name, latest_split_dir / split_name)
        split_version = int(latest_split_dir.name.removeprefix("split_"))
        return DataSplitOutput(
            train_path=str(latest_split_dir / TRAIN_SPLIT),
            val_path=str(latest_split_dir / VALIDATION_SPLIT),
            mini_train_path=str(latest_split_dir / MINI_TRAIN_SPLIT),
            splitting_strategy=self._get_split_strategy(split_version) if reuse_existing_split else "",
            split_changed=False,
            split_version=split_version,
        )

    def on_step_success(self, output: DataSplitOutput) -> None:
        chown_tree_to_root(Path(output.train_path).parent)
        super().on_step_success(output)

    def on_iteration_fail(self, iteration: int) -> None:
        output = load_step_output(self.config, self.step_id, self.config.current_iteration_dir)
        if output is not None and output.split_changed:
            split_dir = Path(output.train_path).parent
            if split_dir.exists():
                shutil.rmtree(split_dir)

    def on_iteration_end(self, iteration: int) -> None:
        iteration_state = load_iteration_state(self.config.current_iteration_dir)
        log_split_is_allowed(
            iteration=iteration,
            is_allowed=bool(iteration_state["full_split_allowed_at_start"]),
        )
        #TODO log if split has changed?
