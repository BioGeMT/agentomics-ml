from __future__ import annotations

from collections.abc import Callable
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import cast

import pandas as pd
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema
from pydantic_ai import ModelRetry, RunContext

from agentomics.agents.steps.base import AgentomicsAgenticStep, AgenticStepOutput
from agentomics.runtime.filesystem import (
    chown_tree_to_root,
    create_absolute_symlink,
    remove_path,
    rewrite_symlinks_to_absolute,
    validate_symlinks_targets_in,
)
from agentomics.datasets.generation_split import write_generation_split

_REQUEST_SELECTION = "request_ids.json"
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
    ID_COLUMN_NAME,
    INPUT_DIR_NAME,
    LABELS_FILE_NAME,
    METADATA_FILE_NAME,
    MINI_TRAIN_SPLIT,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    validate_splits,
)

class DataSplitOutput(AgenticStepOutput):
    train_path: str = Field(description="Path to generated train split folder")
    val_path: str = Field(description="Path to generated validation split folder")
    mini_train_path: str = Field(description="Path to generated mini_train split folder")
    splitting_strategy: str = Field(description="Detailed description of the splitting strategy used")
    split_changed: bool = Field(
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

    @staticmethod
    def validate_generated_split(split_path: Path, dataset_dir: Path) -> None:
        try:
            validate_symlinks_targets_in(split_path, dataset_dir)
        except ValueError as e:
            raise ModelRetry(str(e))

        dataset_train_input = dataset_dir / TRAIN_SPLIT / INPUT_DIR_NAME
        split_input = split_path / INPUT_DIR_NAME
        copied_files = []
        for path in split_input.rglob("*"):
            if path.is_symlink() or path.is_dir():
                continue
            # Assumes split mirrors the original structure.
            # If the agent reorganized files, original.is_file() is False and we skip — no false positives but could have some false negatives.
            original = dataset_train_input / path.relative_to(split_input)
            if original.is_file() and path.stat().st_size == original.stat().st_size:
                copied_files.append(path)
        if copied_files:
            names = [str(c.relative_to(split_path)) for c in copied_files[:10]]
            raise ModelRetry(
                f"Files in {split_path.name}/input/ that exist unchanged in the source dataset "
                f"must be symbolic links, not copies. Up to first 10: {names}"
            )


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

    def _load_expected_input_structure(self) -> list[str]:
        metadata_path = self.config.dataset_dir / METADATA_FILE_NAME
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if "input_structure" not in metadata:
            raise ValueError(f"{metadata_path} is missing input_structure")
        return metadata["input_structure"]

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

    def _generation_split_ids(self, task, result: DataSplitOutput) -> tuple[set[str], set[str], set[str]]:
        paths = (Path(result.train_path), Path(result.val_path), Path(result.mini_train_path))
        generated = set(self._get_generated_split_paths(result))
        if not generated:
            train, val, mini = (set(task.validate_split(path, self.config.task_metadata).requests) for path in paths)
            return train, val, mini

        step_dir = self.config.current_step_dir.resolve()
        source_train = self.config.dataset_dir / TRAIN_SPLIT
        source_val = self.config.dataset_dir / VALIDATION_SPLIT
        split_ids = []
        for index, path in enumerate(paths):
            if path not in generated:
                source_path = source_train if index == 0 else source_val
                if path.resolve() != source_path.resolve():
                    raise ValueError(f"Use the provided split {source_path}")
                split_ids.append(set(task.validate_split(path, self.config.task_metadata).requests))
                continue
            selection = path / _REQUEST_SELECTION
            if path.is_symlink() or path.parent.resolve() != step_dir or selection.is_symlink():
                raise ValueError(f"Write {selection.name} directly in {step_dir}/{path.name}/")
            ids = json.loads(selection.read_text(encoding="utf-8"))
            if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids):
                raise ValueError(f"{selection}: expected a nonempty JSON array of request IDs")
            if len(ids) != len(set(ids)):
                raise ValueError(f"{selection}: request IDs must be unique")
            split_ids.append(set(ids))
        train_ids, val_ids, mini_ids = split_ids
        if not self._is_mini_train_only():
            all_ids = set(task.validate_split(source_train, self.config.task_metadata).requests)
            if train_ids | val_ids != all_ids:
                raise ValueError("Train and validation selections must partition the original requests")
        return train_ids, val_ids, mini_ids

    def _materialize_generation_splits(self, task, selections: dict[Path, set[str]]) -> None:
        if not selections:
            return
        source = task.validate_split(self.config.dataset_dir / TRAIN_SPLIT, self.config.task_metadata)
        with tempfile.TemporaryDirectory(dir=self.config.current_step_dir) as temporary_dir:
            staging = Path(temporary_dir)
            for path, ids in selections.items():
                write_generation_split(source, ids, staging / path.name)
            for path in selections:
                remove_path(path)
                (staging / path.name).rename(path)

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
            task = get_task(self.config.task_type)
            try:
                if task.uses_request_manifests:
                    train_ids, val_ids, mini_train_ids = self._generation_split_ids(task, result)
                else:
                    validate_splits(
                        {TRAIN_SPLIT: train_path, VALIDATION_SPLIT: val_path, MINI_TRAIN_SPLIT: mini_train_path},
                        self._load_expected_input_structure(),
                    )
                    train_df, val_df, mini_train_df = (
                        pd.read_csv(path / LABELS_FILE_NAME, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)
                        for path in (train_path, val_path, mini_train_path)
                    )
                    train_ids, val_ids, mini_train_ids = (
                        set(frame[ID_COLUMN_NAME]) for frame in (train_df, val_df, mini_train_df)
                    )
                    task.validate_mini_train(train_df, mini_train_df)
            except (OSError, ValueError) as exc:
                raise ModelRetry(str(exc)) from exc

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
            generated_split_paths = self._get_generated_split_paths(result)
            if task.uses_request_manifests:
                ids_by_name = {TRAIN_SPLIT: train_ids, VALIDATION_SPLIT: val_ids, MINI_TRAIN_SPLIT: mini_train_ids}
                try:
                    self._materialize_generation_splits(task, {path: ids_by_name[path.name] for path in generated_split_paths})
                except (ValueError, OSError) as exc:
                    raise ModelRetry(str(exc)) from exc
            else:
                for split_path in generated_split_paths:
                    self.validate_generated_split(split_path, self.config.dataset_dir)
            if not generated_split_paths:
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
        current_step_dir = self.config.current_step_dir

        task = get_task(self.config.task_type)
        if task.uses_request_manifests:
            return self._generation_split_prompt(latest_split_dir, current_step_dir)

        validation_instructions, mini_train_size_instructions = task.split_instructions()
        mini_train_instructions = (
            f"Additional mini-train instructions: {mini_train_size_instructions}"
            if mini_train_size_instructions else ""
        )

        if self._is_mini_train_only():
            train_split_path = self.config.dataset_dir / TRAIN_SPLIT
            validation_split_path = self.config.dataset_dir / VALIDATION_SPLIT
            return f"""
            Your next task: Create a '{MINI_TRAIN_SPLIT}' folder as a subset of the training data.

            The '{TRAIN_SPLIT}' and '{VALIDATION_SPLIT}' splits are already provided:
            - {TRAIN_SPLIT}: {train_split_path}
            - {VALIDATION_SPLIT}: {validation_split_path}
            Do NOT modify or recreate them. Only create the '{MINI_TRAIN_SPLIT}' folder in {current_step_dir}.

            '{MINI_TRAIN_SPLIT}': a subset of the training split ({train_split_path}) used solely for automatic system validation.
            {mini_train_instructions}
            The '{MINI_TRAIN_SPLIT}' folder must contain an input/ folder with the data files and a labels.csv file. The input/ must contain only the data that corresponds to the ids in the newly created labels.csv file.
            When populating input/, use symbolic links to the original files in {train_split_path}/input/ instead of copying them. Only create new files when the data must be modified (e.g. splitting a single file that contains multiple samples into per-split subsets). Always create labels.csv as a new file.
            Preserve the original ID scheme: each id in labels.csv must refer to the same data in input/ as it did in the original data.
            The input/ interface must match the original train/input/ interface.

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

        train_split_path = self.config.dataset_dir / TRAIN_SPLIT
        return f"""
            Your next task: Split the training dataset ({train_split_path}) into '{TRAIN_SPLIT}', '{VALIDATION_SPLIT}', and '{MINI_TRAIN_SPLIT}' folders.
            Each split folder must contain an {INPUT_DIR_NAME}/ folder with the data files and a {LABELS_FILE_NAME} file.
            Each split's {INPUT_DIR_NAME}/ must contain only data for ids in that split's {LABELS_FILE_NAME}.
            When populating {INPUT_DIR_NAME}/, use symbolic links to the original files in {train_split_path}/{INPUT_DIR_NAME}/ instead of copying them. Only create new files when the data must be modified (e.g. splitting a single file that contains multiple samples into per-split subsets); do not reuse an unfiltered shared file across splits. Always create {LABELS_FILE_NAME} as a new file.
            Train and validation {LABELS_FILE_NAME} files must contain disjoint ids. mini_train {LABELS_FILE_NAME} must contain only ids that are present in train {LABELS_FILE_NAME}.
            Preserve the original ID scheme: each id in labels.csv must refer to the same data in input/ as it did in the original data.
            The input/ interface must match the original train/input/ interface.

            '{VALIDATION_SPLIT}': representative of new unseen data, used for optimizing architecture, hyperparameters, and training strategies.
            {validation_instructions}

            '{MINI_TRAIN_SPLIT}': a subset of the training split used solely for automatic system validation.
            {mini_train_instructions}

            Return the absolute paths to all three split folders.

            {extra_info}
            """

    def _generation_split_prompt(self, latest_split_dir: Path | None, current_step_dir: Path) -> str:
        source = self.config.dataset_dir
        if self._is_mini_train_only():
            selection = (
                f"Use the provided train and validation splits in {source}. "
                "Create only mini_train as a subset of train, and return paths for all three splits."
            )
        else:
            selection = (
                f"Split {source / TRAIN_SPLIT} into disjoint train and validation sets, "
                "and create mini_train as a subset of train. Return paths for all three splits."
            )
            if latest_split_dir is not None:
                selection += f" You may instead return the existing splits in {latest_split_dir}."
        return f"""
        {selection}
        Write newly generated split folders in {current_step_dir}.
        For each new split, write {_REQUEST_SELECTION} in its folder as a JSON array of existing request IDs.
        Read request IDs from input/requests.jsonl. Agentomics writes the final manifests and payload files.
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
