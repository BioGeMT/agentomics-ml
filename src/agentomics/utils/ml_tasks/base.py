from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
import json
import shutil
from pathlib import Path

import pandas as pd

from agentomics.datasets.data_contract import (
    ID_COLUMN_NAME,
    INPUT_DIR_NAME,
    LABEL_COLUMN_NAME,
    LABELS_FILE_NAME,
    METADATA_FILE_NAME,
    MINI_TRAIN_SPLIT,
    NUMERIC_LABEL_COLUMN_NAME,
    PREDICTION_COLUMN_NAME,
    TRAIN_SPLIT,
    validate_and_read_labels,
    validate_generated_split,
    validate_input_structure,
    validate_split_entries,
)
from agentomics.datasets.csv_converter import convert_inference_csv
from agentomics.datasets.label_processing import load_split_label_dfs
from agentomics.runtime.filesystem import create_absolute_symlink, remove_path
from agentomics.utils.metrics import Metric


class MLTask(ABC):
    """Define the files, metrics and workflow hooks of an ML task.

    A task describes how a dataset split holds its samples and references, how
    the inference script writes its predictions, and how predictions are scored.
    Every split folder contains `input/`, which the inference script reads, and
    the task's reference file next to it, which the model never reads. Generic
    code reads and writes these files only through the methods below. Methods
    without `@abstractmethod` are optional and have a default.

    Class attributes:
    - `name`: the task type that datasets name in `metadata.json`, unique in the registry.
    - `reference_filename`: the file at the top of a split folder that holds the
      references (labels) of its samples. Generic code uses it to tell whether a
      split can be scored and to keep it out of the model's reach.
    - `prediction_filename`: the default name of the file the inference script
      writes; its suffix also names the evaluation outputs (`evaluation_filename`).
    """

    name: str
    reference_filename: str
    prediction_filename: str

    def evaluation_filename(self, split: str) -> str:
        return f"eval_predictions_{split}{Path(self.prediction_filename).suffix}"

    @abstractmethod
    def prepare_splits(
        self, source_splits: dict[str, Path], destination_dir: Path, task_metadata: dict,
        *, input_structure: list[str], fit: bool, options: dict, copy_input: bool = False,
    ) -> tuple[dict[str, int], dict]:
        """Validate the source splits of a dataset and write the prepared splits.

        `source_splits` maps split names (`train`, `validation` or a test split)
        to folders in the user's dataset, which must not be modified. Write each
        prepared split to `destination_dir / <split name>`.

        `task_metadata` is the dataset's `task_metadata` from its metadata.json.
        `input_structure` lists the top-level entries of `train/input/`, which
        every prepared split's `input/` must match. With `fit=True` (train and
        validation splits), the task may derive `task_metadata` values from the
        splits; with `fit=False` (a test split), it reuses `task_metadata`.
        `options` holds the user's other choices, from metadata.json and the
        command line, keyed by name; a task reads the keys it knows and ignores
        the rest. With `copy_input=True`, the prepared split must hold a copy of
        `input/`, not a link, because the source is a temporary folder.

        Return the sample count of each split keyed `<split name>_rows`, and the
        prepared `task_metadata` that is saved in the prepared metadata.json and
        passed to every other method of the task. Raise `ValueError` if a split
        does not follow the task's layout.
        """
        raise NotImplementedError

    @abstractmethod
    def count_split_samples(self, split_dir: Path) -> int | None:
        """Return the number of samples in a split folder of a dataset, prepared or not.

        Return `None` when the folder does not contain the file that lists the samples.
        """
        raise NotImplementedError

    def summarize_references(self, split_dir: Path) -> str:
        """Optional: describe the split's references for a user who picks the task type."""
        return ""

    @abstractmethod
    def metrics(self) -> dict[str, Metric]:
        """Return supported metrics, including their optimization directions."""
        raise NotImplementedError

    @abstractmethod
    def validation_metrics(self, task_metadata: dict) -> tuple[str, dict[str, Metric]]:
        """Return the default validation metric and the metrics a run on this dataset may select.

        The validation metric selects the best iteration. `task_metadata` is the
        prepared dataset's `task_metadata`, so the choice can depend on the dataset.
        """
        raise NotImplementedError

    @abstractmethod
    def inference_output_description(self, metadata: dict) -> str:
        """Describe the task's prediction format for the inference agent."""
        raise NotImplementedError

    def validate_collection_classes(self, classes: list[str] | None) -> None:
        """Apply optional class-list rules for data collection.

        Raise `ValueError` if the supplied classes violate the task's rules.
        """

    def get_task_knowledge(self, metadata: dict) -> str:
        """Optional task-specific context appended to the dataset description."""
        return ""

    @abstractmethod
    def split_layout_description(self) -> str:
        """Describe the files and layout expected in a dataset split."""
        raise NotImplementedError

    @abstractmethod
    def split_artifact_instructions(
        self, train_split_path: Path, *, mini_train_only: bool, task_metadata: dict,
    ) -> str:
        """Describe what the split agent must write for each new split."""
        raise NotImplementedError

    @abstractmethod
    def validate_and_read_split_ids(
        self, split_dirs: dict[str, Path], agent_written: set[Path],
        *, dataset_dir: Path, step_dir: Path, task_metadata: dict,
    ) -> dict[str, set[str]]:
        """Check the split folders returned by the split agent and return the sample IDs of each.

        `split_dirs` maps `train`, `validation` and `mini_train` to folders.
        `agent_written` holds those the agent wrote in `step_dir` during this step;
        the others are the dataset's own splits in `dataset_dir` or an earlier
        accepted split. Check what `split_artifact_instructions` asks for and the
        task's rules between splits, such as `mini_train` rules. Return the IDs
        keyed like `split_dirs`; the caller checks overlaps and subsets. Raise
        `ValueError` with a message for the split agent.
        """
        raise NotImplementedError

    def write_agent_splits(
        self, agent_written: set[Path], *, dataset_dir: Path, step_dir: Path, task_metadata: dict,
    ) -> None:
        """Optional: write the final contents of the split folders the agent wrote.

        Called once the splits are accepted. Override it when the agent writes
        a description of a split instead of the split itself.
        """

    def split_instructions(self) -> tuple[str, str]:
        """Optional task-specific instructions for the split agent.
        Returns a tuple of (validation instructions, mini-train instructions).
        """
        return "", ""

    @abstractmethod
    def score_predictions(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> dict[str, float]:
        """Score the predictions of the inference script on one split.

        `split_dir` contains `input/` and the task's `reference_filename`.
        `predictions_path` is the file the inference script wrote for `input/`.
        `task_metadata` is the prepared dataset's `task_metadata`.
        Return metric values keyed by the names in `metrics()`, plus any
        task-defined diagnostic metrics.
        Raise `ValueError` if the predictions do not match the task's format.
        """
        raise NotImplementedError

    def prepare_inference_split(
        self, input_path: Path, staging_dir: Path, task_metadata: dict, *, label_column: str | None,
    ) -> Path:
        """Return the split folder to run inference on, for the input path a user gave.

        The default accepts a folder that contains `input/` and, optionally, the
        task's `reference_filename`. A task that accepts other inputs, such as a
        CSV file, converts them into a split in the empty `staging_dir`;
        `label_column` names the column that holds the references in such a file,
        and tasks that take no such file ignore it. Raise `ValueError` for an
        input the task cannot use, before the model runs.
        """
        if not (input_path / INPUT_DIR_NAME).is_dir():
            raise ValueError(f"Expected a folder that contains {INPUT_DIR_NAME}/: {input_path}")
        return input_path

    @abstractmethod
    def validate_predictions(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> None:
        """Check that the inference script's output for `split_dir / "input"` has the task's format.

        `predictions_path` exists. When the split contains `reference_filename`, also
        check that the predictions cover every sample in it. Raise `ValueError` with a
        message that tells the author of the inference script what to fix.
        """
        raise NotImplementedError

    @contextmanager
    def stage_prediction_output(self, output_path: Path) -> Iterator[Path]:
        """Yield the script's output path and publish any artifacts on successful exit."""
        yield output_path

    def prediction_artifacts_path(self, predictions_path: Path) -> Path | None:
        """Return the directory of sidecar payload files owned by `predictions_path`, or `None`."""
        return None

    def cleanup_prediction_output(self, output_path: Path) -> None:
        """Remove a previous prediction output and any verified task-owned sidecar artifacts."""
        if output_path.is_symlink():
            raise ValueError(f"Prediction output path must not be a symlink: {output_path}")
        if output_path.is_dir():
            raise IsADirectoryError(output_path)
        remove_path(output_path)

    def private_reference_paths(self, references_path: Path) -> tuple[Path, ...]:
        """Return the files that must be kept outside inference mounts."""
        return (references_path,)

    def save_references(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> None:
        """Optional: save the references that the final report plots for a test split.

        The final report reads only the run folder, so it plots a test split from
        the copy saved at `saved_reference_path(predictions_path)`. A task that
        overrides this method also overrides `saved_reference_path`.
        """

    def saved_reference_path(self, predictions_path: Path) -> Path | None:
        """Return where `save_references` saves the references, or `None` if it saves none."""
        return None

    def get_plot_data(
        self, reference_path: Path | None, predictions_path: Path, task_metadata: dict,
    ) -> dict[str, tuple[pd.Series, pd.Series]]:
        """Prepare plot data for one split in the final report.

        `reference_path` is the split's `reference_filename`, or for a test split
        the path from `saved_reference_path`; it is `None` or a missing file when
        the split has no references.
        Return a dictionary keyed by registered plot name, such as `roc` or
        `pred_vs_actual`. Each value is a pair of pandas Series containing
        reference labels first and predictions or scores second.

        The final report passes each pair to its plot renderer and includes
        the resulting image. Return an empty dictionary to skip plots for
        this split. Metrics and other report content are still included.
        """
        return {}


class TabularMLTask(MLTask):
    """Prepare and score one label row and one prediction row per sample.

    Label DataFrames contain one row per sample, keyed by `id`. Raw label
    tables use `label`, and prepared label tables use `numeric_label`.
    Prediction tables also use `id`, with prediction columns defined by the task.
    """

    reference_filename = LABELS_FILE_NAME
    prediction_filename = "predictions.csv"
    ID_COLUMN_DESCRIPTION = "the input sample id, preserved exactly as in the input data"

    @abstractmethod
    def default_validation_metric(self) -> str:
        """Task-specific default metric used to select the best model."""
        raise NotImplementedError

    def validation_metrics(self, task_metadata: dict) -> tuple[str, dict[str, Metric]]:
        return self.default_validation_metric(), self.metrics()

    def prepare_splits(
        self, source_splits: dict[str, Path], destination_dir: Path, task_metadata: dict,
        *, input_structure: list[str], fit: bool, options: dict, copy_input: bool = False,
    ) -> tuple[dict[str, int], dict]:
        for split_name, split_path in source_splits.items():
            validate_split_entries(split_path, split_name)
        split_labels = load_split_label_dfs(source_splits)
        numeric_split_labels, label_metadata = self.validate_and_numericalize_labels(
            split_labels, task_metadata, fit=fit, options=options,
        )

        destination_dir.mkdir(parents=True, exist_ok=True)
        destination_splits = {}
        for split_name, source_split in source_splits.items():
            destination_split = destination_dir / split_name
            destination_split.mkdir(exist_ok=True)
            if copy_input:
                shutil.copytree(source_split / INPUT_DIR_NAME, destination_split / INPUT_DIR_NAME)
            else:
                create_absolute_symlink(source_split / INPUT_DIR_NAME, destination_split / INPUT_DIR_NAME)
            numeric_split_labels[split_name].to_csv(destination_split / self.reference_filename, index=False)
            destination_splits[split_name] = destination_split

        self._validate_splits(destination_splits, input_structure)
        return {f"{split_name}_rows": len(labels) for split_name, labels in split_labels.items()}, label_metadata

    def _validate_splits(self, split_paths: dict[str, Path], expected_input_structure: list[str]) -> None:
        for split_name, split_path in split_paths.items():
            self._validate_split_folder(split_path, split_name, expected_input_structure)

    def _validate_split_folder(
        self, split_path: Path, split_name: str, expected_input_structure: list[str],
    ) -> None:
        """Validate the numeric labels and input layout of a prepared tabular split."""
        split_path = Path(split_path)
        if not split_path.is_dir():
            raise ValueError(f"Split folder must exist and be a directory: {split_path}")

        input_path = split_path / INPUT_DIR_NAME
        labels_path = split_path / self.reference_filename
        if not input_path.is_dir() or not labels_path.is_file():
            raise ValueError(
                f"{split_name} split folder must contain input/ and {self.reference_filename}: {split_path}"
            )

        validate_split_entries(split_path, split_name)
        validate_and_read_labels(labels_path, NUMERIC_LABEL_COLUMN_NAME, require_numeric_values=True)
        validate_input_structure(input_path, expected_input_structure)

    def count_split_samples(self, split_dir: Path) -> int | None:
        labels_path = split_dir / self.reference_filename
        return len(pd.read_csv(labels_path)) if labels_path.is_file() else None

    def summarize_references(self, split_dir: Path) -> str:
        labels = validate_and_read_labels(split_dir / self.reference_filename, LABEL_COLUMN_NAME)
        unique_values = labels[LABEL_COLUMN_NAME].unique()
        preview = ", ".join(repr(value) for value in unique_values[:20]) + (", ..." if len(unique_values) > 20 else "")
        return (
            "Label summary\n"
            f"- Column: {LABEL_COLUMN_NAME} ({labels[LABEL_COLUMN_NAME].dtype})\n"
            f"- Rows: {len(labels):,}\n"
            f"- Unique values: {len(unique_values):,}\n"
            f"- Unique labels: {preview}"
        )

    def split_layout_description(self) -> str:
        return (
            f"Each split contains data in input/ and labels keyed by id in {self.reference_filename}. "
            "The input/ interface stays fixed."
        )

    def split_artifact_instructions(
        self, train_split_path: Path, *, mini_train_only: bool, task_metadata: dict,
    ) -> str:
        labels = self.reference_filename
        source_input = train_split_path / "input"
        if mini_train_only:
            return (
                f"The 'mini_train' folder must contain an input/ folder with the data files and a {labels} file. "
                f"The input/ must contain only the data that corresponds to the ids in the newly created {labels} file.\n"
                f"When populating input/, use symbolic links to the original files in {source_input}/ instead of copying them. "
                "Only create new files when the data must be modified (e.g. splitting a single file that contains multiple samples into per-split subsets). "
                f"Always create {labels} as a new file.\n"
                f"Preserve the original ID scheme: each id in {labels} must refer to the same data in input/ as it did in the original data.\n"
                "The input/ interface must match the original train/input/ interface."
            )
        return (
            f"Each split folder must contain an input/ folder with the data files and a {labels} file.\n"
            f"Each split's input/ must contain only data for ids in that split's {labels}.\n"
            f"When populating input/, use symbolic links to the original files in {source_input}/ instead of copying them. "
            "Only create new files when the data must be modified (e.g. splitting a single file that contains multiple samples into per-split subsets); "
            f"do not reuse an unfiltered shared file across splits. Always create {labels} as a new file.\n"
            f"Train and validation {labels} files must contain disjoint ids. mini_train {labels} must contain only ids that are present in train {labels}.\n"
            f"Preserve the original ID scheme: each id in {labels} must refer to the same data in input/ as it did in the original data.\n"
            "The input/ interface must match the original train/input/ interface."
        )

    def score_predictions(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> dict[str, float]:
        labels = self._read_numeric_labels(split_dir / self.reference_filename, task_metadata)
        predictions = pd.read_csv(predictions_path, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)
        # Join row indices so labels and predictions keep their own column names.
        matched = predictions[[ID_COLUMN_NAME]].reset_index(names="prediction_row").merge(
            labels[[ID_COLUMN_NAME]].reset_index(names="label_row"),
            on=ID_COLUMN_NAME,
            how="inner",
        )
        if len(matched) != len(labels):
            print('WARNING: PREDICTIONS LENGTH DOESNT MATCH TEST DATASET')

        labels = labels.iloc[matched["label_row"]].reset_index(drop=True)
        predictions = predictions.iloc[matched["prediction_row"]].reset_index(drop=True)
        return self.score(labels, predictions)

    def prepare_inference_split(
        self, input_path: Path, staging_dir: Path, task_metadata: dict, *, label_column: str | None,
    ) -> Path:
        if input_path.is_dir():
            return super().prepare_inference_split(input_path, staging_dir, task_metadata, label_column=label_column)
        convert_inference_csv(csv_path=input_path, output_split_dir=staging_dir, label_column=label_column)
        return staging_dir

    def validate_predictions(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> None:
        try:
            predictions = pd.read_csv(predictions_path, dtype=str, keep_default_na=False)
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            raise ValueError(f"{predictions_path} is not a valid CSV file: {error}") from error

        missing_columns = {ID_COLUMN_NAME, PREDICTION_COLUMN_NAME} - set(predictions.columns)
        if missing_columns:
            raise ValueError(f"{predictions_path} is missing required columns: {sorted(missing_columns)}")

        ids = predictions[ID_COLUMN_NAME].str.strip()
        if (ids == "").any():
            raise ValueError(f"{predictions_path} has an empty id")

        duplicates = ids[ids.duplicated()].drop_duplicates().head(20).tolist()
        if duplicates:
            raise ValueError(f"{predictions_path} contains duplicate ids. First (up to 20) duplicates: {duplicates}")

        labels_path = split_dir / self.reference_filename
        if labels_path.is_file():
            labeled_ids = pd.read_csv(labels_path, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)[ID_COLUMN_NAME]
            missing = sorted(set(labeled_ids) - set(ids))[:20]
            if missing:
                raise ValueError(
                    "Inference script must produce a prediction for every labeled sample. "
                    f"First (up to 20) label ids missing from predictions: {missing}"
                )

    def save_references(self, split_dir: Path, predictions_path: Path, task_metadata: dict) -> None:
        labels = self._read_numeric_labels(split_dir / self.reference_filename, task_metadata)
        labels.to_csv(self.saved_reference_path(predictions_path), index=False)

    def saved_reference_path(self, predictions_path: Path) -> Path:
        return predictions_path.with_name(f"{predictions_path.stem}.numeric_labels.csv")

    def get_plot_data(
        self, reference_path: Path | None, predictions_path: Path, task_metadata: dict,
    ) -> dict[str, tuple[pd.Series, pd.Series]]:
        if reference_path is None or not reference_path.is_file() or not predictions_path.is_file():
            return {}
        return self.get_plot_series(pd.read_csv(reference_path), pd.read_csv(predictions_path), task_metadata)

    @abstractmethod
    def get_plot_series(
        self, labels: pd.DataFrame, predictions: pd.DataFrame, task_metadata: dict,
    ) -> dict[str, tuple[pd.Series, pd.Series]]:
        """Return the plot data described in `get_plot_data` from prepared labels and predictions."""
        raise NotImplementedError

    def _read_numeric_labels(self, labels_path: Path, task_metadata: dict) -> pd.DataFrame:
        if NUMERIC_LABEL_COLUMN_NAME in pd.read_csv(labels_path, nrows=0).columns:
            labels = validate_and_read_labels(labels_path, NUMERIC_LABEL_COLUMN_NAME, require_numeric_values=True)
            return labels.assign(**{NUMERIC_LABEL_COLUMN_NAME: pd.to_numeric(labels[NUMERIC_LABEL_COLUMN_NAME])})
        labels = validate_and_read_labels(labels_path, LABEL_COLUMN_NAME)
        converted, _ = self.validate_and_numericalize_labels({"eval": labels}, task_metadata)
        return converted["eval"]

    def validate_and_read_split_ids(
        self, split_dirs: dict[str, Path], agent_written: set[Path],
        *, dataset_dir: Path, step_dir: Path, task_metadata: dict,
    ) -> dict[str, set[str]]:
        metadata = json.loads((dataset_dir / METADATA_FILE_NAME).read_text(encoding="utf-8"))
        self._validate_splits(split_dirs, metadata["input_structure"])
        labels = {
            name: pd.read_csv(path / self.reference_filename, dtype={ID_COLUMN_NAME: str}, keep_default_na=False)
            for name, path in split_dirs.items()
        }
        self.validate_mini_train(labels[TRAIN_SPLIT], labels[MINI_TRAIN_SPLIT])
        for split_dir in agent_written:
            validate_generated_split(split_dir, dataset_dir)
        return {name: set(frame[ID_COLUMN_NAME]) for name, frame in labels.items()}

    @abstractmethod
    def score(self, labels: pd.DataFrame, predictions: pd.DataFrame) -> dict[str, float]:
        """Compute task metrics from prepared labels and predictions.

        The caller matches the two tables on `id` so rows at the same
        position refer to the same sample. Read the prediction columns
        required by the task from `predictions`.
        """
        raise NotImplementedError

    @abstractmethod
    def validate_and_numericalize_labels(
        self, split_labels: dict[str, pd.DataFrame], metadata: dict,
        *, fit: bool = False, options: dict | None = None,
    ) -> tuple[dict[str, pd.DataFrame], dict]:
        """Validate and convert labels to numeric values for each split.

        `split_labels` maps split names to DataFrames with `id` and `label`
        columns. Return DataFrames keyed by the same split names, preserving
        `id` and replacing `label` with `numeric_label`.

        With `fit=True`, the task may derive an encoding or use one supplied
        through `metadata` or `options`. With `fit=False`, reuse the encoding
        from `metadata` if needed.

        Also return a JSON-serializable dictionary saved under `task_metadata`
        in the prepared dataset metadata. Classification returns `label_to_scalar`
        so test preparation and evaluation can reuse the training class IDs.
        Return `{}` when there is no label metadata to save.
        """
        raise NotImplementedError

    @abstractmethod
    def validate_mini_train(self, train: pd.DataFrame, mini_train: pd.DataFrame) -> None:
        """Check task-specific mini-train rules using the prepared label tables.

        Both `train` and `mini_train` contain `id` and `numeric_label` columns.
        Raise `ValueError` if mini-train violates the task's rules.
        """
        raise NotImplementedError
