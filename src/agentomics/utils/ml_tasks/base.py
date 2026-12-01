from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd

from agentomics.utils.metrics import Metric


class MLTask(ABC):
    """Define artifact names, metrics, and workflow hooks for an ML task."""

    name: str
    uses_request_manifests = False
    reference_filename = "labels.csv"
    prediction_filename = "predictions.csv"

    def evaluation_filename(self, split: str) -> str:
        return f"eval_predictions_{split}{Path(self.prediction_filename).suffix}"

    @abstractmethod
    def metrics(self) -> dict[str, Metric]:
        """Return supported metrics, including their optimization directions."""
        raise NotImplementedError

    @abstractmethod
    def default_validation_metric(self) -> str:
        """Task-specific default metric used to select the best model."""
        raise NotImplementedError

    def validation_metrics(self, metadata: dict) -> tuple[str, dict[str, Metric]]:
        return self.default_validation_metric(), self.metrics()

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
    def split_artifact_instructions(self, train_split_path: Path, *, mini_train_only: bool) -> str:
        """Describe what the split agent must write for each new split."""
        raise NotImplementedError

    def split_instructions(self) -> tuple[str, str]:
        """Optional task-specific instructions for the split agent.
        Returns a tuple of (validation instructions, mini-train instructions).
        """
        return "", ""

    def get_plot_data(
        self, labeled: pd.DataFrame, predictions: pd.DataFrame, metadata: dict,
    ) -> dict[str, tuple[pd.Series, pd.Series]]:
        """Prepare plot data for one split in the final report.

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

    def split_layout_description(self) -> str:
        return (
            f"Each split contains data in input/ and labels keyed by id in {self.reference_filename}. "
            "The input/ interface stays fixed."
        )

    def split_artifact_instructions(self, train_split_path: Path, *, mini_train_only: bool) -> str:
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
