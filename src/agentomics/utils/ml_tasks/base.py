from abc import ABC, abstractmethod

import pandas as pd

from agentomics.utils.metrics import Metric


class MLTask(ABC):
    """Define label preparation, scoring, and workflow hooks for an ML task.

    Label DataFrames contain one row per sample, keyed by `id`. Raw label
    tables use `label`, and prepared label tables use `numeric_label`.
    Prediction tables also use `id`, with prediction columns defined by the task.
    """

    name: str

    @abstractmethod
    def metrics(self) -> dict[str, Metric]:
        """Return supported metrics, including their optimization directions."""
        raise NotImplementedError

    @abstractmethod
    def default_validation_metric(self) -> str:
        """Task-specific default metric used to select the best model."""
        raise NotImplementedError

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

    @abstractmethod
    def inference_output_description(self, metadata: dict) -> str:
        """Describe the task's prediction format for the inference agent."""
        raise NotImplementedError

    def validate_collection_classes(self, classes: list[str] | None) -> None:
        """Apply optional class-list rules for data collection.

        Raise `ValueError` if the supplied classes violate the task's rules.
        """
        return None

    def processed_labels_description(self) -> str:
        """Optional task-specific sentence on how to write the labels of processed data.

        Processed data are the samples that the data processing agent builds from
        collected files. The sentence is added to that agent's prompt, for example
        "The labels are numbers." Return "" when the task has no rule to state.
        """
        return ""

    def validate_processed_labels(self, labels: pd.DataFrame, classes: list[str] | None) -> None:
        """Apply optional task-specific rules to the labels of processed data.

        `labels` contains `id` and `label` columns, and `classes` are the classes
        of the data collection. Raise `ValueError` if the labels violate the task's rules;
        the message is sent to the data processing agent, so it should say what to fix.
        """
        return None

    def summarize_processed_labels(self, labels: pd.DataFrame) -> dict:
        """Return a JSON-serializable summary of the labels of processed data.

        `labels` contains `id` and `label` columns. The summary is given to the
        reviewer of the processed data as JSON, so that it sees the distribution of
        the labels without reading every row, for example the number of samples per class.
        """
        return {"count": len(labels)}

    def get_task_knowledge(self, metadata: dict) -> str:
        """Optional task-specific context appended to the dataset description."""
        return ""

    def split_instructions(self) -> tuple[str, str]:
        """Optional task-specific instructions for the split agent.
        Returns a tuple of (validation instructions, mini-train instructions).
        """
        return ("", "")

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
