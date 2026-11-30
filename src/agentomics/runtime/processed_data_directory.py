from __future__ import annotations

import pandas as pd

from agentomics.agents.data_collection.spec import DataCollectionSpec
from agentomics.datasets.data_contract import (
    ID_COLUMN_NAME,
    INPUT_DIR_NAME,
    LABEL_COLUMN_NAME,
    LABELS_FILE_NAME,
    validate_and_read_labels,
    validate_split_entries,
)
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.ml_tasks import get_task


def validate_processed_data_directory(config: DataModuleConfig, spec: DataCollectionSpec) -> None:
    input_dir = config.samples_dir / INPUT_DIR_NAME
    if not input_dir.is_dir() or not any(input_dir.iterdir()):
        raise ValueError(f"{input_dir} must be a folder that holds the data of the samples")
    validate_split_entries(config.samples_dir, DataModuleConfig.SAMPLES_DIRNAME)
    labels = load_processed_labels(config)
    get_task(spec.task_type).validate_processed_labels(labels, spec.classes)
    if not config.sample_annotations_path.is_file():
        raise ValueError(f"{config.sample_annotations_path} does not exist")
    annotations = pd.read_csv(config.sample_annotations_path, dtype=str, keep_default_na=False)
    if ID_COLUMN_NAME not in annotations.columns or sorted(annotations[ID_COLUMN_NAME]) != sorted(labels[ID_COLUMN_NAME]):
        raise ValueError(
            f"{config.sample_annotations_path} must have a column {ID_COLUMN_NAME} with exactly the ids of "
            f"{config.samples_dir / LABELS_FILE_NAME}, each once"
        )


def load_processed_labels(config: DataModuleConfig) -> pd.DataFrame:
    return validate_and_read_labels(config.samples_dir / LABELS_FILE_NAME, LABEL_COLUMN_NAME)
