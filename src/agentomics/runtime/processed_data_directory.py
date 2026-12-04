from __future__ import annotations

import subprocess

import pandas as pd
from pydantic import BaseModel

from agentomics.agents.data_collection.spec import DataCollectionSpec
from agentomics.datasets.data_contract import (
    ID_COLUMN_NAME,
    INPUT_DIR_NAME,
    LABEL_COLUMN_NAME,
    LABELS_FILE_NAME,
    validate_and_read_labels,
    validate_split_entries,
)
from agentomics.runtime.filesystem import find_symlinks_in_dir
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.ml_tasks import get_task


def initialize_processed_data_directory(config: DataModuleConfig, agent_user: str) -> None:
    config.processing_traces_dir.mkdir(parents=True, exist_ok=True)
    config.processing_work_dir.mkdir(exist_ok=True)
    # Only the working folder, so that the agent cannot change the output, traces and reviews of its step.
    # Recursive, so that a rerun can change the files of a failed attempt, which the host user owns after a run.
    subprocess.run(["chown", "-R", agent_user, str(config.processing_work_dir)], check=True)


def validate_processed_data_directory(config: DataModuleConfig, spec: DataCollectionSpec) -> None:
    input_dir = config.samples_dir / INPUT_DIR_NAME
    if not input_dir.is_dir() or not any(input_dir.iterdir()):
        raise ValueError(f"{input_dir} must be a folder that holds the data of the samples")
    validate_split_entries(config.samples_dir, DataModuleConfig.SAMPLES_DIRNAME)
    symlinks = find_symlinks_in_dir(config.samples_dir, include_root=True) + [
        path for path in [config.sample_annotations_path] if path.is_symlink()
    ]
    if symlinks:
        raise ValueError(f"The samples and the sample annotations must be files, not symlinks: {symlinks}")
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


def append_data_processing_review(config: DataModuleConfig, review: BaseModel) -> None:
    with config.processing_reviews_path.open("a", encoding="utf-8") as file:
        file.write(review.model_dump_json() + "\n")
