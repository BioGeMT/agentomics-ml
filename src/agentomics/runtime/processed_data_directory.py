from __future__ import annotations

import subprocess

import pandas as pd
from pydantic import BaseModel

from agentomics.datasets.data_contract import (
    ID_COLUMN_NAME,
    INPUT_DIR_NAME,
    LABEL_COLUMN_NAME,
    LABELS_FILE_NAME,
    validate_and_read_labels,
    validate_split_entries,
)
from agentomics.runtime.filesystem import chown_tree_to_root, find_symlinks_in_dir
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.data_module_spec import DataModuleSpec


def initialize_processed_data_directory(config: DataModuleConfig, agent_user: str) -> None:
    config.processing_traces_dir.mkdir(parents=True, exist_ok=True)
    config.processing_work_dir.mkdir(exist_ok=True)
    chown_tree_to_root(config.processed_data_dir)
    # Only the work folder, so that the agent cannot change the output, traces and reviews of its step.
    # Recursive, so that a rerun can change the files of a failed attempt, which the host user owns after a run.
    subprocess.run(["chown", "-R", agent_user, str(config.processing_work_dir)], check=True)


def validate_processed_data_directory(config: DataModuleConfig, spec: DataModuleSpec) -> None:
    input_dir = config.samples_dir / INPUT_DIR_NAME
    if not input_dir.is_dir() or not any(input_dir.iterdir()):
        raise ValueError(f"{input_dir} must be a folder that holds the data of the samples")
    validate_split_entries(config.samples_dir, DataModuleConfig.SAMPLES_DIRNAME)
    symlinks = find_symlinks_in_dir(config.processing_work_dir, include_root=True)
    if symlinks:
        raise ValueError(f"{config.processing_work_dir} must hold files, not symlinks: {symlinks}")
    labels = _validate_and_read_processed_labels(config, spec)
    if not config.sample_annotations_path.is_file():
        raise ValueError(f"{config.sample_annotations_path} does not exist")
    input_tables = sorted(path for path in input_dir.iterdir() if path.is_file())
    for table_path in [*input_tables, config.sample_annotations_path]:
        try:
            table = pd.read_csv(table_path, usecols=[ID_COLUMN_NAME], dtype=str, keep_default_na=False)
        except (ValueError, pd.errors.EmptyDataError, pd.errors.ParserError) as error:
            raise ValueError(
                f"{table_path} must be a CSV table with a column {ID_COLUMN_NAME} that holds exactly the ids of "
                f"{config.samples_dir / LABELS_FILE_NAME}, each once"
            ) from error
        if sorted(table[ID_COLUMN_NAME]) != sorted(labels[ID_COLUMN_NAME]):
            raise ValueError(
                f"{table_path} must be a CSV table with a column {ID_COLUMN_NAME} that holds exactly the ids of "
                f"{config.samples_dir / LABELS_FILE_NAME}, each once"
            )


def _validate_and_read_processed_labels(config: DataModuleConfig, spec: DataModuleSpec) -> pd.DataFrame:
    """Read the labels and check them against the spec: its classes when it lists them, numbers otherwise."""
    labels = validate_and_read_labels(
        config.samples_dir / LABELS_FILE_NAME, LABEL_COLUMN_NAME, require_numeric_values=not spec.classes,
    )
    if spec.classes:
        unknown_labels = sorted(set(labels[LABEL_COLUMN_NAME]) - set(spec.classes))
        if unknown_labels:
            raise ValueError(
                f"The labels must be classes of the spec: {spec.classes}. "
                f"Labels that are not a class: {unknown_labels[:10]} (showing up to 10)"
            )
    return labels


def summarize_processed_labels(config: DataModuleConfig, spec: DataModuleSpec) -> dict:
    """Summarize the labels for a reviewer that cannot read every row: the samples of each class of the spec, or the range of the numbers."""
    labels = _validate_and_read_processed_labels(config, spec)[LABEL_COLUMN_NAME]
    if spec.classes:
        return labels.value_counts().reindex(spec.classes, fill_value=0).to_dict()
    return pd.to_numeric(labels).describe().to_dict()


def append_data_processing_review(config: DataModuleConfig, review: BaseModel) -> None:
    with config.processing_reviews_path.open("a", encoding="utf-8") as file:
        file.write(review.model_dump_json() + "\n")
