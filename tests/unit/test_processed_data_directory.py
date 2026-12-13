import pytest

from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.runtime.processed_data_directory import (
    summarize_processed_labels,
    validate_processed_data_directory,
)
from agentomics.utils.data_module_spec import DataModuleSpec
from tests.helpers import write_processed_data

CLASSIFICATION_SPEC = DataModuleSpec(
    task_type="classification", description="d", inputs=["i"], label="l", classes=["benign", "malignant"],
)
REGRESSION_SPEC = DataModuleSpec(task_type="regression", description="d", inputs=["i"], label="l")


@pytest.mark.parametrize(
    ("spec", "labels"),
    [
        (CLASSIFICATION_SPEC, {"a": "benign", "b": "malignant"}),
        (CLASSIFICATION_SPEC, {"a": "benign", "b": "benign"}),
        (REGRESSION_SPEC, {"a": "1.5", "b": "-2"}),
    ],
)
def test_samples_with_labels_that_fit_the_spec_are_valid(initialized_data_module_config, spec, labels):
    write_processed_data(initialized_data_module_config, labels)

    validate_processed_data_directory(initialized_data_module_config, spec)


@pytest.mark.parametrize(
    ("spec", "labels", "message"),
    [
        (CLASSIFICATION_SPEC, {"a": "benign", "b": "malignant", "c": "unknown"}, r"Labels that are not a class: \['unknown'\]"),
        (REGRESSION_SPEC, {"a": "1.5", "b": "high"}, r"non-numeric label values: \['high'\]"),
        (REGRESSION_SPEC, {"a": "1.5", "b": "inf"}, r"non-finite label values: \['inf'\]"),
    ],
)
def test_labels_that_do_not_fit_the_spec_make_the_folder_invalid(initialized_data_module_config, spec, labels, message):
    write_processed_data(initialized_data_module_config, labels)

    with pytest.raises(ValueError, match=message):
        validate_processed_data_directory(initialized_data_module_config, spec)


def test_sample_missing_from_the_annotations_makes_the_folder_invalid(initialized_data_module_config):
    write_processed_data(initialized_data_module_config, {"a": "benign", "b": "malignant"}, annotation_ids=["a"])

    with pytest.raises(ValueError, match="exactly the ids"):
        validate_processed_data_directory(initialized_data_module_config, CLASSIFICATION_SPEC)


@pytest.mark.parametrize("table_content", ["id,measurement\na,1\n", "measurement\n1\n2\n"])
def test_input_table_without_the_ids_of_the_labels_makes_the_folder_invalid(initialized_data_module_config, table_content):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    (config.samples_dir / INPUT_DIR_NAME / "data.csv").write_text(table_content, encoding="utf-8")

    with pytest.raises(ValueError, match="data.csv must be a CSV table"):
        validate_processed_data_directory(config, CLASSIFICATION_SPEC)


def test_file_next_to_the_input_and_the_labels_makes_the_folder_invalid(initialized_data_module_config):
    write_processed_data(initialized_data_module_config, {"a": "benign", "b": "malignant"})
    (initialized_data_module_config.samples_dir / "notes.txt").write_text("x", encoding="utf-8")

    with pytest.raises(ValueError, match="notes.txt"):
        validate_processed_data_directory(initialized_data_module_config, CLASSIFICATION_SPEC)


def test_symlink_among_the_samples_makes_the_folder_invalid(initialized_data_module_config, tmp_path):
    write_processed_data(initialized_data_module_config, {"a": "benign", "b": "malignant"})
    (tmp_path / "outside.csv").write_text("id\n", encoding="utf-8")
    (initialized_data_module_config.samples_dir / INPUT_DIR_NAME / "linked.csv").symlink_to(tmp_path / "outside.csv")

    with pytest.raises(ValueError, match="not symlinks"):
        validate_processed_data_directory(initialized_data_module_config, CLASSIFICATION_SPEC)


def test_samples_folder_that_is_a_symlink_makes_the_folder_invalid(initialized_data_module_config):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    config.samples_dir.rename(config.workspace_dir / "outside")
    config.samples_dir.symlink_to(config.workspace_dir / "outside")

    with pytest.raises(ValueError, match="not symlinks"):
        validate_processed_data_directory(config, CLASSIFICATION_SPEC)


def test_symlink_in_the_work_folder_makes_the_folder_invalid(initialized_data_module_config, tmp_path):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    (tmp_path / "outside.csv").write_text("id\n", encoding="utf-8")
    (config.processing_work_dir / "leftover_link.csv").symlink_to(tmp_path / "outside.csv")

    with pytest.raises(ValueError, match="not symlinks"):
        validate_processed_data_directory(config, CLASSIFICATION_SPEC)


def test_missing_samples_make_the_folder_invalid(initialized_data_module_config):
    with pytest.raises(ValueError, match="must be a folder that holds the data of the samples"):
        validate_processed_data_directory(initialized_data_module_config, CLASSIFICATION_SPEC)


def test_summarize_processed_labels_counts_every_class_including_zero_sample_classes(initialized_data_module_config):
    spec = DataModuleSpec(
        task_type="classification", description="d", inputs=["i"], label="l", classes=["benign", "malignant", "uncertain"],
    )
    write_processed_data(initialized_data_module_config, {"a": "benign", "b": "malignant", "c": "benign"})

    assert summarize_processed_labels(initialized_data_module_config, spec) == {
        "benign": 2,
        "malignant": 1,
        "uncertain": 0,
    }


def test_summarize_processed_labels_returns_regression_statistics(initialized_data_module_config):
    write_processed_data(initialized_data_module_config, {"a": "1", "b": "3", "c": "5"})

    summary = summarize_processed_labels(initialized_data_module_config, REGRESSION_SPEC)

    assert summary == pytest.approx({
        "count": 3.0,
        "mean": 3.0,
        "std": 2.0,
        "min": 1.0,
        "25%": 2.0,
        "50%": 3.0,
        "75%": 4.0,
        "max": 5.0,
    })
