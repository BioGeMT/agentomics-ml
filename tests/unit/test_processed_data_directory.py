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


@pytest.mark.parametrize(
    "metadata_content",
    [
        "id,source\na,a.csv\n",
        "source\na.csv\nb.csv\n",
        "id,source\na,a.csv\na,a.csv\nb,a.csv\n",
        "id,source\na,a.csv\nb,a.csv\nc,a.csv\n",
        "",
    ],
)
def test_metadata_without_the_ids_of_the_labels_makes_the_folder_invalid(initialized_data_module_config, metadata_content):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    config.sample_metadata_path.write_text(metadata_content, encoding="utf-8")

    with pytest.raises(ValueError, match="exactly the ids"):
        validate_processed_data_directory(config, CLASSIFICATION_SPEC)


def test_missing_metadata_file_makes_the_folder_invalid(initialized_data_module_config):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    config.sample_metadata_path.unlink()

    with pytest.raises(ValueError, match="does not exist"):
        validate_processed_data_directory(config, CLASSIFICATION_SPEC)


def test_metadata_with_reordered_ids_is_valid(initialized_data_module_config):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    config.sample_metadata_path.write_text("id,source\nb,a.csv\na,a.csv\n", encoding="utf-8")

    validate_processed_data_directory(config, CLASSIFICATION_SPEC)


@pytest.mark.parametrize(
    "input_files",
    [
        {"a.fasta": ">a\nACGT\n", "b.fasta": ">b\nTGCA\n"},
        {"seqs/a.fasta": ">a\nACGT\n", "seqs/b.fasta": ">b\nTGCA\n"},
        {"data.csv": "id,measurement\na,1\na,2\n"},
    ],
)
def test_flexible_input_folder_layouts_are_valid(initialized_data_module_config, input_files):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    input_dir = config.samples_dir / INPUT_DIR_NAME
    (input_dir / "data.csv").unlink()
    for rel_path, content in input_files.items():
        target = input_dir / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    validate_processed_data_directory(config, CLASSIFICATION_SPEC)


def test_input_folder_with_only_an_empty_subfolder_makes_the_folder_invalid(initialized_data_module_config):
    config = initialized_data_module_config
    write_processed_data(config, {"a": "benign", "b": "malignant"})
    input_dir = config.samples_dir / INPUT_DIR_NAME
    (input_dir / "data.csv").unlink()
    (input_dir / "empty_subdir").mkdir()

    with pytest.raises(ValueError, match="must be a folder that holds the data of the samples"):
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
