import pytest

from agentomics.agents.data_collection.spec import DataCollectionSpec
from agentomics.runtime.processed_data_directory import validate_processed_data_directory
from tests.helpers import write_processed_data

CLASSIFICATION_SPEC = DataCollectionSpec(
    task_type="classification", description="d", inputs=["i"], label="l", classes=["benign", "malignant"],
)
REGRESSION_SPEC = DataCollectionSpec(task_type="regression", description="d", inputs=["i"], label="l")


@pytest.mark.parametrize(
    ("spec", "labels"),
    [(CLASSIFICATION_SPEC, {"a": "benign", "b": "malignant"}), (REGRESSION_SPEC, {"a": "1.5", "b": "-2"})],
)
def test_samples_with_labels_that_fit_the_task_are_valid(initialized_data_module_config, spec, labels):
    write_processed_data(initialized_data_module_config, labels)

    validate_processed_data_directory(initialized_data_module_config, spec)


@pytest.mark.parametrize(
    ("spec", "labels", "message"),
    [
        (CLASSIFICATION_SPEC, {"a": "benign", "b": "benign"}, r"Classes without a sample: \['malignant'\]"),
        (CLASSIFICATION_SPEC, {"a": "benign", "b": "malignant", "c": "unknown"}, r"Labels that are not a class: \['unknown'\]"),
        (REGRESSION_SPEC, {"a": "1.5", "b": "high", "c": "inf"}, r"Invalid labels: \['high', 'inf'\]"),
    ],
)
def test_labels_that_do_not_fit_the_task_make_the_folder_invalid(initialized_data_module_config, spec, labels, message):
    write_processed_data(initialized_data_module_config, labels)

    with pytest.raises(ValueError, match=message):
        validate_processed_data_directory(initialized_data_module_config, spec)


def test_annotations_without_a_sample_make_the_folder_invalid(initialized_data_module_config):
    write_processed_data(initialized_data_module_config, {"a": "benign", "b": "malignant"}, annotation_ids=["a"])

    with pytest.raises(ValueError, match="exactly the ids"):
        validate_processed_data_directory(initialized_data_module_config, CLASSIFICATION_SPEC)


def test_file_next_to_the_input_and_the_labels_makes_the_folder_invalid(initialized_data_module_config):
    write_processed_data(initialized_data_module_config, {"a": "benign", "b": "malignant"})
    (initialized_data_module_config.samples_dir / "notes.txt").write_text("x", encoding="utf-8")

    with pytest.raises(ValueError, match="notes.txt"):
        validate_processed_data_directory(initialized_data_module_config, CLASSIFICATION_SPEC)


def test_missing_samples_make_the_folder_invalid(initialized_data_module_config):
    with pytest.raises(ValueError, match="must be a folder that holds the data of the samples"):
        validate_processed_data_directory(initialized_data_module_config, CLASSIFICATION_SPEC)
