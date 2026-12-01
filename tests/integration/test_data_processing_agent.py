import asyncio
import json
from collections.abc import Iterable

import pytest
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentomics.agents.data_collection.spec import DataCollectionSpec
from agentomics.agents.data_processing.processor import DataProcessingOutput, DataProcessingStep
from agentomics.agents.data_processing.reviewer import DataProcessingReview
from agentomics.utils.exceptions import StepFailed
from tests.helpers import (
    create_download_context,
    create_failing_model,
    create_model_calling_output_tool,
    create_response_calling_output_tool,
    mock_downloads,
    write_processed_data,
)

URL = "https://example.org"
CLASSIFICATION_SPEC = DataCollectionSpec(
    task_type="classification",
    description="Predict a binary label.",
    inputs=["measurements"],
    label="diagnosis",
    classes=["benign", "malignant"],
)
CLASSIFICATION_LABELS = {"a": "benign", "b": "malignant"}
REGRESSION_SPEC = DataCollectionSpec(
    task_type="regression",
    description="Predict a number.",
    inputs=["measurements"],
    label="tumour size",
)
REGRESSION_LABELS = {"a": "1.5", "b": "-2"}
OUTPUT = DataProcessingOutput(
    sample_definition="One patient, a row of the table.",
    label_definition="The diagnosis column of a.csv.",
    annotation_columns="source: the collected file of the sample.",
    files_used=["files/a.csv"],
    files_not_used=[],
    records_not_used="",
    missing_data="",
)


@pytest.fixture
def data_module_config_with_collected_file(initialized_data_module_config, download_file_tool, monkeypatch):
    """Create the config of a data module workspace whose collected data folder holds files/a.csv."""
    mock_downloads(monkeypatch, {f"{URL}/a.csv": b"a" * 100})
    download_file_tool.function(create_download_context(initialized_data_module_config), f"{URL}/a.csv", "a.csv")
    return initialized_data_module_config


def _create_reviewer_model(review_verdicts: Iterable[bool]) -> FunctionModel:
    verdicts = iter(review_verdicts)

    def respond(_messages, info: AgentInfo) -> ModelResponse:
        accepted = next(verdicts)
        review = DataProcessingReview(accepted=accepted, issues=[] if accepted else ["two kinds of measurement are mixed"])
        return create_response_calling_output_tool(info, review)

    return FunctionModel(respond)


def _load_review_verdicts(config) -> list[bool]:
    return [json.loads(line)["accepted"] for line in config.processing_reviews_path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize(
    ("spec", "labels"), [(CLASSIFICATION_SPEC, CLASSIFICATION_LABELS), (REGRESSION_SPEC, REGRESSION_LABELS)],
)
def test_processing_ends_when_a_review_accepts(data_module_config_with_collected_file, spec, labels):
    config = data_module_config_with_collected_file
    write_processed_data(config, labels)

    asyncio.run(DataProcessingStep(config, spec, create_model_calling_output_tool(OUTPUT), _create_reviewer_model([False, True])).run())

    assert _load_review_verdicts(config) == [False, True]
    output = json.loads((config.processed_data_dir / DataProcessingStep.output_filename).read_text(encoding="utf-8"))["payload"]
    assert output["label_definition"] == OUTPUT.label_definition


def test_the_processing_and_each_review_write_a_trace_in_the_order_they_ran(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)

    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(OUTPUT), _create_reviewer_model([False, True])).run())

    traces = sorted(config.processing_traces_dir.iterdir())
    assert [path.stem.split("_", 1)[1] for path in traces] == ["processing", "review", "review"]
    assert all(path.stat().st_size > 0 for path in traces)


def test_samples_without_a_class_of_the_spec_are_not_reviewed(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, {"a": "benign", "b": "benign"})

    with pytest.raises(StepFailed):
        asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(OUTPUT), _create_reviewer_model([])).run())

    assert not config.processing_reviews_path.exists()


def test_output_naming_a_file_the_manifest_does_not_record_is_not_reviewed(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)
    output = OUTPUT.model_copy(update={"files_used": ["files/other.csv"]})

    with pytest.raises(StepFailed):
        asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(output), _create_reviewer_model([])).run())

    assert not config.processing_reviews_path.exists()


def test_finished_processing_is_not_processed_again(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)
    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(OUTPUT), _create_reviewer_model([True])).run())

    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_failing_model(), create_failing_model()).run())

    assert _load_review_verdicts(config) == [True]
