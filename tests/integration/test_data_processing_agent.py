import asyncio
import json
import subprocess

import pytest
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from agentomics.agents.data_processing.output import DataProcessingOutput
from agentomics.agents.data_processing.processor import DataProcessingStep
from agentomics.datasets.data_contract import LABELS_FILE_NAME
from agentomics.utils.config import Config
from agentomics.utils.data_module_spec import DataModuleSpec
from agentomics.utils.exceptions import StepFailed
from tests.helpers import (
    create_download_context,
    create_failing_model,
    create_model_calling_output_tool,
    create_response_calling_output_tool,
    create_reviewer_model,
    create_symlink_now,
    load_review_verdicts,
    mock_downloads,
    write_processed_data,
)

URL = "https://example.org"
CLASSIFICATION_SPEC = DataModuleSpec(
    task_type="classification",
    description="Predict a binary label.",
    inputs=["measurements"],
    label="diagnosis",
    classes=["benign", "malignant"],
)
CLASSIFICATION_LABELS = {"a": "benign", "b": "malignant"}
REGRESSION_SPEC = DataModuleSpec(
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
    summary="All 2 rows of files/a.csv are samples.",
)


@pytest.fixture
def data_module_config_with_collected_file(initialized_data_module_config, download_file_tool, monkeypatch):
    """Create the config of a data module workspace whose collected data folder holds files/a.csv."""
    mock_downloads(monkeypatch, {f"{URL}/a.csv": b"a" * 100})
    download_file_tool.function(create_download_context(initialized_data_module_config), f"{URL}/a.csv", "a.csv")
    return initialized_data_module_config


def _create_processor_model_creating_a_symlink_in_the_work_folder(config) -> FunctionModel:
    """Create a local model that creates a symlink to the collected file in the work folder and then calls the output tool."""
    def respond(_messages, info: AgentInfo) -> ModelResponse:
        link = config.processing_work_dir / "linked.csv"
        if not link.is_symlink():
            create_symlink_now(link, config.files_dir / "a.csv")
        return create_response_calling_output_tool(info, OUTPUT)

    return FunctionModel(respond)


def _run_as_agent_user(command: str) -> int:
    return subprocess.run(["runuser", "-u", Config.AGENT_USER, "--", "bash", "-c", command], capture_output=True).returncode


@pytest.mark.parametrize(
    ("spec", "labels"), [(CLASSIFICATION_SPEC, CLASSIFICATION_LABELS), (REGRESSION_SPEC, REGRESSION_LABELS)],
)
def test_processing_ends_when_a_review_accepts(data_module_config_with_collected_file, spec, labels):
    config = data_module_config_with_collected_file
    write_processed_data(config, labels)

    asyncio.run(DataProcessingStep(config, spec, create_model_calling_output_tool(OUTPUT), create_reviewer_model([False, True])).run())

    assert load_review_verdicts(config.processing_reviews_path) == [False, True]
    output = json.loads((config.processed_data_dir / DataProcessingStep.output_filename).read_text(encoding="utf-8"))["payload"]
    assert output["label_definition"] == OUTPUT.label_definition


def test_the_processing_and_each_review_write_a_trace_in_the_order_they_ran(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)

    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(OUTPUT), create_reviewer_model([False, True])).run())

    traces = sorted(config.processing_traces_dir.iterdir())
    assert [path.stem.split("_", 1)[1] for path in traces] == ["processing", "review", "review"]
    assert all(path.stat().st_size > 0 for path in traces)


def test_agent_user_can_read_and_cannot_change_the_output_traces_and_reviews_of_its_step(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)
    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(OUTPUT), create_reviewer_model([True])).run())
    logs = [config.processed_data_dir / DataProcessingStep.output_filename, *config.processing_traces_dir.iterdir(), config.processing_reviews_path]
    contents_before = [path.read_bytes() for path in logs]

    assert all(_run_as_agent_user(f"cat {path}") == 0 for path in logs)
    assert all(_run_as_agent_user(f"echo tampered >> {path}") != 0 for path in logs)
    assert _run_as_agent_user(f"rm -rf {config.processing_traces_dir}") != 0
    assert _run_as_agent_user(f"touch {config.processed_data_dir / 'new.json'}") != 0
    assert [path.read_bytes() for path in logs] == contents_before


def test_samples_with_a_label_that_is_not_a_class_of_the_spec_are_not_reviewed(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, {"a": "benign", "b": "unknown"})

    with pytest.raises(StepFailed):
        asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(OUTPUT), create_reviewer_model([True] * (config.max_validation_retries + 1))).run())

    assert not config.processing_reviews_path.exists()


def test_samples_are_not_reviewed_when_the_work_folder_holds_a_symlink(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)
    reviewer_model = create_reviewer_model([True] * (config.max_validation_retries + 1))

    with pytest.raises(StepFailed):
        asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, _create_processor_model_creating_a_symlink_in_the_work_folder(config), reviewer_model).run())

    assert not config.processing_reviews_path.exists()


def test_rerun_gives_the_agent_user_the_work_folder_and_returns_ownership_to_root_on_completion(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)
    # After a run, the host user owns the workspace; nobody stands in for the host user.
    subprocess.run(["chown", "-R", "nobody", str(config.processed_data_dir)], check=True)
    owners_during_run = []

    def respond(_messages, info: AgentInfo) -> ModelResponse:
        owners_during_run.append((config.samples_dir / LABELS_FILE_NAME).owner())
        return create_response_calling_output_tool(info, OUTPUT)

    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, FunctionModel(respond), create_reviewer_model([True])).run())

    assert owners_during_run == [Config.AGENT_USER]
    assert (config.samples_dir / LABELS_FILE_NAME).owner() == "root"


def test_finished_processing_is_not_processed_again(data_module_config_with_collected_file):
    config = data_module_config_with_collected_file
    write_processed_data(config, CLASSIFICATION_LABELS)
    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_model_calling_output_tool(OUTPUT), create_reviewer_model([True])).run())

    asyncio.run(DataProcessingStep(config, CLASSIFICATION_SPEC, create_failing_model(), create_failing_model()).run())

    assert load_review_verdicts(config.processing_reviews_path) == [True]
