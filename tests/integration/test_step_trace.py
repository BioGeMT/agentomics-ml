import asyncio
from unittest.mock import Mock

import pytest
from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from agentomics.agents.steps.data_representation import (
    DataRepresentationOutput,
    DataRepresentationStep,
)
from tests.helpers import create_model_calling_output_tool, create_runtime_step


def _run_step(config) -> None:
    step = create_runtime_step(
        DataRepresentationStep,
        config,
        model=create_model_calling_output_tool(DataRepresentationOutput(representation="One-hot encoding.")),
        trace_analysis_model=FunctionModel(lambda messages, info: ModelResponse(parts=[TextPart("- A lesson.")])),
    )
    asyncio.run(step.run())


def _trace_path(config):
    return create_runtime_step(DataRepresentationStep, config, model=Mock()).trace_path


def _lessons_trace_path(config):
    return create_runtime_step(DataRepresentationStep, config, model=Mock()).lessons_trace_path


def test_a_step_writes_its_trace_and_its_lessons_trace(initialized_run_config, prepared_iteration):
    _run_step(initialized_run_config)

    for trace_path in (_trace_path(initialized_run_config), _lessons_trace_path(initialized_run_config)):
        lines = trace_path.read_text(encoding="utf-8").splitlines()
        first_message = TypeAdapter(ModelMessage).validate_json(lines[0])
        assert first_message.parts[0].part_kind == "user-prompt"


def test_a_step_does_not_overwrite_an_existing_trace(initialized_run_config, prepared_iteration):
    trace_path = _trace_path(initialized_run_config)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("an existing trace\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _run_step(initialized_run_config)

    assert trace_path.read_text(encoding="utf-8") == "an existing trace\n"
