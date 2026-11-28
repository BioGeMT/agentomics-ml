import asyncio

import pytest
from pydantic import TypeAdapter
from pydantic_ai.messages import ModelMessage

from agentomics.agents.steps.data_representation import (
    DataRepresentationOutput,
    DataRepresentationStep,
)
from agentomics.runtime.read_write_utils import load_current_iteration_index
from tests.helpers import create_model_calling_output_tool, create_runtime_step


def _run_step(config) -> None:
    step = create_runtime_step(
        DataRepresentationStep,
        config,
        model=create_model_calling_output_tool(DataRepresentationOutput(representation="One-hot encoding.")),
    )
    asyncio.run(step.run())


def _trace_path(config):
    return config.trace_path(load_current_iteration_index(config), DataRepresentationStep.step_id)


def test_a_step_writes_its_trace(initialized_run_config, prepared_iteration):
    _run_step(initialized_run_config)

    lines = _trace_path(initialized_run_config).read_text(encoding="utf-8").splitlines()
    first_message = TypeAdapter(ModelMessage).validate_json(lines[0])
    assert first_message.parts[0].part_kind == "user-prompt"


def test_a_step_does_not_overwrite_an_existing_trace(initialized_run_config, prepared_iteration):
    trace_path = _trace_path(initialized_run_config)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path.write_text("an existing trace\n", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _run_step(initialized_run_config)

    assert trace_path.read_text(encoding="utf-8") == "an existing trace\n"
