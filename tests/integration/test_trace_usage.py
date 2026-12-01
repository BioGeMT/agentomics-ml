import asyncio
from collections import Counter
from decimal import Decimal

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage

from agentomics.agents.agent_utils import run_agent
from agentomics.agents.steps.data_representation import DataRepresentationOutput, DataRepresentationStep
from agentomics.run_logging.trace_usage import read_trace_usage
from agentomics.runtime.read_write_utils import load_current_iteration_index
from agentomics.utils.exceptions import AgentRunFailed
from tests.helpers import create_model_calling_output_tool, create_runtime_step


def _run(agent, trace_path):
    return asyncio.run(
        run_agent(agent=agent, user_prompt="Work.", max_steps=5, message_history=None, trace_path=trace_path, verbose=False)
    )


def _answering_model(usage: RequestUsage) -> FunctionModel:
    return FunctionModel(lambda _messages, _info: ModelResponse(parts=[TextPart(content="done")], usage=usage))


def test_a_steps_model_calls_and_its_lessons_model_calls_are_counted_under_the_step(
    initialized_run_config, prepared_iteration
):
    step = create_runtime_step(
        DataRepresentationStep,
        initialized_run_config,
        model=create_model_calling_output_tool(
            DataRepresentationOutput(representation="One-hot encoding."),
            RequestUsage(input_tokens=100, output_tokens=7),
        ),
        trace_analysis_model=_answering_model(RequestUsage(input_tokens=40, output_tokens=3)),
    )

    asyncio.run(step.run())

    traces_dir = initialized_run_config.traces_dir(load_current_iteration_index(initialized_run_config))
    assert read_trace_usage(traces_dir) == {
        step.step_id: Counter(input_tokens=140, output_tokens=10, tool_calls=1, unpriced_requests=2),
    }


def test_cost_of_priced_model_calls_is_counted(tmp_path):
    def model(messages, _info):
        usage = RequestUsage(input_tokens=100, output_tokens=7, cost=Decimal("0.25"))
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="list_files")], usage=usage)
        return ModelResponse(parts=[TextPart(content="done")], usage=usage)

    agent = Agent(FunctionModel(model))

    @agent.tool_plain
    def list_files() -> str:
        return "train.csv"

    _run(agent, tmp_path / "trace.jsonl")

    usage = read_trace_usage(tmp_path)["trace"]
    assert usage["cost"] == pytest.approx(0.5)
    assert usage["unpriced_requests"] == 0


def test_tokens_spent_before_a_failure_are_counted(tmp_path):
    agent = Agent(
        FunctionModel(
            lambda _messages, _info: ModelResponse(
                parts=[ToolCallPart(tool_name="train", args={})],
                usage=RequestUsage(input_tokens=300, output_tokens=20),
            )
        )
    )

    @agent.tool_plain
    def train() -> str:
        raise RuntimeError("training crashed")

    with pytest.raises(AgentRunFailed):
        _run(agent, tmp_path / "trace.jsonl")

    assert read_trace_usage(tmp_path)["trace"] == Counter(
        input_tokens=300, output_tokens=20, tool_calls=1, unpriced_requests=1
    )


def test_tool_calls_are_counted(tmp_path):
    def model(messages, _info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart(tool_name="list_files"), ToolCallPart(tool_name="list_files")])
        return ModelResponse(parts=[TextPart(content="done")])

    agent = Agent(FunctionModel(model))

    @agent.tool_plain
    def list_files() -> str:
        return "train.csv"

    _run(agent, tmp_path / "trace.jsonl")

    assert read_trace_usage(tmp_path)["trace"]["tool_calls"] == 2


def test_model_calls_that_failed_without_a_response_do_not_make_the_cost_unknown(tmp_path):
    def failing_model(_messages, _info):
        raise RuntimeError("Provider returned an empty response")

    agent = Agent(FunctionModel(failing_model))

    with pytest.raises(AgentRunFailed):
        _run(agent, tmp_path / "trace.jsonl")

    assert read_trace_usage(tmp_path)["trace"]["unpriced_requests"] == 0


def test_a_broken_trace_line_is_skipped_and_the_rest_is_counted(tmp_path):
    agent = Agent(_answering_model(RequestUsage(input_tokens=100, output_tokens=7)))
    trace_path = tmp_path / "trace.jsonl"
    _run(agent, trace_path)
    with trace_path.open("a") as trace:
        trace.write('{"kind": "response", "parts": [{"part_')

    assert read_trace_usage(tmp_path)["trace"] == Counter(input_tokens=100, output_tokens=7, unpriced_requests=1)
