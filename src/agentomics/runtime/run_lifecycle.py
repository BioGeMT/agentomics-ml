from __future__ import annotations

import time

import weave

from agentomics.agents.prompt_builder import build_iteration_base_prompt, get_system_prompt
from agentomics.run_logging.logging_helpers import log_files, log_iteration_failure, log_run_metrics
from agentomics.run_logging.token_tracing import TokenUsageProcessor, enable_token_tracing, step_scope
from agentomics.runtime.best_iteration_snapshot import update_best_iteration_snapshot
from agentomics.runtime.conda_utils import initialize_shared_environment
from agentomics.runtime.git_checkpoints import commit_iteration_end
from agentomics.runtime.read_write_utils import (
    archive_current_iteration,
    get_next_iteration_index,
    initialize_current_iteration_workspace,
    initialize_current_iteration_metadata,
    initialize_current_iteration_state,
    load_iteration_state,
    update_current_iteration_state,
    write_current_iteration_base_prompt,
    write_current_iteration_system_prompt,
)
from agentomics.agents.steps.step_registry import get_step_sequence
from agentomics.tools.tool_registry import create_tools
from agentomics.utils.config import Config
from agentomics.utils.exceptions import StepFailed
from agentomics.utils.providers.provider import Provider
from pydantic_ai import Tool
from pydantic_ai.models import Model


@weave.op(call_display_name=lambda call: f"Agentomics run - agent_id: {call.inputs['config'].agent_id}")
async def run_agentomics(
    config: Config, default_model: Model, iteration_plan_model: Model, trace_analysis_model: Model, provider: Provider
) -> None:
    total_iterations = config.iterations
    token_usage = enable_token_tracing()
    if "paper_qa" in config.tool_ids and not default_model.profile["supports_image_input"]:
        raise ValueError(
            f"Model {default_model.model_name} must support image input when paper_qa is enabled; "
            "use an image-capable model or run without the paper API keys."
        )
    initialize_shared_environment(config)
    tools = create_tools(config, config.tool_ids)
    print(f"Starting training loop with {total_iterations} iterations") #TODO for run continuing this is wrong?

    while True:
        iteration = get_next_iteration_index(config)
        if iteration >= total_iterations:
            return
        print(f"\n=== ITERATION {iteration} / {total_iterations - 1} ===")
        await _run_iteration(
            config=config, 
            iteration=iteration, 
            default_model=default_model,
            iteration_plan_model=iteration_plan_model,
            trace_analysis_model=trace_analysis_model,
            provider=provider,
            tools=tools,
            token_usage=token_usage,
        )

@weave.op(call_display_name=lambda call: f"Iteration: {call.inputs['iteration']}")
async def _run_iteration(config: Config, iteration: int, default_model: Model, iteration_plan_model: Model, trace_analysis_model: Model, provider: Provider, tools: list[Tool], token_usage: TokenUsageProcessor):
    prepare_iteration_workspace(config=config, iteration=iteration)
    steps = [
        step_cls(config, default_model, iteration_plan_model, trace_analysis_model, provider, tools)
        for step_cls in get_step_sequence(config)
    ]
    for step in steps:
        step.on_iteration_start(iteration)
    try:
        for step in steps:
            with step_scope(step.step_id):
                await step.run()
        update_current_iteration_state(config, ended_at=time.time(), status="success")
    except StepFailed as error:
        failed_step_id = step.step_id
        for step in steps:
            step.on_iteration_fail(iteration)
        update_current_iteration_state(config, ended_at=time.time(), status="failed", failed_step=failed_step_id)
        log_iteration_failure(iteration, failed_step_id, error.exception_trace)

    for step in steps:
        step.on_iteration_end(iteration)

    iteration_state = load_iteration_state(config.current_iteration_dir)
    log_run_metrics(iteration=iteration, iteration_state=iteration_state, token_usage=token_usage.take())
    log_files(config, iteration=iteration)

    archive_current_iteration(config, iteration)
    if iteration_state["status"] == "success":
        update_best_iteration_snapshot(config=config, iteration=iteration)
    commit_iteration_end(config, iteration=iteration)

    _enforce_time_deadline(config)

def prepare_iteration_workspace(config: Config, iteration: int) -> None:
    started_at = time.time()
    initialize_current_iteration_workspace(config)
    config.traces_dir(iteration).mkdir(parents=True, exist_ok=True)
    initialize_current_iteration_metadata(config, iteration=iteration)
    initialize_current_iteration_state(config, started_at=started_at)
    write_current_iteration_system_prompt(config, get_system_prompt(config))
    write_current_iteration_base_prompt(config, build_iteration_base_prompt(config, iteration))

def _enforce_time_deadline(config: Config) -> None:
    time_deadline = config.time_deadline
    if time_deadline is not None and time.time() >= time_deadline:
        print("Internal timeout reached, stopping the run.")
        raise SystemExit(0)
