from __future__ import annotations

import json

from pydantic import Field
from pydantic_ai.models import Model

from agentomics.agents.agent_utils import get_timestamped_trace_path
from agentomics.agents.data_collection.spec import DataCollectionSpec
from agentomics.agents.data_module_review import DataModuleReview, run_data_module_review
from agentomics.agents.data_processing.capabilities import create_data_processing_review_capabilities
from agentomics.agents.steps.base import AgenticStepOutput
from agentomics.runtime.collected_data_directory import dump_manifest, load_manifest
from agentomics.runtime.processed_data_directory import append_data_processing_review, load_processed_labels
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.ml_tasks import get_task

REVIEWER_SYSTEM_PROMPT = f"""You review the samples another agent built from collected files for a machine-learning \
task. The agent has to build one set of samples whose labels all mean the same thing. You receive the spec of the \
task, the manifest of the collected files, the agent's output and a summary of the labels. \
{DataModuleConfig.COLLECTED_DATA_DIRNAME}/ holds the collected files, and \
{DataModuleConfig.PROCESSED_DATA_DIRNAME}/{DataModuleConfig.PROCESSING_WORK_DIRNAME}/ holds the samples, the sample \
annotations and the agent's code.
Read the agent's code, and look inside the samples and the collected files. Check that:
- One sample is what the spec describes, and its data hold nothing but the inputs the spec lists.
- The label of a sample is what its source records, with the meaning the spec gives it.
- All labels mean the same thing: labels recorded in ways that cannot be compared are not in the same set of \
samples. When more than one of these ways fits the spec, the kept one is the one with the most records.
- The same record does not appear twice or with two labels. Different records with the same inputs are separate \
samples, and a column of the sample annotations gives them the same value.
- Each collected file or record that is left out has a sound reason. That its label cannot be compared with the \
kept ones is a sound reason.
- The sample annotations hold the columns that tell which samples are related, and no column derived from the \
labels.
Accept when all of these hold. Otherwise list each issue concretely. Do not reject only because data are few or \
missing when the agent's output reports it. Do not ask for more than one set of samples, or for a split into \
training and test sets."""


class DataProcessingReview(DataModuleReview):
    accepted: bool = Field(description="Whether the samples, their labels and their annotations fit the spec and the collected files")
    issues: list[str] = Field(
        default=[],
        description="What to fix when the samples are not accepted, each with the files or samples it concerns and what to do",
    )


async def review_processed_data(
    config: DataModuleConfig, spec: DataCollectionSpec, reviewer_model: Model, output: AgenticStepOutput,
) -> DataProcessingReview:
    review = await run_data_module_review(
        config=config,
        reviewer_model=reviewer_model,
        review_type=DataProcessingReview,
        system_prompt=REVIEWER_SYSTEM_PROMPT,
        user_prompt=_get_reviewer_prompt(config, spec, output),
        capabilities=create_data_processing_review_capabilities(config),
        trace_path=get_timestamped_trace_path(config.processing_traces_dir, "review"),
    )
    append_data_processing_review(config, review)
    return review


def _get_reviewer_prompt(config: DataModuleConfig, spec: DataCollectionSpec, output: AgenticStepOutput) -> str:
    label_summary = get_task(spec.task_type).summarize_processed_labels(load_processed_labels(config))
    return "\n\n".join([
        f"Spec:\n{spec.model_dump_json(indent=2)}",
        f"Manifest:\n{dump_manifest(load_manifest(config))}",
        f"Agent's output:\n{output.model_dump_json(indent=2, exclude={'files_created'})}",
        f"Summary of the labels:\n{json.dumps(label_summary)}",
    ])
