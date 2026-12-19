from __future__ import annotations

import json

from pydantic_ai.models import Model

from agentomics.agents.agent_utils import get_timestamped_trace_path
from agentomics.agents.data_module_review import DataModuleReview, run_data_module_review
from agentomics.agents.data_processing.capabilities import create_data_processing_review_capabilities
from agentomics.agents.data_processing.output import (
    AUTOMATED_CHECKS,
    REVIEWER_CHECKS,
    SAMPLE_BUILDING_RULES,
    SAMPLE_TERMS,
    DataProcessingOutput,
)
from agentomics.datasets.data_contract import ID_COLUMN_NAME, INPUT_DIR_NAME, LABELS_FILE_NAME
from agentomics.runtime.processed_data_directory import append_data_processing_review, summarize_processed_labels
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.data_module_spec import DataModuleSpec

REVIEWER_SYSTEM_PROMPT = f"""You review the samples another agent built from the collected data folder for the \
machine-learning task in the user prompt's spec. You also receive the agent's output and a summary of the labels.

{SAMPLE_TERMS}

{DataModuleConfig.COLLECTED_DATA_DIRNAME}/ is the collected data folder (holding {DataModuleConfig.FILES_DIRNAME}/ and \
{DataModuleConfig.MANIFEST_FILENAME}). {DataModuleConfig.PROCESSED_DATA_DIRNAME}/{DataModuleConfig.PROCESSING_WORK_DIRNAME}/ \
is the work folder (holding the samples and the agent's code).
Read the agent's code. Inspect a representative subset of {ID_COLUMN_NAME}s, covering different sources, input \
formats and labels where applicable. For each selected {ID_COLUMN_NAME}, inspect the corresponding entries in \
{DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME}, {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/, \
{DataModuleConfig.SAMPLE_METADATA_FILENAME}, and the collected data folder. Check whether the agent followed the \
steps and rules below and whether the mapping from {ID_COLUMN_NAME} to input data is clear and accurate. For each \
inspected {ID_COLUMN_NAME}, verify that its inputs and label match the collected data or follow from the spec and \
the documented meaning of the data. Do not re-check what code already validates.

{SAMPLE_BUILDING_RULES}

Already checked automatically:
{AUTOMATED_CHECKS}

What you must check (along with the steps above and the {ID_COLUMN_NAME}-to-input mapping):
{REVIEWER_CHECKS}

Accept when all of these hold and every excluded group has a sound reason. Otherwise list what to fix, each issue \
with the files or samples it concerns and what to do. Do not reject only because data are few or missing (including a \
class with no data) when the agent's output reports it. Do not ask for a split into training and test sets."""


async def review_processed_data(
    config: DataModuleConfig, spec: DataModuleSpec, reviewer_model: Model, output: DataProcessingOutput,
) -> DataModuleReview:
    review = await run_data_module_review(
        config=config,
        reviewer_model=reviewer_model,
        system_prompt=REVIEWER_SYSTEM_PROMPT,
        user_prompt=_get_reviewer_prompt(config, spec, output),
        capabilities=create_data_processing_review_capabilities(config),
        trace_path=get_timestamped_trace_path(config.processing_traces_dir, "review"),
    )
    append_data_processing_review(config, review)
    return review


def _get_reviewer_prompt(config: DataModuleConfig, spec: DataModuleSpec, output: DataProcessingOutput) -> str:
    return "\n\n".join([
        f"Spec:\n{spec.model_dump_json(indent=2)}",
        f"Agent's output:\n{output.model_dump_json(indent=2, exclude={'files_created'})}",
        f"Summary of the labels:\n{json.dumps(summarize_processed_labels(config, spec))}",
    ])
