from __future__ import annotations

import json

from pydantic_ai.models import Model

from agentomics.agents.agent_utils import get_timestamped_trace_path
from agentomics.agents.data_module_review import DataModuleReview, run_data_module_review
from agentomics.agents.data_processing.capabilities import create_data_processing_review_capabilities
from agentomics.agents.data_processing.output import SAMPLE_TERMS, DataProcessingOutput
from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.runtime.processed_data_directory import append_data_processing_review, summarize_processed_labels
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.data_module_spec import DataModuleSpec

REVIEWER_SYSTEM_PROMPT = f"""You review the samples another agent built from collected files, for the \
machine-learning task of the spec in the user prompt. You also receive the agent's output and a summary of the \
labels. {SAMPLE_TERMS}
{DataModuleConfig.COLLECTED_DATA_DIRNAME}/ holds the collected files and {DataModuleConfig.MANIFEST_FILENAME}, which \
lists them with their sources. {DataModuleConfig.PROCESSED_DATA_DIRNAME}/{DataModuleConfig.PROCESSING_WORK_DIRNAME}/ \
holds the samples and the agent's code.
Read the agent's code, and look inside the samples and the collected files. Check that:
- The inputs and the label of each sample are the ones the spec asks for, and are what the collected files record. \
A label is converted only in a way the source documents.
- {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/ holds only the inputs the spec lists.
- An observation that lacks the values of only some of its inputs is a sample, with those values left empty.
- When the documentation says that two collected files hold the same observations, because one republishes the \
other or both come from the same original data, the samples come from one of them. Rows are not matched across \
these two files.
- When collected files from different sources measure the label on different scales or definitions, they are \
harmonized only through a documented conversion; if they cannot be harmonized, the samples come from the source \
that gives the better dataset for the spec and the other is left out.
- Each remaining observation is one sample, also when its inputs are identical to those of another and whether or \
not their labels agree.
- Each group of observations that was left out is in the agent's output, with a sound reason.
- {DataModuleConfig.SAMPLE_ANNOTATIONS_FILENAME} has one column for each identifier that a later split into training \
and test sets needs to keep samples together, and one column that gives samples with identical inputs the same \
value. It holds no inputs and nothing derived from the labels.
Accept when all of these hold. Otherwise list what to fix, each issue with the files or samples it concerns \
and what to do. Do not reject only because data are few or missing when the agent's output reports it. Do not ask \
for a split into training and test sets."""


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
