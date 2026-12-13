from __future__ import annotations

from pydantic import Field

from agentomics.agents.steps.base import AgenticStepOutput
from agentomics.datasets.data_contract import ID_COLUMN_NAME, INPUT_DIR_NAME, LABELS_FILE_NAME
from agentomics.utils.data_module_config import DataModuleConfig

# In the prompts of both the processor and the reviewer, so that they use the same terms.
SAMPLE_TERMS = f"""An observation is one measured case in the collected files: a row of a table, or a file \
together with its label. A sample is one observation stored under a unique {ID_COLUMN_NAME}: its inputs in \
{DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/, its label in {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME} \
and its row in {DataModuleConfig.SAMPLE_METADATA_FILENAME}."""


class DataProcessingOutput(AgenticStepOutput):
    sample_definition: str = Field(description=f"What one sample is, and how an {ID_COLUMN_NAME} in the labels finds the inputs of its sample")
    label_definition: str = Field(description=(
        "How the label of a sample was derived from the collected files: the file, the column or measurement, "
        "the units, any conversion, and the conditions of measurement where they differ between samples"
    ))
    metadata_columns: str = Field(description=f"What each column of {DataModuleConfig.SAMPLE_METADATA_FILENAME} other than {ID_COLUMN_NAME} holds")
    summary: str = Field(description=(
        "Which collected files the samples come from, each group of observations that was left out with its number "
        "and the reason, and what the spec asks for that the collected files do not provide"
    ))
