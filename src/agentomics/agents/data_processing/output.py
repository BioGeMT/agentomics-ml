from __future__ import annotations

from pydantic import Field

from agentomics.agents.steps.base import AgenticStepOutput
from agentomics.datasets.data_contract import ID_COLUMN_NAME


class DataProcessingOutput(AgenticStepOutput):
    sample_definition: str = Field(description="What one sample is, and how an id in the labels finds the inputs of its sample")
    label_definition: str = Field(description=(
        "How the label of a sample was derived from the collected files: the file, the column or measurement, "
        "the units, and any conversion"
    ))
    annotation_columns: str = Field(description=f"What each column of the sample annotations other than {ID_COLUMN_NAME} holds")
    summary: str = Field(description=(
        "Which collected files the samples come from, each group of records that was left out with its number "
        "and the reason, and what the spec asks for that the collected files do not provide"
    ))
