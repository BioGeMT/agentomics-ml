from __future__ import annotations

from pydantic import BaseModel, Field

from agentomics.agents.steps.base import AgenticStepOutput
from agentomics.datasets.data_contract import ID_COLUMN_NAME


class SampleAnnotationColumn(BaseModel):
    name: str = Field(description="The name of the column in the sample annotations")
    description: str = Field(description="What the samples that share a value in this column have in common")


class UnusedCollectedRecords(BaseModel):
    path: str = Field(description="The collected file the records are in, as the manifest records it")
    record_count: int = Field(ge=1, description="How many records of the file are not samples for this reason")
    reason: str = Field(description="Why these records are not samples")


class UnusedCollectedFile(BaseModel):
    path: str = Field(description="The path of the file as the manifest records it, or of the folder an archive was unpacked into")
    reason: str = Field(description="Why no sample comes from it")


class DataProcessingOutput(AgenticStepOutput):
    sample_definition: str = Field(description="What one sample is, and how an id in the labels finds the data of its sample")
    label_definition: str = Field(description=(
        "How the label of a sample was derived from the collected files: the file, the column or measurement, "
        "the units, and any threshold or conversion"
    ))
    annotation_columns: list[SampleAnnotationColumn] = Field(description=(
        f"Each column of the sample annotations other than {ID_COLUMN_NAME}"
    ))
    files_used: list[str] = Field(min_length=1, description=(
        "The collected files the samples come from, each as the manifest records it, "
        "or as the folder an archive was unpacked into"
    ))
    files_not_used: list[UnusedCollectedFile] = Field(description=(
        "The collected files no sample comes from. Together with files_used, they name each collected file exactly once"
    ))
    records_not_used: list[UnusedCollectedRecords] = Field(description=(
        "The records of the used files that are not samples, one item per file and reason"
    ))
    missing_data: list[str] = Field(description=(
        "Each thing the spec asks for that the collected files do not provide"
    ))
