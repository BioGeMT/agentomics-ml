from __future__ import annotations

from pydantic import Field

from agentomics.agents.steps.base import AgenticStepOutput
from agentomics.datasets.data_contract import ID_COLUMN_NAME, INPUT_DIR_NAME, LABEL_COLUMN_NAME, LABELS_FILE_NAME
from agentomics.utils.data_module_config import DataModuleConfig

# In the prompts of both the processor and the reviewer, so that they use the same terms and rules.
SAMPLE_TERMS = f"""An observation is one measured case in the collected files: a row of a table, or a file \
together with its label. A sample is one observation stored under a unique {ID_COLUMN_NAME}: its inputs in \
{DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/, its label in {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME} \
and its row in {DataModuleConfig.SAMPLE_METADATA_FILENAME}."""

SAMPLE_BUILDING_RULES = f"""1. Read the collected files and their documentation. Join the files that hold the inputs with the files that hold \
the label, by the identifiers of the source.
2. Keep each observation that has the inputs and the label the spec asks for. An observation that lacks the values \
of only some of its inputs stays a sample, with those values left empty. Convert a label only in a way the source \
documents: class codes to the classes of the spec, or units.
3. When the documentation says that two collected files hold redundant representations of the same observations \
(because one republishes the other or both come from the same original data), build the samples from one of them and \
leave the other out; do not match rows across these two files. This applies only to redundant representations: files \
that hold complementary information about the same observations must still be joined as in step 1.
4. When collected files from different sources measure the label on different scales or definitions, harmonize them \
when a documented conversion puts them on the same scale and meaning. When they cannot be harmonized, build the \
samples from the source that gives the better dataset for the spec and leave the other out.
5. Each remaining observation is one sample, also when its inputs are identical to those of another and whether or \
not their labels agree.
6. Report each group of observations that was left out, with its number and the reason.
Outputs in the work folder:
- {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/ holds only the inputs the spec lists. Store tabular inputs \
as one CSV file with a column {ID_COLUMN_NAME}. Store inputs that are one file per sample in one subfolder, each \
file named by its {ID_COLUMN_NAME}.
- {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME} has the columns {ID_COLUMN_NAME} and {LABEL_COLUMN_NAME}, \
and one row per sample. If the spec lists classes, the labels are those classes, written as the spec writes them. \
Otherwise the labels are numbers.
- {DataModuleConfig.SAMPLE_METADATA_FILENAME} has a column {ID_COLUMN_NAME}, one row per sample, and one column \
for each identifier that a later split into training and test sets needs to keep samples together, such as the \
patient or the protein of a sample. One of its columns gives samples with identical inputs the same value. It holds \
no inputs and nothing derived from the labels."""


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
