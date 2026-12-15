from __future__ import annotations

from pydantic import Field

from agentomics.agents.steps.base import AgenticStepOutput
from agentomics.datasets.data_contract import ID_COLUMN_NAME, INPUT_DIR_NAME, LABEL_COLUMN_NAME, LABELS_FILE_NAME
from agentomics.utils.data_module_config import DataModuleConfig

# In the prompts of both the processor and the reviewer, so that they use the same terms and rules.
SAMPLE_TERMS = f"""A sample is one labeled example for the task, identified by a unique {ID_COLUMN_NAME}, with three \
parts (paths are relative to the work folder):
- Input data in {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/. No layout is fixed, as long as how an \
{ID_COLUMN_NAME} maps to its sample's input data is clear. Examples: a row with that {ID_COLUMN_NAME} in a CSV table; \
rows with that {ID_COLUMN_NAME} across several CSV tables; one or more files named by the {ID_COLUMN_NAME}; files \
organized in folders.
- A label in {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME}: taken from the collected data folder, or, where \
none is recorded, assigned according to the spec and the documented meaning of the data.
- A row in {DataModuleConfig.SAMPLE_METADATA_FILENAME}."""

SAMPLE_BUILDING_RULES = f"""Steps, in order (logic to follow, not literal code):
1. Read {DataModuleConfig.MANIFEST_FILENAME} and the documentation in {DataModuleConfig.FILES_DIRNAME}/. Sources may \
need different processing.
2. Resolve documented redundancy across files and sources: if two files hold the same data (one republishes the other \
or both come from the same original data), build samples from one and exclude the other. Join files that hold \
complementary information about the same samples using their identifiers.
3. Build the samples described in the spec:
   - missing all inputs, or no label can be determined -> exclude
   - missing only some input values -> keep, leaving those values empty
   - label -> take or assign as defined above; convert labels only via documented mappings or units
4. If sources measure the label on different scales or definitions:
   - a documented conversion aligns scale and meaning -> harmonize them
   - otherwise -> keep the source that gives the better dataset for the spec and exclude the others
5. Leave no two samples with identical input data (ignoring {ID_COLUMN_NAME}s and metadata; use hashing or sorting, \
not pairwise comparison). For each group of samples with identical input data:
   - identical labels -> keep one
   - different labels, classification -> exclude the whole group
   - different labels, regression -> if the values are consistent replicates, keep one with their median; if they \
disagree strongly for the label's scale, exclude the whole group
   Skip this step when the samples are distinct subjects described by measurements (such as patients in a clinical \
table): identical input data there is not a repeated sample.
6. Assign each remaining sample a unique {ID_COLUMN_NAME} and write {DataModuleConfig.SAMPLES_DIRNAME}/ and \
{DataModuleConfig.SAMPLE_METADATA_FILENAME} in the work folder. Avoid creating one folder per sample when there are \
many samples.
7. In summary, report every excluded group with its count and reason.

Checked automatically by code before review:
- {DataModuleConfig.SAMPLES_DIRNAME}/ contains only {INPUT_DIR_NAME}/ and {LABELS_FILE_NAME}.
- {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/ exists and contains at least one file.
- {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME} is a non-empty CSV with exact columns {ID_COLUMN_NAME} and \
{LABEL_COLUMN_NAME}, unique non-empty {ID_COLUMN_NAME}s, and non-empty labels: if the spec lists classes, every label \
must be one of those classes written exactly as in the spec; otherwise every label must be a finite number.
- {DataModuleConfig.SAMPLE_METADATA_FILENAME} is a CSV with a column {ID_COLUMN_NAME} holding the exact same \
{ID_COLUMN_NAME}s as {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME}, each once.
- No symlinks anywhere in the work folder.

Checked by the reviewer (along with the steps above and the {ID_COLUMN_NAME}-to-input mapping):
- Use only files from the collected data folder, and search the web only for how to read them. Do not download extra \
data or synthesize samples that are not in the collected data folder (including samples for a class that has no data): \
report what is missing in summary.
- {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/ holds no labels and nothing derived from the labels.
- {DataModuleConfig.SAMPLE_METADATA_FILENAME} holds one column for each grouping or provenance attribute that a later \
split into training and test sets may need (such as patient, protein, or experiment type), and holds no inputs and \
nothing derived from the labels.
- Do not split the samples into training and test sets."""


class DataProcessingOutput(AgenticStepOutput):
    sample_definition: str = Field(
        description=(
            f"What one sample is, and how an {ID_COLUMN_NAME} in "
            f"{DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME} maps to its input data in "
            f"{DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/"
        )
    )
    label_definition: str = Field(description=(
        "How the label of a sample was taken or assigned from the collected data folder: the file and column or "
        "measurement (or why the label was assigned from the spec), the units, any conversion, and the conditions of "
        "measurement where they differ between samples"
    ))
    metadata_columns: str = Field(description=f"What each column of {DataModuleConfig.SAMPLE_METADATA_FILENAME} other than {ID_COLUMN_NAME} holds")
    summary: str = Field(description=(
        "Which files in the collected data folder the samples come from, each excluded group with its count and "
        "reason, the count of samples whose label is a median of replicates, and what the spec asks for that the "
        "collected data folder does not provide"
    ))
