from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_ai import ModelRetry, RunContext, Tool
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from agentomics.agents.agent_utils import get_timestamped_trace_path
from agentomics.agents.data_processing.capabilities import create_data_processing_capabilities
from agentomics.agents.data_processing.reviewer import review_processed_data
from agentomics.agents.steps.base import AgenticStepMixin, AgenticStepOutput, RuntimeStep
from agentomics.datasets.data_contract import ID_COLUMN_NAME, INPUT_DIR_NAME, LABEL_COLUMN_NAME, LABELS_FILE_NAME
from agentomics.runtime.collected_data_directory import validate_paths_cover_manifest
from agentomics.runtime.filesystem import chown_tree_to_root
from agentomics.runtime.processed_data_directory import (
    initialize_processed_data_directory,
    validate_processed_data_directory,
)
from agentomics.tools.bash_tool import create_bash_tool
from agentomics.tools.replace_tool import create_replace_tool
from agentomics.tools.run_python_tool import create_run_python_tool
from agentomics.tools.write_python_tool import create_write_python_tool
from agentomics.utils.config import Config
from agentomics.utils.data_module_config import DataModuleConfig
from agentomics.utils.data_module_spec import DataModuleSpec
from agentomics.utils.ml_tasks import get_task


def _get_processor_system_prompt(task_type: str) -> str:
    return f"""You build the samples for a machine-learning task from collected files. The spec below \
describes the task.
The collected data folder holds the files as their sources publish them, in {DataModuleConfig.FILES_DIRNAME}/, and \
{DataModuleConfig.MANIFEST_FILENAME} lists them with their sources. You can read the collected data folder and \
cannot change it.
Write and run code in your working folder. First measure the collected files: what one record is, how the label is \
recorded, how many records each file gives, and which records are duplicated or contradict each other. Then build \
one set of samples from the records that fit the spec. All labels of the set must mean the same thing: when the \
collected files record the label in ways that cannot be compared, keep the records that fit the spec and can share \
one meaning, and leave out the others. When more than one of these ways fits the spec, keep the one with the most \
records, and report each of the others with its number of records.
Write the samples into your working folder:
- {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/ holds the data of the samples, with nothing but the inputs \
the spec lists. Store tabular samples as one table with a column {ID_COLUMN_NAME}. Store samples that are one file \
each in one subfolder, with the id as the file name.
- {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME} has the columns {ID_COLUMN_NAME} and {LABEL_COLUMN_NAME}, \
and one row per sample. {get_task(task_type).processed_labels_description()}
- {DataModuleConfig.SAMPLE_ANNOTATIONS_FILENAME} has a column {ID_COLUMN_NAME}, one row per sample, and every \
column that tells which samples are related. These columns are neither inputs of the samples nor derived from their \
labels. Different records with the same inputs stay separate samples, and one of these columns gives them the same \
value.
Build the samples only from the collected files. Search the web only for how to read and process them. Do not \
split the samples into training and test sets. If the collected files do not provide something the spec asks for, \
do not make it up: report it in your output.
When you are done, give your output."""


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


class DataProcessingStep(RuntimeStep, AgenticStepMixin):
    step_id = "data_processing"
    display_name = "DATA PROCESSING"
    output_type = DataProcessingOutput

    def __init__(
        self,
        config: DataModuleConfig,
        spec: DataModuleSpec,
        processor_model: Model,
        reviewer_model: Model,
    ) -> None:
        super().__init__()
        self.config = config
        self.spec = spec
        self.processor_model = processor_model
        self.reviewer_model = reviewer_model

    @property
    def step_dir(self) -> Path:
        return self.config.processed_data_dir

    def on_step_start(self) -> None:
        super().on_step_start()
        # The agent's code runs as the agent user, which owns its working folder and can only read the rest of the workspace.
        chown_tree_to_root(self.config.workspace_dir)
        initialize_processed_data_directory(self.config, Config.AGENT_USER)

    def step_validators(self) -> list[Callable]:
        async def _require_valid_processed_data(ctx: RunContext, result: DataProcessingOutput) -> DataProcessingOutput:
            try:
                validate_processed_data_directory(self.config, self.spec)
                validate_paths_cover_manifest(self.config, [*result.files_used, *(file.path for file in result.files_not_used)])
            except ValueError as error:
                raise ModelRetry(str(error)) from error
            return result
        return [_require_valid_processed_data]

    def build_validators(self) -> list[Callable]:
        async def _require_accepting_review(ctx: RunContext, result: DataProcessingOutput) -> DataProcessingOutput:
            review = await review_processed_data(self.config, self.spec, self.reviewer_model, result)
            if not review.accepted:
                raise ModelRetry(f"A reviewer did not accept your samples:\n{review.model_dump_json(indent=2)}")
            return result
        # The review runs only after the checks of the base class have passed, because it is the expensive check.
        return [*super().build_validators(), _require_accepting_review]

    def _build_user_prompt(self) -> str:
        return (
            f"Spec:\n{self.spec.model_dump_json(indent=2)}\n\n"
            f"Collected data folder: {self.config.collected_data_dir}\n"
            f"Working folder: {self.config.processing_work_dir}"
        )

    def _create_tools(self) -> list[Tool]:
        work_dir = self.config.processing_work_dir
        return [
            create_bash_tool(
                working_dir=work_dir,
                environment_path=self.config.agent_environment_path,
                agent_user=Config.AGENT_USER,
                timeout=self.config.bash_tool_timeout,
            ),
            create_write_python_tool(working_dir=work_dir),
            create_run_python_tool(
                working_dir=work_dir,
                scripts_dir=work_dir,
                environment_path=self.config.agent_environment_path,
                agent_user=Config.AGENT_USER,
                timeout=self.config.run_python_tool_timeout,
            ),
            create_replace_tool(working_dir=work_dir),
        ]

    async def _execute(self) -> AgenticStepOutput:
        return await self.run_agent_step(
            user_prompt=self._build_user_prompt(),
            model=self.processor_model,
            model_settings=ModelSettings(temperature=self.config.temperature),
            max_steps=self.config.max_steps,
            max_validation_retries=self.config.max_validation_retries,
            max_tool_retries=self.config.max_tool_retries,
            tools=self._create_tools(),
            capabilities=create_data_processing_capabilities(),
            system_prompt=_get_processor_system_prompt(self.spec.task_type),
            trace_path=get_timestamped_trace_path(self.config.processing_traces_dir, "processing"),
        )
