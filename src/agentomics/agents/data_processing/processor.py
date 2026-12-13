from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from pydantic_ai import ModelRetry, RunContext, Tool
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from agentomics.agents.agent_utils import get_timestamped_trace_path
from agentomics.agents.data_processing.capabilities import create_data_processing_capabilities
from agentomics.agents.data_processing.output import SAMPLE_TERMS, DataProcessingOutput
from agentomics.agents.data_processing.reviewer import review_processed_data
from agentomics.agents.steps.base import AgenticStepMixin, AgenticStepOutput, RuntimeStep
from agentomics.datasets.data_contract import ID_COLUMN_NAME, INPUT_DIR_NAME, LABEL_COLUMN_NAME, LABELS_FILE_NAME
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


PROCESSOR_SYSTEM_PROMPT = f"""You build the samples for the machine-learning task of the spec in the user prompt, \
from collected files. {SAMPLE_TERMS}
The collected data folder holds the files as their sources publish them, in {DataModuleConfig.FILES_DIRNAME}/, and \
{DataModuleConfig.MANIFEST_FILENAME} lists them with their sources. You can read the collected data folder and \
cannot change it. Write and run your code in the work folder.
1. Read the collected files and their documentation. Join the files that hold the inputs with the files that hold \
the label, by the identifiers of the source.
2. Keep each observation that has the inputs and the label the spec asks for. An observation that lacks the values \
of only some of its inputs stays a sample, with those values left empty. Convert a label only in a way the source \
documents: class codes to the classes of the spec, or units.
3. When the documentation says that two collected files hold the same observations, because one republishes the \
other or both come from the same original data, build the samples from one of them and leave the other out. Do not \
match rows across these two files.
4. When collected files from different sources measure the label on different scales or definitions, harmonize them \
when a documented conversion puts them on the same scale and meaning. When they cannot be harmonized, build the \
samples from the source that gives the better dataset for the spec and leave the other out.
5. Each remaining observation is one sample, also when its inputs are identical to those of another and whether or \
not their labels agree.
6. Report each group of observations you left out, with its number and the reason.
Write into the work folder:
- {DataModuleConfig.SAMPLES_DIRNAME}/{INPUT_DIR_NAME}/ holds only the inputs the spec lists. Store tabular inputs \
as one CSV file with a column {ID_COLUMN_NAME}. Store inputs that are one file per sample in one subfolder, each \
file named by its {ID_COLUMN_NAME}.
- {DataModuleConfig.SAMPLES_DIRNAME}/{LABELS_FILE_NAME} has the columns {ID_COLUMN_NAME} and {LABEL_COLUMN_NAME}, \
and one row per sample. If the spec lists classes, the labels are those classes, written as the spec writes them. \
Otherwise the labels are numbers.
- {DataModuleConfig.SAMPLE_ANNOTATIONS_FILENAME} has a column {ID_COLUMN_NAME}, one row per sample, and one column \
for each identifier that a later split into training and test sets needs to keep samples together, such as the \
patient or the protein of a sample. One of its columns gives samples with identical inputs the same value. It holds \
no inputs and nothing derived from the labels.
Use only the collected files, and search the web only for how to read them. Do not split the samples into training \
and test sets. Do not make up what the collected files lack: report it.
When you are done, give your output."""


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
        # The agent's code runs as the agent user, which owns its work folder and can only read the rest of the workspace.
        chown_tree_to_root(self.config.workspace_dir)
        initialize_processed_data_directory(self.config, Config.AGENT_USER)

    def step_validators(self) -> list[Callable]:
        async def _require_valid_processed_data(ctx: RunContext, result: DataProcessingOutput) -> DataProcessingOutput:
            try:
                validate_processed_data_directory(self.config, self.spec)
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
            f"Work folder: {self.config.processing_work_dir}"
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
            system_prompt=PROCESSOR_SYSTEM_PROMPT,
            trace_path=get_timestamped_trace_path(self.config.processing_traces_dir, "processing"),
        )
