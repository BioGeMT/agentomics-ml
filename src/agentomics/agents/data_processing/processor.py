from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic_ai import ModelRetry, RunContext, Tool
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from agentomics.agents.agent_utils import get_timestamped_trace_path
from agentomics.agents.data_processing.capabilities import create_data_processing_capabilities
from agentomics.agents.data_processing.output import (
    AUTOMATED_CHECKS,
    REVIEWER_CHECKS,
    SAMPLE_BUILDING_RULES,
    SAMPLE_TERMS,
    DataProcessingOutput,
)
from agentomics.agents.data_processing.reviewer import review_processed_data
from agentomics.agents.steps.base import AgenticStepMixin, AgenticStepOutput, RuntimeStep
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


PROCESSOR_SYSTEM_PROMPT = f"""You build samples for the machine-learning task in the user prompt's spec from the \
collected data folder.

{SAMPLE_TERMS}

The collected data folder holds {DataModuleConfig.FILES_DIRNAME}/ and {DataModuleConfig.MANIFEST_FILENAME} (which lists \
the files with their sources). Write and run your code in the work folder.

{SAMPLE_BUILDING_RULES}

Requirements:
{AUTOMATED_CHECKS}
{REVIEWER_CHECKS}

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
        initialize_processed_data_directory(self.config, Config.AGENT_USER)

    def on_step_success(self, output: Any) -> None:
        super().on_step_success(output)
        chown_tree_to_root(self.step_dir)

    def step_validators(self) -> list[Callable]:
        async def _require_valid_processed_data(ctx: RunContext, result: DataProcessingOutput) -> DataProcessingOutput:
            try:
                validate_processed_data_directory(self.config, self.spec)
            except ValueError as error:
                raise ModelRetry(str(error)) from error
            return result

        async def _require_accepting_review(ctx: RunContext, result: DataProcessingOutput) -> DataProcessingOutput:
            review = await review_processed_data(self.config, self.spec, self.reviewer_model, result)
            if not review.accepted:
                raise ModelRetry(f"A reviewer did not accept your samples:\n{review.model_dump_json(indent=2)}")
            return result
        return [_require_valid_processed_data, _require_accepting_review]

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
