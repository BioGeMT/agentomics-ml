from __future__ import annotations

from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, model_validator
from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import Model
from pydantic_ai.settings import ModelSettings

from agentomics.agents.agent_utils import run_agent
from agentomics.utils.data_module_config import DataModuleConfig


class DataModuleReview(BaseModel):
    accepted: bool
    issues: list[str] = []

    @model_validator(mode="after")
    def _check_issues(self) -> DataModuleReview:
        if not self.accepted and not self.issues:
            raise ValueError("a review that does not accept lists at least one issue")
        return self


ReviewT = TypeVar("ReviewT", bound=DataModuleReview)


async def run_data_module_review(
    config: DataModuleConfig,
    reviewer_model: Model,
    review_type: type[ReviewT],
    system_prompt: str,
    user_prompt: str,
    capabilities: list[AbstractCapability],
    reviews_path: Path,
    trace_path: Path,
) -> ReviewT:
    """Run a reviewer agent and append its review to reviews_path."""
    reviewer = Agent(
        model=reviewer_model,
        system_prompt=system_prompt,
        capabilities=capabilities,
        model_settings=ModelSettings(temperature=config.temperature),
        output_type=review_type,
        retries={"output": config.max_validation_retries, "tools": config.max_tool_retries},
    )
    _, review = await run_agent(
        agent=reviewer, user_prompt=user_prompt, max_steps=config.max_steps, message_history=None, trace_path=trace_path,
    )
    with reviews_path.open("a", encoding="utf-8") as file:
        file.write(review.model_dump_json() + "\n")
    return review
