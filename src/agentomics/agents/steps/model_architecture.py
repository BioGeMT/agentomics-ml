from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator
from agentomics.agents.steps.base import AgentomicsAgenticStep, AgenticStepOutput


ArchitectureFamily = Literal[
    "linear", "decision_tree", "random_forest", "gradient_boosted_trees", "svm",
    "nearest_neighbors", "naive_bayes", "gaussian_process",
    "mlp", "cnn", "rnn", "transformer", "state_space", "gnn", "other",
]
MAX_ARCHITECTURE_DEPTH = 4


class ArchitectureComposition(BaseModel):
    composition: Literal["Ensemble", "Hybrid"] = Field(
        description="Ensemble combines predictions of separately trained models; Hybrid combines architectures within one model.",
    )
    members: list[ArchitectureFamily | ArchitectureComposition] = Field(min_length=2)

    @model_validator(mode="after")
    def _limit_depth(self) -> ArchitectureComposition:
        if self._depth() > MAX_ARCHITECTURE_DEPTH:
            raise ValueError(f"Nest at most {MAX_ARCHITECTURE_DEPTH} compositions")
        return self

    def _depth(self) -> int:
        return 1 + max((member._depth() for member in self.members if isinstance(member, ArchitectureComposition)), default=0)

    def __str__(self) -> str:
        return f"{self.composition}({', '.join(map(str, self.members))})"


Architecture = ArchitectureFamily | ArchitectureComposition


class ModelArchitectureOutput(AgenticStepOutput):
    architecture_description: str = Field(
        description="""
        The machine learning model type and architecture for your task.
        """
    )
    hyperparameters: str = Field(
        description="""
        The hyperparameters you have chosen for your model.
        """
    )
    architecture: Architecture = Field(
        description="Planned architecture, with at most four nested compositions. Use a family for single models, including random_forest, and 'other' for unlisted families.",
    )

class ModelArchitectureStep(AgentomicsAgenticStep):
    step_id = "model_architecture"
    display_name = "ARCHITECTURE"
    output_type = ModelArchitectureOutput

    def step_prompt(self) -> str:
        return """Your next task: choose the model architecture and hyperparameters.
        """
