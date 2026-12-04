from __future__ import annotations

import ast
from typing import Annotated

from pydantic import AfterValidator, Field

from agentomics.agents.steps.base import AgentomicsAgenticStep, AgenticStepOutput


ARCHITECTURE_FAMILIES = (
    "linear", "decision_tree", "random_forest", "gradient_boosted_trees", "svm",
    "nearest_neighbors", "naive_bayes", "gaussian_process",
    "mlp", "cnn", "rnn", "transformer", "state_space", "gnn", "other",
)
ARCHITECTURE_COMPOSITIONS = ("ensemble", "hybrid")
ARCHITECTURE_NOTATION = (
    "Write the architecture as a family or a composition. "
    f"A family is one name from this list: {', '.join(ARCHITECTURE_FAMILIES)}. Use 'other' for a family not in the list. "
    "A composition is ensemble(member, member, ...) or hybrid(member, member, ...) with at least 2 members. "
    "Each member is a family or a composition. "
    "Use ensemble when the members are trained separately and their predictions are combined. "
    "Use hybrid when the members are parts of one model that is trained as a whole. "
    "A random forest or gradient boosted trees model is a family, not an ensemble. "
    "Examples: cnn; ensemble(random_forest, hybrid(cnn, transformer))"
)


# The architecture is a string, not a recursive pydantic model, because providers handle recursive
# schemas badly: Anthropic rejects them and Gemini silently truncates the nesting (tested 2026-12-04).
def validate_and_normalize_architecture(text: str) -> str:
    """Validate architecture notation such as ensemble(cnn, hybrid(mlp, rnn)) and return its canonical form."""
    try:
        tree = ast.parse(text.strip().lower(), mode="eval")
    except SyntaxError as error:
        # ValueError, not ModelRetry: pydantic then adds the field name to the retry message.
        raise ValueError(f"Invalid syntax: {error.msg}") from error
    _validate_architecture_node(tree.body)
    return ast.unparse(tree)


def _validate_architecture_node(node: ast.expr) -> None:
    if isinstance(node, ast.Name) and node.id in ARCHITECTURE_FAMILIES:
        return
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ARCHITECTURE_COMPOSITIONS
            and len(node.args) >= 2 and not node.keywords):
        for member in node.args:
            _validate_architecture_node(member)
        return
    raise ValueError(f"'{ast.unparse(node)}' is not a family or a composition with at least 2 members")


# Field type: a str that pydantic validates and normalizes with validate_and_normalize_architecture.
Architecture = Annotated[str, AfterValidator(validate_and_normalize_architecture)]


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
    architecture: Architecture = Field(description=f"Planned architecture. {ARCHITECTURE_NOTATION}")

class ModelArchitectureStep(AgentomicsAgenticStep):
    step_id = "model_architecture"
    display_name = "ARCHITECTURE"
    output_type = ModelArchitectureOutput

    def step_prompt(self) -> str:
        return """Your next task: choose the model architecture and hyperparameters.
        """
