import json

import pytest
from pydantic import TypeAdapter, ValidationError

from agentomics.agents.steps.model_architecture import Architecture
from agentomics.runtime.step_outputs import load_step_output, save_step_output
from agentomics.utils.config import Config


def test_architecture_accepts_four_nested_compositions_and_rejects_five():
    architecture = "cnn"
    for _ in range(4):
        architecture = {"composition": "Hybrid", "members": ["mlp", architecture]}

    adapter = TypeAdapter(Architecture)
    assert str(adapter.validate_python(architecture)) == "Hybrid(mlp, Hybrid(mlp, Hybrid(mlp, Hybrid(mlp, cnn))))"

    with pytest.raises(ValidationError, match="Nest at most 4 compositions"):
        adapter.validate_python({"composition": "Ensemble", "members": ["linear", architecture]})


def test_save_step_output_creates_missing_step_directory(config_factory):
    config = config_factory()

    save_step_output(config.current_step_dir, "data_exploration", {"summary": "complete"})

    assert config.current_step_dir.is_dir()
    assert (config.current_step_dir / Config.STEP_OUTPUT_FILENAME).is_file()


def test_save_step_output_rejects_overwriting_current_output(config_factory):
    config = config_factory()
    save_step_output(config.current_step_dir, "data_exploration", {"summary": "first"})

    with pytest.raises(FileExistsError):
        save_step_output(config.current_step_dir, "data_exploration", {"summary": "second"})


def test_load_unknown_step_output_returns_plain_payload(config_factory):
    config = config_factory()
    step_id = "custom_step"
    step_dir = config.current_iteration_dir / step_id
    step_dir.mkdir(parents=True)
    (step_dir / Config.STEP_OUTPUT_FILENAME).write_text(
        json.dumps(
            {
                "step_id": step_id,
                "model_type": "dict",
                "payload": {"custom": "data"},
            }
        ),
        encoding="utf-8",
    )

    output = load_step_output(
        config,
        step_id,
        config.current_iteration_dir,
    )

    assert output == {"custom": "data"}
