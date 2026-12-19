import asyncio
from pathlib import Path
import subprocess
import sys
import textwrap
from unittest.mock import Mock

import pytest
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

import agentomics.agents.steps.model_training as model_training_module
from agentomics.agents.steps.model_training import ModelTrainingOutput, ModelTrainingStep
from agentomics.runtime.run_lifecycle import prepare_iteration_workspace
from agentomics.utils.config import Config
from tests.helpers import create_runtime_step, write_split_folder


def _run_with_current_python(
    _environment_path: Path,
    script_path: Path,
    arguments: list[str],
    capture_output: bool = True,
    check: bool = False,
    environment: dict[str, str] | None = None,
):
    return subprocess.run(
        [sys.executable, str(script_path), *arguments],
        capture_output=capture_output,
        cwd=script_path.parent,
        check=check,
        env=environment,
    )


def _setup_training_step(
    config: Config,
    train_code: str,
    model_relative_path: Path,
) -> tuple[ModelTrainingStep, ModelTrainingOutput, Path]:
    config.disable_training_reporting = True
    prepare_iteration_workspace(config, iteration=0)
    step = create_runtime_step(ModelTrainingStep, config, model=Mock())
    step_dir = config.current_step_dir
    step_dir.mkdir(parents=True, exist_ok=True)

    train_script = step_dir / "train.py"
    train_script.write_text(textwrap.dedent(train_code).strip() + "\n", encoding="utf-8")
    (step_dir / "local_helper.py").write_text("MARKER = 'ok'\n", encoding="utf-8")

    artifacts_dir = step_dir / "training_artifacts"
    model_file = artifacts_dir / model_relative_path
    model_file.parent.mkdir(parents=True, exist_ok=True)
    model_file.write_text("weights", encoding="utf-8")

    mini_train_dir = config.splits_dir / "split_0" / "mini_train"
    write_split_folder(mini_train_dir)

    output = ModelTrainingOutput(
        path_to_train_file=str(train_script),
        path_to_model_file=str(model_file),
        path_to_artifacts_dir=str(artifacts_dir),
        training_summary="test training",
        trained_architecture="MLP",
        unresolved_issues=None,
    )
    return step, output, mini_train_dir


def test_training_validator_accepts_nested_model_and_uses_script_directory_as_cwd(
    initialized_run_config: Config,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        model_training_module,
        "run_python_in_environment",
        _run_with_current_python,
    )
    train_code = """
    import argparse
    from pathlib import Path
    import local_helper

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--validation-data", required=True)
    parser.add_argument("--artifacts-dir", required=True)
    args = parser.parse_args()

    assert Path.cwd() == Path(__file__).resolve().parent
    assert local_helper.MARKER == "ok"
    out = Path(args.artifacts_dir) / "checkpoints" / "best.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("weights", encoding="utf-8")
    """
    step, output, mini_train_dir = _setup_training_step(
        initialized_run_config,
        train_code=train_code,
        model_relative_path=Path("checkpoints/best.pt"),
    )
    [validator] = step.step_validators()
    ctx = RunContext(deps={"mini_train_path": str(mini_train_dir)}, model=TestModel(), usage=RunUsage())

    validated = asyncio.run(validator(ctx, output))

    assert validated == output


def test_training_validator_rejects_when_nested_model_is_not_recreated(
    initialized_run_config: Config,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        model_training_module,
        "run_python_in_environment",
        _run_with_current_python,
    )
    train_code = """
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--validation-data", required=True)
    parser.add_argument("--artifacts-dir", required=True)
    args = parser.parse_args()

    # Writes top-level file instead of checkpoints/best.pt
    (Path(args.artifacts_dir) / "best.pt").write_text("weights", encoding="utf-8")
    """
    step, output, mini_train_dir = _setup_training_step(
        initialized_run_config,
        train_code=train_code,
        model_relative_path=Path("checkpoints/best.pt"),
    )
    [validator] = step.step_validators()
    ctx = RunContext(deps={"mini_train_path": str(mini_train_dir)}, model=TestModel(), usage=RunUsage())

    with pytest.raises(ModelRetry, match="checkpoints/best.pt"):
        asyncio.run(validator(ctx, output))
