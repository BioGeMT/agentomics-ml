import asyncio
from pathlib import Path
import subprocess
import sys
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


def _run_local_python(_env: Path, script: Path, args: list[str], **_kwargs):
    return subprocess.run([sys.executable, str(script), *args], capture_output=True, cwd=script.parent)


@pytest.mark.parametrize(
    ("write_relpath", "should_pass"),
    [
        pytest.param("checkpoints/best.pt", True, id="nested-model-and-script-cwd"),
        pytest.param("best.pt", False, id="missing-nested-model"),
    ],
)
def test_training_validator_nested_model_and_script_cwd(
    initialized_run_config: Config,
    monkeypatch: pytest.MonkeyPatch,
    write_relpath: str,
    should_pass: bool,
):
    monkeypatch.setattr(model_training_module, "run_python_in_environment", _run_local_python)
    config = initialized_run_config
    config.disable_training_reporting = True
    prepare_iteration_workspace(config, iteration=0)
    step = create_runtime_step(ModelTrainingStep, config, model=Mock())
    step_dir = config.current_step_dir
    step_dir.mkdir(parents=True, exist_ok=True)
    train_py = step_dir / "train.py"
    train_py.write_text(
        "import argparse\nfrom pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "for f in ('--train-data', '--validation-data', '--artifacts-dir'): p.add_argument(f, required=True)\n"
        "args = p.parse_args()\n"
        "assert Path.cwd() == Path(__file__).resolve().parent\n"
        f"out = Path(args.artifacts_dir) / {write_relpath!r}\n"
        "out.parent.mkdir(parents=True, exist_ok=True)\nout.write_text('w')\n",
        encoding="utf-8",
    )
    artifacts = step_dir / "training_artifacts"
    model = artifacts / "checkpoints" / "best.pt"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_text("w", encoding="utf-8")
    mini = config.splits_dir / "split_0" / "mini_train"
    write_split_folder(mini)
    out = ModelTrainingOutput(
        path_to_train_file=str(train_py),
        path_to_model_file=str(model),
        path_to_artifacts_dir=str(artifacts),
        training_summary="test",
        trained_architecture="MLP",
        unresolved_issues=None,
    )
    [validator] = step.step_validators()
    ctx = RunContext(deps={"mini_train_path": str(mini)}, model=TestModel(), usage=RunUsage())
    if should_pass:
        assert asyncio.run(validator(ctx, out)) == out
    else:
        with pytest.raises(ModelRetry, match="checkpoints/best.pt"):
            asyncio.run(validator(ctx, out))
