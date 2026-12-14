from __future__ import annotations

from pathlib import Path

from agentomics.runtime.evaluate_result import get_metrics
from agentomics.utils.ml_tasks import get_task
from agentomics.utils.ml_tasks.base import MLTask
from agentomics.runtime.conda_utils import run_python_in_environment
from agentomics.runtime.filesystem import remove_path
from agentomics.utils.exceptions import AgentScriptFailed
from agentomics.utils.text_processing_utils import collapse_repeated_lines, concise_output
from agentomics.datasets.data_contract import INPUT_DIR_NAME


def run_inference_script(
    env_path: Path,
    script_path: Path,
    input_path: Path,
    output_path: Path,
    artifacts_dir: Path,
    check: bool = False,
    capture_output: bool = True,
    environment: dict[str, str] | None = None,
):
    return run_python_in_environment(
        env_path,
        script_path,
        [
            "--input", str(input_path),
            "--output", str(output_path),
            "--artifacts-dir", str(artifacts_dir),
        ],
        capture_output=capture_output,
        check=check,
        environment=environment,
    )

def run_inference_on_split(
    split_path: Path,
    output_path: Path,
    conda_env_path: Path,
    inference_script_path: Path,
    training_artifacts_dir: Path,
    task: MLTask,
    task_metadata: dict,
):
    input_path = split_path / INPUT_DIR_NAME
    if not input_path.is_dir():
        raise FileNotFoundError(f"Split input folder not found at {input_path}")
    remove_path(output_path)
    with task.stage_prediction_output(output_path) as staged_output:
        result = run_inference_script(
            env_path=conda_env_path,
            script_path=inference_script_path,
            input_path=input_path,
            output_path=staged_output,
            artifacts_dir=training_artifacts_dir,
        )
        if result.returncode != 0:
            if staged_output != output_path and (staged_output.is_file() or staged_output.is_symlink()):
                staged_output.unlink()
            return result
        if not staged_output.is_file():
            summary = concise_output(collapse_repeated_lines(str(result)))
            raise ValueError(f"Inference doesn't produce predictions. Stderr/stdout: {summary}")
        task.validate_predictions(split_path, staged_output, task_metadata)
    return result

def compute_metrics(
    results_file: Path, split_dir: Path, task_type: str, evaluation_stage: str, task_metadata: dict,
) -> dict | None:
    """Compute metrics from inference output. Returns None if the split has no reference file."""
    if not (split_dir / get_task(task_type).reference_filename).exists():
        return None
    try:
        return get_metrics(
            results_file=results_file,
            split_dir=split_dir,
            task_type=task_type,
            task_metadata=task_metadata,
        )
    except Exception as error:
        #TODO needs a prediction-specific exception?
        raise AgentScriptFailed(f"Metrics computation failed for {evaluation_stage}.") from error
