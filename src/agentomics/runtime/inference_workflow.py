from __future__ import annotations

import os
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.runtime.conda_utils import restore_iteration_environment
from agentomics.runtime.filesystem import (
    resolve_inference_paths,
    resolve_iteration_root,
    restore_host_ownership,
)
from agentomics.runtime.inference_runner import run_inference_script
from agentomics.runtime.read_write_utils import (
    iteration_output_path,
    list_iteration_directories,
    load_config_from_run_dir_and_reroot,
)
from agentomics.utils.config import Config
from agentomics.utils.ml_tasks import get_task

def _run_single_inference(arguments: Namespace) -> None:
    config = load_config_from_run_dir_and_reroot(arguments.agent_dir / Config.RUN_DIRNAME)
    task = get_task(config.task_type)
    # A stale output would pass the checks below when the script writes nothing.
    task.cleanup_prediction_output(arguments.output)
    for stale_path in (
        arguments.output.with_suffix(".metrics.json"),
        task.saved_reference_path(arguments.output),
    ):
        if stale_path is not None:
            stale_path.unlink(missing_ok=True)
    iteration_root = resolve_iteration_root(arguments.agent_dir, arguments.iteration_dir)
    inference_script = iteration_root / "model_inference" / "inference.py"
    if not inference_script.is_file():
        raise FileNotFoundError(f"inference.py not found at: {inference_script}")

    artifacts_path = (
        arguments.artifacts_dir
        if arguments.artifacts_dir is not None
        else iteration_root / "model_training" / "training_artifacts"
    )
    print(f"Using iteration directory: {arguments.iteration_dir}")

    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_root = Path(temporary_directory)
        environment_path = restore_iteration_environment(
            iteration_root,
            temporary_root / "model_env",
        )
        print(f"Using temporary model env: {environment_path}")
        input_split = arguments.input_path
        environment = os.environ.copy()
        if arguments.cpu_only:
            print("Running in CPU-only mode")
            environment["CUDA_VISIBLE_DEVICES"] = ""

        print("Running inference")
        with task.stage_prediction_output(arguments.output) as staged_output:
            run_inference_script(
                env_path=environment_path,
                script_path=inference_script,
                input_path=input_split / INPUT_DIR_NAME,
                output_path=staged_output,
                artifacts_dir=artifacts_path,
                check=True,
                capture_output=False,
                environment=environment,
            )
            if not staged_output.is_file():
                raise FileNotFoundError(
                    f"Inference completed without creating the prediction output: {arguments.output}"
                )
            task.validate_predictions(input_split, staged_output, config.task_metadata)
        print("Inference done")
        restore_host_ownership(arguments.output)
        artifacts_path = task.prediction_artifacts_path(arguments.output)
        if artifacts_path is not None and artifacts_path.exists():
            restore_host_ownership(artifacts_path)

def _run_all_iterations(arguments: Namespace) -> None:
    run_directory = arguments.agent_dir / Config.RUN_DIRNAME
    if not run_directory.is_dir():
        raise FileNotFoundError(f"--all-iterations requires {run_directory}, not found")

    iteration_directories = list_iteration_directories(run_directory)
    if not iteration_directories:
        raise FileNotFoundError(
            f"No {Config.ITERATION_DIR_PREFIX}* directories found under {run_directory}"
        )

    print(f"Evaluating {len(iteration_directories)} archived iteration(s) on {arguments.input_path}")
    config = load_config_from_run_dir_and_reroot(run_directory)
    task = get_task(config.task_type)
    iteration_outputs = [
        (iteration_directory, iteration_output_path(arguments.output, iteration_directory, task.prediction_filename))
        for iteration_directory in iteration_directories
    ]
    for _, output_path in iteration_outputs:
        task.cleanup_prediction_output(output_path)

    successful_iterations = 0
    failed_iterations = 0
    for iteration_directory, output_path in iteration_outputs:
        iteration_name = iteration_directory.name
        print(f"=== {iteration_name} ===")
        iteration_arguments = Namespace(**vars(arguments))
        iteration_arguments.iteration_dir = Path(Config.RUN_DIRNAME) / iteration_name
        iteration_arguments.output = output_path
        try:
            _run_single_inference(iteration_arguments)
            successful_iterations += 1
        except Exception as error:
            if iteration_arguments.output.exists() or iteration_arguments.output.is_symlink():
                task.cleanup_prediction_output(iteration_arguments.output)
            failed_iterations += 1
            print(f"Warning: Inference failed for {iteration_name}; continuing: {error}", file=sys.stderr)
    print(
        f"All iterations done: {successful_iterations} succeeded, {failed_iterations} failed. "
        f"Predictions written to {arguments.output.parent}/<iteration>_{task.prediction_filename}"
    )
    if successful_iterations == 0:
        raise RuntimeError("Inference failed for every archived iteration")

def run_inference_workflow(arguments: Namespace) -> None:
    if shutil.which("conda") is None:
        raise RuntimeError("Missing required command: conda")
    resolve_inference_paths(arguments)

    if arguments.all_iterations:
        _run_all_iterations(arguments)
    else:
        _run_single_inference(arguments)


def main() -> int:
    from agentomics.cli.inference import build_parser

    run_inference_workflow(build_parser().parse_args())
    return 0


if __name__ == "__main__":
    sys.exit(main())
