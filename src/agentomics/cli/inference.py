from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from agentomics.cli.docker_utils import (
    build_development_image,
    create_parser,
    docker_environment_arguments,
    run_python_in_docker,
)

from agentomics.runtime.filesystem import resolve_inference_paths
from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.runtime.read_write_utils import (
    iteration_output_path,
    list_iteration_directories,
    load_config_from_run_dir,
)
from agentomics.utils.config import Config
from agentomics.utils.ml_tasks import get_task

_FORWARDED_VARIABLES = (
    "WANDB_API_KEY",
    "WANDB_PROJECT_NAME",
    "WANDB_ENTITY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)


def build_parser() -> argparse.ArgumentParser:
    parser = create_parser(
        "Run a trained Agentomics model on any compatible input data."
    )
    parser.add_argument(
        "--agent-dir", type=Path, required=True,
        help="Path to the agent output directory",
    )
    parser.add_argument(
        "--input", dest="input_path", type=Path, required=True,
        help="Split folder that contains input/, or a CSV file for tasks that accept one",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Prediction output path"
    )
    parser.add_argument("--label-col", help="Label column when the input is a CSV file")
    parser.add_argument(
        "--iteration-dir",
        type=Path,
        default=Path(Config.BEST_ITERATION_SNAPSHOT_DIRNAME),
        help="Iteration directory relative to --agent-dir",
    )
    artifacts_source_options = parser.add_mutually_exclusive_group()
    artifacts_source_options.add_argument(
        "--artifacts-dir", type=Path,
        help=(
            "Use these model artifacts instead of the selected iteration's original artifacts "
            "(cannot be combined with --all-iterations)"
        ),
    )
    artifacts_source_options.add_argument(
        "--all-iterations", action="store_true",
        help="Run every archived iteration",
    )
    parser.add_argument("--cpu-only", action="store_true", help="Disable GPU access")
    parser.add_argument("--wandb-prefix", help="Enable W&B logging with this prefix; valid WANDB_API_KEY, WANDB_PROJECT_NAME, and WANDB_ENTITY are also required")
    return parser

def run_inference_in_docker(
    arguments: argparse.Namespace,
    extra_docker_arguments: tuple[str, ...] = (),
    *,
    require_evaluation: bool = False,
) -> int:
    resolve_inference_paths(arguments)
    return _run_inference_with_resolved_paths(
        arguments, extra_docker_arguments, require_evaluation=require_evaluation,
    )


def _run_inference_with_resolved_paths(
    arguments: argparse.Namespace,
    extra_docker_arguments: tuple[str, ...] = (),
    *,
    require_evaluation: bool = False,
) -> int:
    config = load_config_from_run_dir(arguments.agent_dir / Config.RUN_DIRNAME)
    task = get_task(config.task_type)
    with tempfile.TemporaryDirectory() as staging_directory:
        try:
            split_dir = task.prepare_inference_split(
                arguments.input_path, Path(staging_directory), config.task_metadata, label_column=arguments.label_col,
            )
            references = split_dir / task.reference_filename
            private_paths = task.private_reference_paths(references) if references.is_file() else ()
            score = _validate_references_for_scoring(arguments, references, private_paths, require_evaluation)
        except (OSError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 1
        return_code = _run_inference_container(arguments, split_dir / INPUT_DIR_NAME, extra_docker_arguments)
        if return_code != 0 or not score:
            return return_code

        if not arguments.all_iterations:
            return _score_predictions_in_docker(arguments, split_dir, arguments.output, extra_docker_arguments)
        predictions = [
            iteration_output_path(arguments.output, iteration_directory, task.prediction_filename)
            for iteration_directory in list_iteration_directories(arguments.agent_dir / Config.RUN_DIRNAME)
        ]
        results = [
            _score_predictions_in_docker(arguments, split_dir, path, extra_docker_arguments)
            for path in predictions if path.is_file()
        ]
        return 0 if 0 in results else 1


def _validate_references_for_scoring(
    arguments: argparse.Namespace, references: Path, private_paths: tuple[Path, ...], require_evaluation: bool,
) -> bool:
    """Check that the inference container cannot read the references, and return whether there are any to score."""
    if not references.is_file():
        if require_evaluation:
            raise ValueError(f"Evaluation requires the reference file {references}")
        return False
    exposed_roots = [arguments.agent_dir, arguments.output.parent, references.parent / INPUT_DIR_NAME]
    if arguments.artifacts_dir is not None:
        exposed_roots.append(arguments.artifacts_dir)
    # The --input path holds the references too, when they come from a file that the task converted.
    for private_path in (*private_paths, arguments.input_path):
        if any(private_path.resolve().is_relative_to(root.resolve()) for root in exposed_roots):
            raise ValueError(f"Keep {private_path} outside input/, --agent-dir, --artifacts-dir and the --output folder")
    return True


def _run_inference_container(
    arguments: argparse.Namespace, input_dir: Path, extra_docker_arguments: tuple[str, ...] = (),
) -> int:
    container_input = "/inference-input"
    python_arguments = [
        "-m",
        "agentomics.runtime.inference_workflow",
        "--agent-dir",
        "/agent",
        "--input",
        container_input,
        "--output",
        f"/inference-output/{arguments.output.name}",
        "--iteration-dir",
        arguments.iteration_dir.as_posix(),  # a path inside the container
    ]
    mounts = [
        f"type=bind,src={arguments.agent_dir},dst=/agent,readonly",
        f"type=bind,src={input_dir.resolve()},dst={container_input}/{INPUT_DIR_NAME},readonly",
        f"type=bind,src={arguments.output.parent},dst=/inference-output",
    ]
    if arguments.artifacts_dir is not None:
        mounts.append(
            f"type=bind,src={arguments.artifacts_dir},dst=/inference-artifacts,readonly"
        )
        python_arguments.extend(["--artifacts-dir", "/inference-artifacts"])
    if arguments.all_iterations:
        python_arguments.append("--all-iterations")
    if arguments.cpu_only:
        python_arguments.append("--cpu-only")

    return run_python_in_docker(
        image=arguments.image,
        cpu_only=arguments.cpu_only,
        mounts=mounts,
        python_arguments=python_arguments,
        docker_arguments=docker_environment_arguments(*_FORWARDED_VARIABLES) + list(extra_docker_arguments),
        check=False,
    )


def _score_predictions_in_docker(
    arguments: argparse.Namespace, split_dir: Path, predictions: Path, extra_docker_arguments: tuple[str, ...] = (),
) -> int:
    mounts = [
        f"type=bind,src={arguments.agent_dir},dst=/agent,readonly",
        f"type=bind,src={split_dir.resolve()},dst=/evaluation-split,readonly",
        f"type=bind,src={predictions.parent},dst=/inference-output",
    ]
    python_arguments = [
        "-m", "agentomics.runtime.evaluate",
        "--agent-dir", "/agent",
        "--predictions", f"/inference-output/{predictions.name}",
        "--split", "/evaluation-split",
        "--output", f"/inference-output/{predictions.with_suffix('.metrics.json').name}",
    ]
    if arguments.wandb_prefix:
        python_arguments.extend(["--wandb-prefix", arguments.wandb_prefix])
    return run_python_in_docker(
        image=arguments.image,
        cpu_only=True,
        mounts=mounts,
        python_arguments=python_arguments,
        docker_arguments=docker_environment_arguments(*_FORWARDED_VARIABLES) + list(extra_docker_arguments),
        check=False,
    )

def main() -> int:
    arguments = build_parser().parse_args()
    resolve_inference_paths(arguments)
    if arguments.dev:
        arguments.image = build_development_image()
    return _run_inference_with_resolved_paths(arguments)

if __name__ == "__main__":
    sys.exit(main())
