from __future__ import annotations

import argparse
import sys
from pathlib import Path

from agentomics.cli.docker_utils import (
    build_development_image,
    create_parser,
    docker_environment_arguments,
    run_python_in_docker,
)

from agentomics.runtime.filesystem import resolve_inference_paths
from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.runtime.read_write_utils import load_config_from_run_dir
from agentomics.utils.config import Config
from agentomics.utils.ml_tasks import get_task
from agentomics.datasets.generation_split import read_generation_requests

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
        help="Input split directory, generation input directory, or tabular CSV file",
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
    config = load_config_from_run_dir(arguments.agent_dir / Config.RUN_DIRNAME, missing_ok=True)
    task = get_task(config.task_type) if config is not None else None
    if task is not None and task.uses_request_manifests:
        return _run_generation_in_docker(
            arguments, task, config.task_metadata, extra_docker_arguments, require_evaluation=require_evaluation,
        )
    return _run_inference_container(arguments, extra_docker_arguments=extra_docker_arguments)


def _run_inference_container(
    arguments: argparse.Namespace,
    generation_input: Path | None = None,
    extra_docker_arguments: tuple[str, ...] = (),
) -> int:
    container_input = "/inference-input"
    input_mount = (
        f"src={generation_input},dst={container_input}/{INPUT_DIR_NAME}" if generation_input is not None else
        f"src={arguments.input_path},dst={container_input}"
    )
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
        f"type=bind,{input_mount},readonly",
        f"type=bind,src={arguments.output.parent},dst=/inference-output",
    ]
    if arguments.artifacts_dir is not None:
        mounts.append(
            f"type=bind,src={arguments.artifacts_dir},dst=/inference-artifacts,readonly"
        )
        python_arguments.extend(["--artifacts-dir", "/inference-artifacts"])
    if arguments.label_col:
        python_arguments.extend(["--label-col", arguments.label_col])
    if arguments.all_iterations:
        python_arguments.append("--all-iterations")
    if arguments.cpu_only:
        python_arguments.append("--cpu-only")
    if arguments.wandb_prefix and generation_input is None:
        python_arguments.extend(["--wandb-prefix", arguments.wandb_prefix])

    return run_python_in_docker(
        image=arguments.image,
        cpu_only=arguments.cpu_only,
        mounts=mounts,
        python_arguments=python_arguments,
        docker_arguments=docker_environment_arguments(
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
        ) + list(extra_docker_arguments),
        check=False,
    )


def _validate_and_resolve_generation_input(
    arguments: argparse.Namespace, task, metadata: dict, require_evaluation: bool,
) -> tuple[Path, bool]:
    """Return the request folder to mount and whether its predictions can be scored."""
    source = arguments.input_path
    input_dir = source / INPUT_DIR_NAME
    if input_dir.is_dir():
        split = task.validate_split(source, metadata, allow_missing_references=not require_evaluation)
        score = split.references is not None or not task.get_scorer(metadata).requires_references
        if split.references is not None:
            exposed_roots = [arguments.agent_dir, arguments.output.parent]
            if arguments.artifacts_dir is not None:
                exposed_roots.append(arguments.artifacts_dir)
            private_files = [source / task.reference_filename]
            private_files.extend(source / sample.path for sample in split.references.values() if sample.path is not None)
            if any(file.resolve().is_relative_to(root) for file in private_files for root in exposed_roots):
                raise ValueError("Inference mounts must keep the reference manifest and payloads outside model access")
    else:
        if require_evaluation:
            raise ValueError(f"Evaluation requires a split directory containing {INPUT_DIR_NAME}/: {source}")
        input_dir = source
        read_generation_requests(input_dir)
        score = False
    return input_dir, score


def _run_generation_in_docker(
    arguments: argparse.Namespace, task, metadata: dict, extra_docker_arguments: tuple[str, ...] = (),
    *, require_evaluation: bool = False,
) -> int:
    try:
        input_dir, score = _validate_and_resolve_generation_input(arguments, task, metadata, require_evaluation)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return_code = _run_inference_container(
        arguments, generation_input=input_dir.resolve(), extra_docker_arguments=extra_docker_arguments,
    )
    if return_code != 0 or not score:
        return return_code

    if arguments.all_iterations:
        run_dir = arguments.agent_dir / Config.RUN_DIRNAME
        predictions = [
            arguments.output.parent / f"{directory.name}_{task.prediction_filename}"
            for directory in sorted(run_dir.glob(f"{Config.ITERATION_DIR_PREFIX}*"))
            if directory.is_dir() and directory.name.removeprefix(Config.ITERATION_DIR_PREFIX).isdigit()
        ]
        predictions = [path for path in predictions if path.is_file()]
    else:
        predictions = [arguments.output]
    results = [_score_generation_in_docker(arguments, path, task.reference_filename) for path in predictions]
    return (0 if 0 in results else 1) if arguments.all_iterations else results[0]


def _score_generation_in_docker(arguments: argparse.Namespace, predictions: Path, reference_filename: str) -> int:
    mounts = [
        f"type=bind,src={arguments.agent_dir},dst=/agent,readonly",
        f"type=bind,src={arguments.input_path},dst=/evaluation-split,readonly",
        f"type=bind,src={predictions.parent},dst=/inference-output",
    ]
    python_arguments = [
        "-m", "agentomics.runtime.evaluate",
        "--agent-dir", "/agent",
        "--predictions", f"/inference-output/{predictions.name}",
        "--labels", f"/evaluation-split/{reference_filename}",
        "--output", f"/inference-output/{predictions.with_suffix('.metrics.json').name}",
    ]
    if arguments.wandb_prefix:
        python_arguments.extend(["--wandb-prefix", arguments.wandb_prefix])
    return run_python_in_docker(
        image=arguments.image,
        cpu_only=True,
        mounts=mounts,
        python_arguments=python_arguments,
        docker_arguments=docker_environment_arguments("WANDB_API_KEY", "WANDB_PROJECT_NAME", "WANDB_ENTITY"),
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
