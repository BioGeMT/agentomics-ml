from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath

from agentomics.utils.versioning import get_version


DEFAULT_IMAGE = f"biogemt/agentomics:{get_version()}"
DEVELOPMENT_IMAGE = "agentomics:dev"
CONTAINER_PYTHON = "/opt/conda/envs/agentomics-env/bin/python"
PUBLIC_DATASET_ENTRY_NAMES = (
    "train", "train.csv", "validation", "validation.csv", "supplementary", "metadata.json", "dataset_description.md",
)

PROXY_ENV_VAR_NAMES = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY"
)


def resolve_proxy_env_vars() -> dict[str, str]:
    """Resolve proxy variables from the environment and .env file."""

    env_vars: dict[str, str] = {}
    env_file_values: dict[str, str] = {}
    env_file = Path.cwd() / ".env"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                name, value = line.split("=", 1)
                env_file_values[name.strip()] = value.strip()

    for upper_name in PROXY_ENV_VAR_NAMES:
        lower_name = upper_name.lower()
        value = (
            os.environ.get(upper_name)
            or os.environ.get(lower_name)
            or env_file_values.get(upper_name)
            or env_file_values.get(lower_name)
        )
        if value:
            env_vars[upper_name] = value
            env_vars[lower_name] = value
    return env_vars


def build_public_dataset_entry_mounts(dataset_directory: Path, destination: PurePosixPath) -> list[str]:
    """Expose dataset entries available to modeling without mounting held-out splits."""
    mounts = []
    for entry_name in PUBLIC_DATASET_ENTRY_NAMES:
        entry = dataset_directory / entry_name
        if not entry.exists():
            continue
        if entry.is_symlink():
            raise ValueError(f"Dataset entries may not be symlinks: {entry}")
        mounts.append(f"type=bind,src={entry.resolve()},dst={destination / entry_name},readonly")
    return mounts

def _proxy_build_arguments() -> list[str]:
    arguments: list[str] = []
    for name, value in resolve_proxy_env_vars().items():
        arguments.extend(["--build-arg", f"{name}={value}"])
    return arguments

def create_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        allow_abbrev=False,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    image_source = parser.add_mutually_exclusive_group()
    image_source.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help="Docker image used for the worker",
    )
    image_source.add_argument(
        "--dev",
        action="store_true",
        help=f"Build and use {DEVELOPMENT_IMAGE} from the current repository",
    )
    return parser

def build_development_image() -> str:
    try:
        return _build_development_image()
    except RuntimeError as error:
        # These errors are user mistakes, so print only the message, without a traceback.
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)

def _build_development_image() -> str:
    if shutil.which("docker") is None:
        raise RuntimeError("Missing required command: docker")

    repository_root = Path.cwd()
    required_paths = (
        repository_root / "Dockerfile",
        repository_root / "pyproject.toml",
        repository_root / "src" / "agentomics",
    )
    if not all(path.exists() for path in required_paths):
        raise RuntimeError("Development mode must be run from the Agentomics repository root")

    print(f"Building development image {DEVELOPMENT_IMAGE}...", flush=True)
    result = subprocess.run(
        [
            "docker",
            "build",
            *_proxy_build_arguments(),
            "--build-arg",
            "REPOSITORY_SOURCE=.",
            "-t",
            DEVELOPMENT_IMAGE,
            ".",
        ]
    )
    if result.returncode != 0:
        raise RuntimeError("Failed to build the Agentomics development image")
    return DEVELOPMENT_IMAGE

def docker_environment_arguments(*variable_names: str) -> list[str]:
    docker_arguments: list[str] = []
    env_file = Path.cwd() / ".env"
    if env_file.is_file():
        docker_arguments.extend(["--env-file", str(env_file.resolve())])
    for variable_name in variable_names:
        if variable_name in os.environ:
            docker_arguments.extend(["-e", variable_name])
    return docker_arguments

def _without_console_window() -> dict:
    """On Windows, when agentomics-run has no console (the desktop app starts it in the background), docker would
    open a console window of its own and print there. This keeps docker windowless and printing to our output."""
    if sys.platform != "win32" or ctypes.windll.kernel32.GetConsoleWindow():
        return {}
    return {"creationflags": subprocess.CREATE_NO_WINDOW, "stdout": sys.stdout, "stderr": sys.stderr}

def validate_docker_gpu_access(image: str) -> None:
    if shutil.which("docker") is None:
        raise RuntimeError("Missing required command: docker")

    result = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--gpus",
            "all",
            "--entrypoint",
            "/bin/true",
            image,
        ],
        capture_output=True,
        text=True,
        creationflags=_without_console_window().get("creationflags", 0),
    )
    if result.returncode != 0:
        raise RuntimeError(
            "GPU is enabled by default, but Docker could not allocate a GPU. "
            "Use --cpu-only to run without GPU access."
        )

def run_python_in_docker(
    image: str,
    cpu_only: bool,
    mounts: list[str],
    python_arguments: list[str],
    docker_arguments: list[str] | None = None,
    check: bool = True,
) -> int:
    if shutil.which("docker") is None:
        raise RuntimeError("Missing required command: docker")

    command = ["docker", "run", "--rm"]
    if docker_arguments:
        command.extend(docker_arguments)
    if not cpu_only:
        command.extend(["--gpus", "all"])
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        command.extend(
            [
                "-e",
                f"HOST_UID={os.getuid()}",
                "-e",
                f"HOST_GID={os.getgid()}",
            ]
        )
    command.extend(["-e", "PYTHONPATH=/repository/src"])
    for mount in mounts:
        command.extend(["--mount", mount])
    command.extend(["--entrypoint", CONTAINER_PYTHON, image])
    command.extend(python_arguments)
    return subprocess.run(command, check=check, **_without_console_window()).returncode
