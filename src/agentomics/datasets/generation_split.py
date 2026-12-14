"""Read and materialize request-based dataset splits."""

import json
import shutil
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.datasets.generation_manifest import (
    REFERENCES_FILE_NAME,
    REQUESTS_FILE_NAME,
    GenerationRequest,
    ManifestRecord,
    Payload,
    read_manifest,
    read_requests,
    validate_request_links,
    write_manifest,
)
from agentomics.runtime.filesystem import remove_path

_REQUEST_SELECTION = "request_ids.json"


def request_selection_instructions(train_split_path: Path) -> str:
    request_manifest = train_split_path / INPUT_DIR_NAME / REQUESTS_FILE_NAME
    return (
        f"For each new split, write {_REQUEST_SELECTION} in its folder as a nonempty JSON array "
        f"of unique request IDs from {request_manifest}. "
        "Agentomics writes the final manifests."
    )


def read_request_selection(split_path: Path, step_dir: Path) -> set[str]:
    """Read the IDs submitted by the split agent from a direct child of the step directory."""
    selection = split_path / _REQUEST_SELECTION
    step_dir = step_dir.resolve()
    if split_path.is_symlink() or split_path.parent.resolve() != step_dir or selection.is_symlink():
        raise ValueError(f"Write {selection.name} directly in {step_dir}/{split_path.name}/")
    ids = json.loads(selection.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids):
        raise ValueError(f"{selection}: expected a nonempty JSON array of request IDs")
    unique_ids = set(ids)
    if len(ids) != len(unique_ids):
        raise ValueError(f"{selection}: request IDs must be unique")
    return unique_ids


@dataclass(frozen=True)
class GenerationSplit:
    directory: Path
    requests: dict[str, GenerationRequest]
    references: dict[str, ManifestRecord]


def read_generation_requests(input_dir: Path) -> dict[str, GenerationRequest]:
    path = input_dir / REQUESTS_FILE_NAME
    if not path.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError(f"{path}: request manifest must stay inside input/")
    return read_requests(path)


def read_generation_split(directory: Path) -> GenerationSplit:
    input_dir = directory / INPUT_DIR_NAME
    if input_dir.is_symlink():
        raise ValueError(f"{input_dir}: generation input must be a directory within its split")
    requests = read_generation_requests(input_dir)
    references_path = directory / REFERENCES_FILE_NAME
    if references_path.is_symlink():
        raise ValueError(f"{references_path}: reference manifest must be a regular file")
    if not references_path.is_file():
        raise ValueError(f"{references_path}: required reference manifest is missing or is not a file")
    references = read_generation_references(references_path)
    validate_request_links(requests, references)
    return GenerationSplit(directory, requests, references)


def read_generation_references(path: Path) -> dict[str, ManifestRecord]:
    references = read_manifest(path, allow_file_payloads=True)
    input_dir = path.parent / INPUT_DIR_NAME
    for record in references.values():
        if record.path is not None and (
            record.path.is_relative_to(INPUT_DIR_NAME)
            or (path.parent / record.path).resolve().is_relative_to(input_dir.resolve())
        ):
            raise ValueError(f"{path}: reference payloads must stay outside input/: {record.path}")
    return references


def _copy_payloads(records: Iterable[Payload], source: Path, destination: Path) -> None:
    for path in {record.path for record in records if record.path is not None}:
        (destination / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / path, destination / path)


def write_generation_split(source: GenerationSplit, request_ids: set[str], destination: Path) -> None:
    """Write only the requested records, the files they point to, and their references."""
    if not request_ids or request_ids - source.requests.keys():
        raise ValueError(f"{destination}: select a nonempty subset of the original request IDs")
    input_dir = destination / INPUT_DIR_NAME
    input_dir.mkdir(parents=True)
    requests = [record for record in source.requests.values() if record.id in request_ids]
    payloads = (item for request in requests for item in (request.input, request.condition) if item is not None)
    _copy_payloads(payloads, source.directory / INPUT_DIR_NAME, input_dir)
    write_manifest(input_dir / REQUESTS_FILE_NAME, requests)
    references = [record for record in source.references.values() if record.request_id in request_ids]
    _copy_payloads(references, source.directory, destination)
    write_manifest(destination / REFERENCES_FILE_NAME, references)


def replace_with_generation_splits(selections: dict[Path, tuple[GenerationSplit, set[str]]], staging_parent: Path) -> None:
    """Write each destination split from its source and request IDs, then move all of them into place."""
    with tempfile.TemporaryDirectory(dir=staging_parent) as temporary_dir:
        staging = Path(temporary_dir)
        for destination, (source, request_ids) in selections.items():
            write_generation_split(source, request_ids, staging / destination.name)
        for destination in selections:
            remove_path(destination)
            (staging / destination.name).rename(destination)
