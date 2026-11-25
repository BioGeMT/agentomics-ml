"""Read and materialize request-based dataset splits."""

from dataclasses import dataclass
from pathlib import Path

from agentomics.datasets.data_contract import INPUT_DIR_NAME
from agentomics.datasets.generation_manifest import (
    REFERENCES_FILE_NAME,
    REQUESTS_FILE_NAME,
    ManifestRecord,
    read_manifest,
    validate_request_links,
    write_manifest,
)
from agentomics.datasets.generation_payloads import copy_payloads, validate_payloads


@dataclass(frozen=True)
class GenerationSplit:
    directory: Path
    requests: dict[str, ManifestRecord]
    references: dict[str, ManifestRecord] | None


def read_generation_requests(input_dir: Path) -> dict[str, ManifestRecord]:
    path = input_dir / REQUESTS_FILE_NAME
    if not path.resolve().is_relative_to(input_dir.resolve()):
        raise ValueError(f"{path}: request manifest must stay inside input/")
    requests = read_manifest(path, requests=True)
    validate_payloads(requests.values(), input_dir)
    return requests


def read_generation_split(directory: Path) -> GenerationSplit:
    input_dir = directory / INPUT_DIR_NAME
    if input_dir.is_symlink():
        raise ValueError(f"{input_dir}: generation input must be a directory within its split")
    requests = read_generation_requests(input_dir)
    references_path = directory / REFERENCES_FILE_NAME
    references = None
    if references_path.is_symlink():
        raise ValueError(f"{references_path}: reference manifest must be a regular file")
    if references_path.exists():
        references = read_manifest(references_path)
        validate_request_links(requests, references)
        for reference in references.values():
            if reference.path and (directory / reference.path).resolve().is_relative_to(input_dir.resolve()):
                raise ValueError(f"{references_path}: reference {reference.id!r} exposes its payload in input/")
        validate_payloads(references.values(), directory)
    return GenerationSplit(directory, requests, references)


def write_generation_split(source: GenerationSplit, request_ids: set[str], destination: Path) -> None:
    """Write only the requested records, including their declared reference payloads."""
    if not request_ids or request_ids - source.requests.keys():
        raise ValueError(f"{destination}: select a nonempty subset of the original request IDs")
    input_dir = destination / INPUT_DIR_NAME
    input_dir.mkdir(parents=True)
    requests = [record for record in source.requests.values() if record.id in request_ids]
    copy_payloads(requests, source.directory / INPUT_DIR_NAME, input_dir)
    write_manifest(input_dir / REQUESTS_FILE_NAME, requests)
    if source.references is not None:
        references = [record for record in source.references.values() if record.request_id in request_ids]
        copy_payloads(references, source.directory, destination)
        write_manifest(destination / REFERENCES_FILE_NAME, references)
