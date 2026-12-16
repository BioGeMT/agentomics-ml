"""Read and materialize request-based and sample-based generation dataset splits."""

from enum import StrEnum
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
_SAMPLE_SELECTION = "sample_ids.json"


class SplitMode(StrEnum):
    BY_REQUEST = "by_request"
    BY_SAMPLE = "by_sample"


def parse_split_mode(task_metadata: dict) -> SplitMode:
    raw = task_metadata.get("split_mode", SplitMode.BY_REQUEST)
    if not isinstance(raw, str):
        raise ValueError("task_metadata.split_mode must be 'by_request' or 'by_sample'")
    try:
        return SplitMode(raw)
    except ValueError as error:
        raise ValueError("task_metadata.split_mode must be 'by_request' or 'by_sample'") from error


def request_selection_instructions(train_split_path: Path) -> str:
    request_manifest = train_split_path / INPUT_DIR_NAME / REQUESTS_FILE_NAME
    return (
        f"For each new split, write {_REQUEST_SELECTION} in its folder as a nonempty JSON array "
        f"of unique request IDs from {request_manifest}. "
        "Agentomics writes the final manifests."
    )


def sample_selection_instructions(train_split_path: Path) -> str:
    reference_manifest = train_split_path / REFERENCES_FILE_NAME
    return (
        f"For each new split, write {_SAMPLE_SELECTION} in its folder as a nonempty JSON array "
        f"of unique reference sample IDs from {reference_manifest}. "
        "Agentomics writes the final manifests."
    )


def _read_id_selection(split_path: Path, step_dir: Path, filename: str, label: str) -> set[str]:
    selection = split_path / filename
    step_dir = step_dir.resolve()
    if split_path.is_symlink() or split_path.parent.resolve() != step_dir or selection.is_symlink():
        raise ValueError(f"Write {selection.name} directly in {step_dir}/{split_path.name}/")
    ids = json.loads(selection.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) for item in ids):
        raise ValueError(f"{selection}: expected a nonempty JSON array of {label}")
    unique_ids = set(ids)
    if len(ids) != len(unique_ids):
        raise ValueError(f"{selection}: {label} must be unique")
    return unique_ids


def read_request_selection(split_path: Path, step_dir: Path) -> set[str]:
    """Read the request IDs submitted by the split agent from a direct child of the step directory."""
    return _read_id_selection(split_path, step_dir, _REQUEST_SELECTION, "request IDs")


def read_sample_selection(split_path: Path, step_dir: Path) -> set[str]:
    """Read the reference sample IDs submitted by the split agent from a direct child of the step directory."""
    return _read_id_selection(split_path, step_dir, _SAMPLE_SELECTION, "sample IDs")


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
    references = read_manifest(path)
    input_dir = path.parent / INPUT_DIR_NAME
    for record in references.values():
        if record.path is not None and (
            record.path.is_relative_to(INPUT_DIR_NAME)
            or (path.parent / record.path).resolve().is_relative_to(input_dir.resolve())
        ):
            raise ValueError(f"{path}: reference payloads must stay outside input/: {record.path}")
    return references


def select_generation_subset(
    source: GenerationSplit, selected_ids: set[str], *, split_mode: SplitMode = SplitMode.BY_REQUEST,
) -> GenerationSplit:
    """Return an in-memory subset of `source` preserving manifest order."""
    if split_mode is SplitMode.BY_REQUEST:
        if not selected_ids or selected_ids - source.requests.keys():
            raise ValueError(f"{source.directory}: select a nonempty subset of the original request IDs")
        requests = {key: record for key, record in source.requests.items() if key in selected_ids}
        references = {key: record for key, record in source.references.items() if record.request_id in selected_ids}
        return GenerationSplit(source.directory, requests, references)

    if not selected_ids or selected_ids - source.references.keys():
        raise ValueError(f"{source.directory}: select a nonempty subset of the original reference sample IDs")
    references = {key: record for key, record in source.references.items() if key in selected_ids}
    selected_request_ids = {record.request_id for record in references.values()}
    requests = {key: record for key, record in source.requests.items() if key in selected_request_ids}
    return GenerationSplit(source.directory, requests, references)


def _copy_payloads(records: Iterable[Payload], source: Path, destination: Path) -> None:
    for path in {record.path for record in records if record.path is not None}:
        (destination / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / path, destination / path)


def _materialize_split(source: GenerationSplit, subset: GenerationSplit, destination: Path) -> None:
    input_dir = destination / INPUT_DIR_NAME
    input_dir.mkdir(parents=True)
    requests = list(subset.requests.values())
    payloads = (item for request in requests for item in (request.input, request.condition) if item is not None)
    _copy_payloads(payloads, source.directory / INPUT_DIR_NAME, input_dir)
    write_manifest(input_dir / REQUESTS_FILE_NAME, requests)
    references = list(subset.references.values())
    _copy_payloads(references, source.directory, destination)
    write_manifest(destination / REFERENCES_FILE_NAME, references)


def write_generation_split(
    source: GenerationSplit,
    selected_ids: set[str],
    destination: Path,
    *,
    split_mode: SplitMode = SplitMode.BY_REQUEST,
) -> None:
    """Write only the selected records, the files they point to, and their references."""
    subset = select_generation_subset(source, selected_ids, split_mode=split_mode)
    _materialize_split(source, subset, destination)


def replace_with_generation_splits(
    selections: dict[Path, tuple[GenerationSplit, set[str]]],
    staging_parent: Path,
    *,
    split_mode: SplitMode = SplitMode.BY_REQUEST,
) -> None:
    """Write each destination split from its source and selected IDs, then move all of them into place."""
    with tempfile.TemporaryDirectory(dir=staging_parent) as temporary_dir:
        staging = Path(temporary_dir)
        for destination, (source, selected_ids) in selections.items():
            write_generation_split(source, selected_ids, staging / destination.name, split_mode=split_mode)
        for destination in selections:
            remove_path(destination)
            (staging / destination.name).rename(destination)
