from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from agentomics.runtime.filesystem import get_file_hash, remove_empty_directories, remove_path, write_atomically
from agentomics.utils.data_module_config import DataModuleConfig


class ManifestEntry(BaseModel):
    path: str
    # The URL that was downloaded. A file unpacked from an archive has the URL of the archive.
    source_url: str
    size_bytes: int
    sha256: str
    source_archive: str | None = None


_MANIFEST_ADAPTER = TypeAdapter(list[ManifestEntry])


def initialize_collected_data_directory(config: DataModuleConfig) -> None:
    config.collected_data_dir.mkdir(parents=True, exist_ok=True)
    config.collection_traces_dir.mkdir(exist_ok=True)
    if not config.manifest_path.exists():
        _save_manifest(config, [])


def validate_collected_data_directory(config: DataModuleConfig) -> None:
    entries = load_manifest(config)
    problems = []
    for entry in entries:
        path = config.collected_data_dir / entry.path
        if not path.is_file() or path.stat().st_size != entry.size_bytes:
            problems.append(f"{entry.path} is missing or does not have the size the manifest records.")
    recorded_paths = {entry.path for entry in entries}
    for path in sorted(config.files_dir.rglob("*")):
        if path.is_file() and _get_manifest_path(config, path) not in recorded_paths:
            problems.append(f"{_get_manifest_path(config, path)} is not in the manifest.")
    if problems:
        raise ValueError(f"{config.collected_data_dir} does not match its manifest:\n" + "\n".join(problems))


def dump_manifest(entries: list[ManifestEntry]) -> str:
    return _MANIFEST_ADAPTER.dump_json(entries, indent=2, exclude_none=True).decode("utf-8")


def load_manifest(config: DataModuleConfig) -> list[ManifestEntry]:
    return _MANIFEST_ADAPTER.validate_json(config.manifest_path.read_text(encoding="utf-8"))


def get_manifest_size_bytes(entries: list[ManifestEntry]) -> int:
    return sum(entry.size_bytes for entry in entries)


def validate_new_file_name(config: DataModuleConfig, name: str) -> None:
    if Path(name).name != name or name in ("", ".."):
        raise ValueError(f"'{name}' is not a plain file name")
    if (config.files_dir / name).exists():
        raise ValueError(f"{_get_manifest_path(config, config.files_dir / name)} already exists")


def create_temporary_download_directory(config: DataModuleConfig) -> tempfile.TemporaryDirectory:
    # Inside the collected data folder, so that moving a download to its place does not copy it.
    return tempfile.TemporaryDirectory(dir=config.collected_data_dir)


def move_into_collected_data_directory(
    config: DataModuleConfig, temporary_path: Path, target_name: str, source_url: str, source_archive: str | None,
) -> tuple[str, list[ManifestEntry]]:
    """Move temporary_path to files/target_name and record its files in the manifest.

    temporary_path must be inside a create_temporary_download_directory() folder, so that the move is a rename.
    """
    target = config.files_dir / target_name
    files = (
        [temporary_path] if temporary_path.is_file()
        else sorted(file for file in temporary_path.rglob("*") if file.is_file())
    )
    # The files are hashed before the move, so that an interrupted hashing leaves files/ as it was.
    new_manifests = [
        ManifestEntry(
            path=_get_manifest_path(config, target / file.relative_to(temporary_path)),
            source_url=source_url,
            size_bytes=file.stat().st_size,
            sha256=get_file_hash(file),
            source_archive=source_archive,
        )
        for file in files
    ]
    target.parent.mkdir(exist_ok=True)
    temporary_path.rename(target)
    _save_manifest(config, load_manifest(config) + new_manifests)
    return _get_manifest_path(config, target), new_manifests


def validate_paths_cover_manifest(config: DataModuleConfig, paths: list[str]) -> None:
    """Check that each path is a file or folder of the manifest, and that each file of the manifest is under exactly one path."""
    entries = load_manifest(config)
    unrecorded_paths = [path for path in paths if not _find_entries(entries, path)]
    if unrecorded_paths:
        raise ValueError(f"These paths are not in the manifest: {unrecorded_paths}")
    path_counts = Counter(entry.path for path in paths for entry in _find_entries(entries, path))
    uncovered_paths = [entry.path for entry in entries if path_counts[entry.path] == 0]
    repeated_paths = [path for path, count in path_counts.items() if count > 1]
    if uncovered_paths or repeated_paths:
        # Only the first files are listed, because an unpacked archive can hold thousands of files.
        raise ValueError(
            f"Each file of the manifest must be under exactly one path. {len(uncovered_paths)} files are under no "
            f"path, such as {uncovered_paths[:10]}, and {len(repeated_paths)} files are under more than one path, "
            f"such as {repeated_paths[:10]}."
        )


def discard_from_collected_data_directory(config: DataModuleConfig, path: str) -> list[ManifestEntry]:
    path = path.rstrip("/")
    entries = load_manifest(config)
    discarded = _find_entries(entries, path)
    if not discarded:
        raise ValueError(f"{path} is not in the manifest")
    remove_path(config.collected_data_dir / path)
    remove_empty_directories((config.collected_data_dir / path).parent, config.files_dir)
    _save_manifest(config, [entry for entry in entries if entry not in discarded])
    return discarded


def append_data_collection_review(config: DataModuleConfig, review: BaseModel) -> None:
    with config.collection_reviews_path.open("a", encoding="utf-8") as file:
        file.write(review.model_dump_json() + "\n")


def _find_entries(entries: list[ManifestEntry], path: str) -> list[ManifestEntry]:
    """Return the entry of a file, or the entries of the files in a folder."""
    path = path.rstrip("/")
    return [entry for entry in entries if entry.path == path or entry.path.startswith(f"{path}/")]


def _get_manifest_path(config: DataModuleConfig, path: Path) -> str:
    return path.relative_to(config.collected_data_dir).as_posix()


def _save_manifest(config: DataModuleConfig, entries: list[ManifestEntry]) -> None:
    with write_atomically(config.manifest_path) as temporary_path:
        temporary_path.write_text(dump_manifest(entries), encoding="utf-8")
