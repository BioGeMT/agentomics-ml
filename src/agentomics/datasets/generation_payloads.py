"""Validate payload contents and materialize the selected records in shared files."""

import json
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from PIL import Image
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from agentomics.datasets.generation_manifest import ManifestRecord


@dataclass(frozen=True)
class FileFormat:
    read: Callable[[Path], object]
    select_records: Callable[[object, set[str]], object] | None = None
    write: Callable[[Path, object], None] | None = None
    has_dimensions: bool = False


def _read_image(path: Path, expected_format: str) -> tuple[int, int]:
    with Image.open(path) as image:
        if image.format != expected_format:
            raise ValueError(f"expected {expected_format}, found {image.format}")
        image.load()
        return image.size


def _read_json(path: Path) -> object:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _select_json_records(payload: object, keys: set[str]) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("a keyed JSON file must contain a JSON object")
    missing = keys - payload.keys()
    if missing:
        raise ValueError(f"missing record keys {sorted(missing)[:10]}")
    return {key: value for key, value in payload.items() if key in keys}


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


FILE_FORMATS = {
    "png": FileFormat(partial(_read_image, expected_format="PNG"), has_dimensions=True),
    "jpeg": FileFormat(partial(_read_image, expected_format="JPEG"), has_dimensions=True),
    "json": FileFormat(_read_json, _select_json_records, _write_json),
}


def _get_format(name: str) -> FileFormat:
    if not isinstance(name, str) or name not in FILE_FORMATS:
        raise ValueError(f"unknown payload format {name!r}; expected one of {', '.join(FILE_FORMATS)}")
    return FILE_FORMATS[name]


def _validate_schema_references(resource: Resource, resolver) -> None:
    # Each subschema resolves its references against its own $id, as a validator does.
    resolver = resolver.in_subresource(resource)
    if isinstance(resource.contents, dict):
        for keyword in ("$ref", "$dynamicRef"):
            if keyword in resource.contents:
                reference = resource.contents[keyword]
                try:
                    resolver.lookup(reference)
                except Unresolvable as error:
                    raise ValueError(f"output_schema reference {reference!r} does not resolve within the schema") from error
    for subresource in resource.subresources():
        _validate_schema_references(subresource, resolver)


def validate_output_requirements(metadata: dict) -> None:
    format_name = metadata.get("output_format")
    file_format = _get_format(format_name) if "output_format" in metadata else None
    if "output_schema" in metadata:
        if file_format is not None:
            raise ValueError("output_schema applies to inline values and cannot be combined with output_format")
        schema = metadata["output_schema"]
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as error:
            raise ValueError(f"invalid output_schema: {error.message}") from error
        resource = DRAFT202012.create_resource(schema)
        _validate_schema_references(resource, Registry().resolver_with_root(resource))
    for field in ("output_width", "output_height"):
        if field in metadata:
            if file_format is None or not file_format.has_dimensions:
                raise ValueError(f"{field} requires an image output_format")
            if type(metadata[field]) is not int or metadata[field] < 1:
                raise ValueError(f"{field} must be a positive integer")


def _record_format(record: ManifestRecord) -> str | None:
    return record.format or ("json" if record.record_key is not None else None)


def validate_payloads(records: Iterable[ManifestRecord], root: Path, metadata: dict | None = None) -> None:
    metadata = metadata or {}
    expected_format = metadata.get("output_format")
    schema = metadata.get("output_schema")
    # Resolve local schema references without retrieving external schemas.
    validator = Draft202012Validator(schema, registry=Registry()) if schema is not None else None
    files = defaultdict(list)
    payload_modes = defaultdict(set)
    for record in records:
        if record.path is None:
            if expected_format is not None:
                raise ValueError(f"sample {record.id!r} requires a file in {expected_format} format")
            if validator is not None:
                try:
                    validator.validate(record.value)
                except ValidationError as error:
                    raise ValueError(f"sample {record.id!r} violates output_schema: {error.message}") from error
        else:
            if validator is not None:
                raise ValueError(f"sample {record.id!r} must be inline to satisfy output_schema")
            if expected_format and record.format and expected_format != record.format:
                raise ValueError(f"sample {record.id!r} declares {record.format}, expected {expected_format}")
            path = root / record.path
            format_name = expected_format or _record_format(record)
            files[path, format_name].append(record)
            payload_modes[path.resolve()].add((record.record_key is not None, format_name))

    for path, modes in payload_modes.items():
        if len(modes) > 1 and any(keyed for keyed, _ in modes):
            raise ValueError(f"{path}: shared payload must use one format and record keys for all its samples")

    for (path, format_name), samples in files.items():
        if format_name is None:
            continue
        try:
            file_format = _get_format(format_name)
            payload = file_format.read(path)
            keys = {sample.record_key for sample in samples if sample.record_key is not None}
            if keys:
                if file_format.select_records is None:
                    raise ValueError(f"{format_name} does not support record keys")
                file_format.select_records(payload, keys)
            if file_format.has_dimensions:
                width, height = payload
                if width != metadata.get("output_width", width) or height != metadata.get("output_height", height):
                    raise ValueError(f"dimensions {width}x{height} do not meet task_metadata requirements")
        except (ValueError, OSError) as error:
            raise ValueError(f"{path}: invalid {format_name} payload: {error}") from error


def copy_payloads(records: list[ManifestRecord], source: Path, destination: Path) -> None:
    by_path = defaultdict(list)
    for record in records:
        if record.path is not None:
            by_path[record.path].append(record)

    for path, samples in by_path.items():
        target = destination / path
        target.parent.mkdir(parents=True, exist_ok=True)
        keys = {sample.record_key for sample in samples}
        if keys == {None}:
            shutil.copy2(source / path, target)
            continue
        formats = {_record_format(sample) for sample in samples}
        if None in keys or len(formats) != 1:
            raise ValueError(f"{path}: cannot subset a mixture of whole-file and keyed or differently formatted records")
        file_format = _get_format(formats.pop())
        if file_format.select_records is None or file_format.write is None:
            raise ValueError(f"{path}: its format does not support subsetting a shared payload")
        subset = file_format.select_records(file_format.read(source / path), keys)
        file_format.write(target, subset)
