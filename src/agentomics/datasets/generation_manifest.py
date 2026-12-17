"""Read Agentomics request, reference, and prediction manifests."""

import json
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self, TypeVar

REQUESTS_FILE_NAME = "requests.jsonl"
REFERENCES_FILE_NAME = "references.jsonl"
PREDICTIONS_FILE_NAME = "predictions.jsonl"
DEFAULT_OUTPUT_FORMAT = "inline"
OUTPUT_FORMATS = ("inline", "file", "either")


def parse_output_format(metadata: dict) -> str:
    output_format = metadata.get("output_format", DEFAULT_OUTPUT_FORMAT)
    if not isinstance(output_format, str) or output_format not in OUTPUT_FORMATS:
        raise ValueError("task_metadata.output_format must be inline, file, or either")
    return output_format


@dataclass(frozen=True, kw_only=True)
class Payload:
    value: object = None
    path: Path | None = None

    def to_dict(self) -> dict:
        return {"value": self.value} if self.path is None else {"path": self.path.as_posix()}

    def resolved(self, directory: Path) -> Self:
        return self if self.path is None else replace(self, path=(directory / self.path).resolve())


@dataclass(frozen=True)
class ManifestRecord(Payload):
    id: str
    request_id: str


@dataclass(frozen=True)
class GenerationRequest:
    id: str
    input: Payload | None = None
    condition: Payload | None = None
    output_count: int | None = None

    def resolved(self, directory: Path) -> Self:
        return replace(
            self,
            input=self.input.resolved(directory) if self.input else None,
            condition=self.condition.resolved(directory) if self.condition else None,
        )


def output_count(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("output_count must be a positive integer")
    return value


def _required_string(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _local_file(record: dict, manifest: Path) -> Path:
    root = manifest.parent.resolve()
    path = Path(_required_string(record, "path"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"path must stay within the manifest directory: {path}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"path must name a file within the manifest directory: {path}")
    if resolved == manifest.resolve():
        raise ValueError("path cannot point to its own manifest")
    return path


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _parse_finite_float(raw: str) -> float:
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"non-finite float {raw}")
    return value


def _parse_unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _check_fields(raw: dict, fields: set[str]) -> None:
    if not isinstance(raw, dict):
        raise ValueError("expected a JSON object")
    extra = raw.keys() - fields
    if extra:
        raise ValueError(f"unexpected fields: {', '.join(sorted(extra))}")


def _parse_payload(raw: dict, manifest: Path) -> Payload:
    _check_fields(raw, {"value", "path"})
    if len(raw) != 1:
        raise ValueError("expected exactly one of value or path")
    if "path" in raw:
        return Payload(path=_local_file(raw, manifest))
    return Payload(value=raw["value"])


def _parse_request(raw: dict, manifest: Path) -> GenerationRequest:
    _check_fields(raw, {"id", "input", "condition", "output_count"})
    return GenerationRequest(
        id=_required_string(raw, "id"),
        input=_parse_payload(raw["input"], manifest) if "input" in raw else None,
        condition=_parse_payload(raw["condition"], manifest) if "condition" in raw else None,
        output_count=output_count(raw["output_count"]) if "output_count" in raw else None,
    )


def _parse_record(raw: dict, manifest: Path) -> ManifestRecord:
    _check_fields(raw, {"id", "request_id", "value", "path"})
    payload = _parse_payload({key: raw[key] for key in ("value", "path") if key in raw}, manifest)
    return ManifestRecord(
        id=_required_string(raw, "id"),
        request_id=_required_string(raw, "request_id"),
        value=payload.value,
        path=payload.path,
    )


_Record = TypeVar("_Record", GenerationRequest, ManifestRecord)


def _read_records(path: Path, parse: Callable[[dict, Path], _Record]) -> dict[str, _Record]:
    records = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                raw = json.loads(
                    line,
                    parse_constant=_reject_constant,
                    parse_float=_parse_finite_float,
                    object_pairs_hook=_parse_unique_object,
                )
                record = parse(raw, path)
                if record.id in records:
                    raise ValueError(f"duplicate id {record.id!r}")
                records[record.id] = record
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    return records


def read_requests(path: Path) -> dict[str, GenerationRequest]:
    """Read a nonempty request manifest keyed by request ID."""
    records = _read_records(path, _parse_request)
    if not records:
        raise ValueError(f"{path}: at least one request is required")
    return records


def read_manifest(path: Path) -> dict[str, ManifestRecord]:
    """Read references or predictions keyed by sample ID."""
    return _read_records(path, _parse_record)


def write_manifest(path: Path, records: Iterable[GenerationRequest | ManifestRecord]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            row = {"id": record.id}
            if isinstance(record, GenerationRequest):
                if record.input is not None:
                    row["input"] = record.input.to_dict()
                if record.condition is not None:
                    row["condition"] = record.condition.to_dict()
                if record.output_count is not None:
                    row["output_count"] = record.output_count
            else:
                row.update(request_id=record.request_id, **record.to_dict())
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def validate_request_links(
    requests: dict[str, GenerationRequest], samples: dict[str, ManifestRecord],
) -> None:
    for sample in samples.values():
        if sample.request_id not in requests:
            raise ValueError(f"sample {sample.id!r} refers to unknown request {sample.request_id!r}")


def validate_output_counts(
    requests: dict[str, GenerationRequest], predictions: dict[str, ManifestRecord], default: int,
) -> None:
    default = output_count(default)
    validate_request_links(requests, predictions)
    counts = Counter(prediction.request_id for prediction in predictions.values())
    for request in requests.values():
        expected = request.output_count if request.output_count is not None else default
        actual = counts[request.id]
        if actual != expected:
            raise ValueError(f"request {request.id!r} requires {expected} outputs, found {actual}")
