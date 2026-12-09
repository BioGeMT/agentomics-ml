"""Read Agentomics request, reference, and prediction manifests."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REQUESTS_FILE_NAME = "requests.jsonl"
REFERENCES_FILE_NAME = "references.jsonl"
PREDICTIONS_FILE_NAME = "predictions.jsonl"


@dataclass(frozen=True)
class ManifestRecord:
    id: str
    request_id: str | None = None
    value: object = None
    path: Path | None = None
    output_count: int | None = None


def output_count(value: object) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("output_count must be a positive integer")
    return value


def _required_string(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a nonempty string")
    return value


def _local_file(record: dict, root: Path) -> Path:
    path = Path(_required_string(record, "path"))
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"path must stay within the manifest directory: {path}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"path must name a file within the manifest directory: {path}")
    return path


def _reject_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _parse_record(raw: dict, root: Path, *, requests: bool, allow_file_payloads: bool) -> ManifestRecord:
    if not isinstance(raw, dict):
        raise ValueError("expected a JSON object")
    fields = {"id", "value"}
    fields.add("output_count" if requests else "request_id")
    if allow_file_payloads:
        fields.add("path")
    extra = raw.keys() - fields
    if extra:
        raise ValueError(f"unexpected fields: {', '.join(sorted(extra))}")
    if allow_file_payloads and ("value" in raw) == ("path" in raw):
        raise ValueError("expected exactly one of value or path")
    if not allow_file_payloads and "value" not in raw:
        raise ValueError("expected a value")
    return ManifestRecord(
        id=_required_string(raw, "id"),
        request_id=None if requests else _required_string(raw, "request_id"),
        value=raw.get("value"),
        path=_local_file(raw, root) if "path" in raw else None,
        output_count=output_count(raw["output_count"]) if "output_count" in raw else None,
    )


def read_manifest(
    path: Path, *, requests: bool = False, allow_file_payloads: bool = False,
) -> dict[str, ManifestRecord]:
    """Read records by ID. Requests always allow file payloads, and other records can opt in.

    Payload paths are relative to the manifest and must name files inside its directory.
    """
    records = {}
    root = path.parent.resolve()
    allow_file_payloads = requests or allow_file_payloads
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                raw = json.loads(line, parse_constant=_reject_constant)
                record = _parse_record(raw, root, requests=requests, allow_file_payloads=allow_file_payloads)
                if record.path is not None and (root / record.path).resolve() == path.resolve():
                    raise ValueError("path cannot point to its own manifest")
                if record.id in records:
                    raise ValueError(f"duplicate id {record.id!r}")
                records[record.id] = record
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if requests and not records:
        raise ValueError(f"{path}: at least one request is required")
    return records


def write_manifest(path: Path, records: list[ManifestRecord]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            row = {"id": record.id}
            if record.path is None:
                row["value"] = record.value
            else:
                row["path"] = record.path.as_posix()
            for key in ("request_id", "output_count"):
                value = getattr(record, key)
                if value is not None:
                    row[key] = value
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def validate_request_links(
    requests: dict[str, ManifestRecord], samples: dict[str, ManifestRecord],
) -> None:
    for sample in samples.values():
        if sample.request_id not in requests:
            raise ValueError(f"sample {sample.id!r} refers to unknown request {sample.request_id!r}")


def validate_output_counts(
    requests: dict[str, ManifestRecord], predictions: dict[str, ManifestRecord], default: int,
) -> None:
    default = output_count(default)
    validate_request_links(requests, predictions)
    counts = Counter(prediction.request_id for prediction in predictions.values())
    for request in requests.values():
        expected = request.output_count if request.output_count is not None else default
        actual = counts[request.id]
        if actual != expected:
            raise ValueError(f"request {request.id!r} requires {expected} outputs, found {actual}")
