from pathlib import Path

import pytest

from agentomics.datasets.generation_manifest import (
    ManifestRecord,
    read_manifest,
    validate_output_counts,
    write_manifest,
)
from tests.helpers import write_jsonl

REQUESTS = [{"id": "a", "value": None, "output_count": 2}, {"id": "b", "value": None}]
PREDICTIONS = [
    {"id": "a1", "request_id": "a", "value": {"x": 1}},
    {"id": "a2", "request_id": "a", "value": False},
    {"id": "b1", "request_id": "b", "value": "text"},
]


@pytest.mark.parametrize(
    ("predictions", "error"),
    [
        (PREDICTIONS, None),
        (PREDICTIONS[:1] + PREDICTIONS[2:], "requires 2 outputs, found 1"),
        ([PREDICTIONS[0], {**PREDICTIONS[1], "request_id": "missing"}, PREDICTIONS[2]], "unknown request 'missing'"),
    ],
)
def test_predictions_need_the_requested_output_count_for_known_requests(tmp_path, predictions, error):
    write_jsonl(tmp_path / "requests.jsonl", REQUESTS)
    write_jsonl(tmp_path / "predictions.jsonl", predictions)
    requests = read_manifest(tmp_path / "requests.jsonl", requests=True)
    records = read_manifest(tmp_path / "predictions.jsonl")

    if error is None:
        validate_output_counts(requests, records, 1)
    else:
        with pytest.raises(ValueError, match=error):
            validate_output_counts(requests, records, 1)


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ([{"id": "a", "value": "hello"}, {"id": "a", "value": "hello"}], r"requests\.jsonl:2: duplicate id"),
        ([{"id": "a", "value": "hello", "path": "images/a.png"}], "exactly one of value or path"),
        ([{"id": "a", "path": "images/missing.png"}], "path must name a file"),
        ([{"id": "a", "path": "../outside.png"}], "path must stay within"),
        ([{"id": "a", "path": "requests.jsonl"}], "cannot point to its own manifest"),
    ],
)
def test_invalid_requests_are_rejected(tmp_path, rows, error):
    (tmp_path / "outside.png").write_bytes(b"png")
    input_dir = tmp_path / "input"
    write_jsonl(input_dir / "requests.jsonl", rows)
    (input_dir / "images").mkdir()
    (input_dir / "images/a.png").write_bytes(b"png")

    with pytest.raises(ValueError, match=error):
        read_manifest(input_dir / "requests.jsonl", requests=True)


def test_non_request_file_payloads_require_opt_in(tmp_path):
    (tmp_path / "a.png").write_bytes(b"png")
    write_jsonl(tmp_path / "requests.jsonl", [{"id": "a", "path": "a.png"}])
    write_jsonl(tmp_path / "references.jsonl", [{"id": "r", "request_id": "a", "path": "a.png"}])

    assert read_manifest(tmp_path / "requests.jsonl", requests=True)["a"].path == Path("a.png")
    with pytest.raises(ValueError, match="unexpected fields: path"):
        read_manifest(tmp_path / "references.jsonl")


@pytest.mark.parametrize("filename", ["predictions.jsonl", "references.jsonl"])
def test_output_manifest_round_trips_inline_and_file_payloads(tmp_path, filename):
    payload = Path("artifacts/sample.bin")
    (tmp_path / payload).parent.mkdir()
    (tmp_path / payload).write_bytes(b"data")
    records = [
        ManifestRecord(id="inline", request_id="a", value=None),
        ManifestRecord(id="file", request_id="a", path=payload),
    ]
    manifest = tmp_path / filename
    write_manifest(manifest, records)

    assert read_manifest(manifest, allow_file_payloads=True) == {record.id: record for record in records}


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({}, "exactly one of value or path"),
        ({"value": None, "path": "sample.bin"}, "exactly one of value or path"),
        ({"path": "missing.bin"}, "path must name a file"),
        ({"path": "../outside.bin"}, "path must stay within"),
    ],
)
def test_invalid_output_payloads_are_rejected(tmp_path, payload, error):
    manifest = tmp_path / "predictions.jsonl"
    write_jsonl(manifest, [{"id": "p", "request_id": "a", **payload}])

    with pytest.raises(ValueError, match=error):
        read_manifest(manifest, allow_file_payloads=True)


def test_output_payload_cannot_link_outside_manifest_directory(tmp_path):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"data")
    manifest = tmp_path / "output" / "predictions.jsonl"
    write_jsonl(manifest, [{"id": "p", "request_id": "a", "path": "sample.bin"}])
    (manifest.parent / "sample.bin").symlink_to(outside)

    with pytest.raises(ValueError, match="path must name a file within the manifest directory"):
        read_manifest(manifest, allow_file_payloads=True)
