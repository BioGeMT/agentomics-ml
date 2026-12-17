import json
from pathlib import Path

import pytest

from agentomics.datasets.generation_manifest import (
    ManifestRecord,
    read_manifest,
    read_requests,
    validate_output_counts,
    write_manifest,
)
from tests.helpers import write_jsonl

REQUESTS = [{"id": "a", "output_count": 2}, {"id": "b"}]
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
    requests = read_requests(tmp_path / "requests.jsonl")
    records = read_manifest(tmp_path / "predictions.jsonl")

    if error is None:
        validate_output_counts(requests, records, 1)
    else:
        with pytest.raises(ValueError, match=error):
            validate_output_counts(requests, records, 1)


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ([], "at least one request is required"),
        ([{"id": "a"}, {"id": "a"}], r"requests\.jsonl:2: duplicate id"),
        ([{"id": "a", "value": "hello"}], "unexpected fields: value"),
        ([{"id": "a", "path": "a.png"}], "unexpected fields: path"),
        ([{"id": "a", "input": None}], "expected a JSON object"),
        ([{"id": "a", "condition": {}}], "exactly one of value or path"),
        ([{"id": "a", "input": {"value": None, "path": "a.png"}}], "exactly one of value or path"),
        ([{"id": "a", "condition": {"path": "missing.png"}}], "path must name a file"),
        ([{"id": "a", "input": {"path": "../outside.png"}}], "path must stay within"),
        ([{"id": "a", "condition": {"path": "requests.jsonl"}}], "cannot point to its own manifest"),
    ],
)
def test_invalid_requests_are_rejected(tmp_path, rows, error):
    (tmp_path / "outside.png").write_bytes(b"png")
    input_dir = tmp_path / "input"
    write_jsonl(input_dir / "requests.jsonl", rows)

    with pytest.raises(ValueError, match=error):
        read_requests(input_dir / "requests.jsonl")


def test_request_manifest_round_trips_optional_inputs_and_conditions(tmp_path):
    rows = [
        {"id": "a", "output_count": 3},
        {"id": "b", "input": {"value": None}},
        {"id": "c", "condition": {"value": {"class": "cat"}}},
        {"id": "d", "input": {"path": "a.png"}, "condition": {"value": "ink"}},
    ]
    (tmp_path / "a.png").write_bytes(b"png")
    manifest = tmp_path / "requests.jsonl"
    write_jsonl(manifest, rows)
    requests = read_requests(manifest)
    assert requests["d"].input.path == Path("a.png")

    write_manifest(manifest, requests.values())
    assert [json.loads(line) for line in manifest.read_text().splitlines()] == rows


def test_manifest_rejects_duplicate_json_keys_and_overflow_floats(tmp_path):
    dup_manifest = tmp_path / "dup.jsonl"
    dup_manifest.write_text('{"id": "r", "request_id": "a", "value": {"k": 1, "k": 2}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_manifest(dup_manifest)

    overflow_manifest = tmp_path / "overflow.jsonl"
    overflow_manifest.write_text('{"id": "r", "request_id": "a", "value": 1e999}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite float"):
        read_manifest(overflow_manifest)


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

    assert read_manifest(manifest) == {record.id: record for record in records}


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
        read_manifest(manifest)


def test_output_payload_cannot_link_outside_manifest_directory(tmp_path):
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"data")
    manifest = tmp_path / "output" / "predictions.jsonl"
    write_jsonl(manifest, [{"id": "p", "request_id": "a", "path": "sample.bin"}])
    (manifest.parent / "sample.bin").symlink_to(outside)

    with pytest.raises(ValueError, match="path must name a file within the manifest directory"):
        read_manifest(manifest)
