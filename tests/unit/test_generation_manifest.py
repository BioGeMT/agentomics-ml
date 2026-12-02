from pathlib import Path

import pytest

from agentomics.datasets.generation_manifest import read_manifest, validate_output_counts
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


def test_only_requests_can_point_to_files(tmp_path):
    (tmp_path / "a.png").write_bytes(b"png")
    write_jsonl(tmp_path / "requests.jsonl", [{"id": "a", "path": "a.png"}])
    write_jsonl(tmp_path / "references.jsonl", [{"id": "r", "request_id": "a", "path": "a.png"}])

    assert read_manifest(tmp_path / "requests.jsonl", requests=True)["a"].path == Path("a.png")
    with pytest.raises(ValueError, match="unexpected fields: path"):
        read_manifest(tmp_path / "references.jsonl")
