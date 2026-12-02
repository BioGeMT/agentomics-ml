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
        ([{"id": "a", "path": "sample.json"}], "unexpected fields: path"),
    ],
)
def test_requests_with_duplicate_ids_or_file_payloads_are_rejected(tmp_path, rows, error):
    write_jsonl(tmp_path / "requests.jsonl", rows)

    with pytest.raises(ValueError, match=error):
        read_manifest(tmp_path / "requests.jsonl", requests=True)
