import pytest

from agentomics.datasets.generation_split import (
    SplitMode,
    read_generation_split,
    read_request_selection,
    read_sample_selection,
    write_generation_split,
)
from tests.helpers import write_jsonl


@pytest.mark.parametrize(
    ("selection", "error"),
    [('["a", "b"]', None), ('["a", "a"]', "request IDs must be unique")],
)
def test_request_selection_requires_unique_ids(tmp_path, selection, error):
    split = tmp_path / "validation"
    split.mkdir()
    (split / "request_ids.json").write_text(selection, encoding="utf-8")

    if error is None:
        assert read_request_selection(split, tmp_path) == {"a", "b"}
    else:
        with pytest.raises(ValueError, match=error):
            read_request_selection(split, tmp_path)


def test_request_selection_must_be_a_file_in_the_split_folder(tmp_path):
    split = tmp_path / "validation"
    split.mkdir()
    outside_split = tmp_path / "external.json"
    outside_split.write_text('["a"]', encoding="utf-8")
    (split / "request_ids.json").symlink_to(outside_split)

    with pytest.raises(ValueError, match="Write request_ids.json directly"):
        read_request_selection(split, tmp_path)


def test_split_keeps_only_the_selected_requests_their_files_and_their_references(tmp_path):
    source = tmp_path / "train"
    write_jsonl(source / "input/requests.jsonl", [
        {"id": "a", "input": {"path": "images/a.png"}},
        {"id": "b", "input": {"path": "images/b.png"}, "condition": {"path": "style.txt"}},
    ])
    (source / "input/style.txt").write_text("ink", encoding="utf-8")
    (source / "input/images").mkdir()
    for name in ("a", "b"):
        (source / f"input/images/{name}.png").write_bytes(name.encode())
    write_jsonl(source / "references.jsonl", [
        {"id": "1", "request_id": "a", "path": "targets/a.bin"},
        {"id": "2", "request_id": "b", "path": "targets/b.bin"},
        {"id": "3", "request_id": "b", "value": [2]},
    ])
    (source / "targets").mkdir()
    for name in ("a", "b"):
        (source / f"targets/{name}.bin").write_bytes(name.encode())

    write_generation_split(read_generation_split(source), {"b"}, tmp_path / "validation")

    subset = read_generation_split(tmp_path / "validation")
    assert set(subset.requests) == {"b"}
    assert (subset.directory / "input" / subset.requests["b"].condition.path).read_text() == "ink"
    assert set(subset.references) == {"2", "3"}
    assert sorted(path.name for path in (tmp_path / "validation/input/images").iterdir()) == ["b.png"]
    assert (tmp_path / "validation/input/images/b.png").read_bytes() == b"b"
    assert sorted(path.name for path in (subset.directory / "targets").iterdir()) == ["b.bin"]
    assert (subset.directory / subset.references["2"].path).read_bytes() == b"b"


def test_reference_payload_must_stay_outside_input(tmp_path):
    write_jsonl(tmp_path / "input/requests.jsonl", [{"id": "a", "input": {"value": "input"}}])
    (tmp_path / "input/answer.bin").write_bytes(b"answer")
    write_jsonl(tmp_path / "references.jsonl", [{"id": "r", "request_id": "a", "path": "input/answer.bin"}])

    with pytest.raises(ValueError, match="reference payloads must stay outside input/"):
        read_generation_split(tmp_path)


def test_by_sample_split_selects_reference_samples_and_derives_requests(tmp_path):
    source = tmp_path / "train"
    write_jsonl(source / "input/requests.jsonl", [
        {"id": "cat", "condition": {"value": "cat"}, "output_count": 2},
        {"id": "dog", "condition": {"value": "dog"}, "output_count": 2},
    ])
    write_jsonl(source / "references.jsonl", [
        {"id": "c1", "request_id": "cat", "value": [0.0, 1.0]},
        {"id": "c2", "request_id": "cat", "value": [0.1, 0.9]},
        {"id": "d1", "request_id": "dog", "value": [5.0, 5.0]},
        {"id": "d2", "request_id": "dog", "value": [5.1, 4.9]},
    ])

    selection_dir = tmp_path / "validation"
    selection_dir.mkdir()
    (selection_dir / "sample_ids.json").write_text('["c1", "c2"]', encoding="utf-8")
    selected = read_sample_selection(selection_dir, tmp_path)
    assert selected == {"c1", "c2"}

    write_generation_split(read_generation_split(source), selected, tmp_path / "out", split_mode=SplitMode.BY_SAMPLE)
    subset = read_generation_split(tmp_path / "out")
    assert list(subset.requests) == ["cat"]
    assert list(subset.references) == ["c1", "c2"]
