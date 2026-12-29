from pathlib import Path

import pytest

from agentomics.runtime.read_write_utils import (
    does_file_contain_iteration_pattern,
    does_file_contain_string,
)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ('p = "/workspace/run/iteration_0/model.py"\n', True),
        ('p = f"{base}/iteration_2/weights.pt"\n', True),
        ('a = "hello"\n# iteration_0\nb = "world"\n', False),
        ('"""Adapted from iteration_0."""\nx = 1\n', False),
        ('name = "my_iteration_0_score"\n', False),
    ],
)
def test_does_file_contain_iteration_pattern(tmp_path: Path, code: str, expected: bool):
    script = tmp_path / "script.py"
    script.write_text(code, encoding="utf-8")
    assert does_file_contain_iteration_pattern(script) is expected


@pytest.mark.parametrize(
    ("code", "needle", "expected"),
    [
        ('p = "/data/train/labels.csv"\n', "labels.csv", True),
        ('p = "/data/supplementary/ref.fa"\n', "supplementary/", True),
        ('p = "/splits/split_0/train/input/data.csv"\n', "/splits/split_0/train", True),
        ('p = "/splits/split_0/train_v2"\n', "/splits/split_0/train", False),
        ('a = "x"\n# /data/supplementary/ref.fa\nb = "y"\n', "supplementary/", False),
    ],
)
def test_does_file_contain_string(tmp_path: Path, code: str, needle: str, expected: bool):
    script = tmp_path / "script.py"
    script.write_text(code, encoding="utf-8")
    assert does_file_contain_string(script, needle) is expected


def test_forbidden_path_checks_raise_on_syntax_error(tmp_path: Path):
    script = tmp_path / "broken.py"
    script.write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(SyntaxError):
        does_file_contain_iteration_pattern(script)
