from pathlib import Path

import pytest

from agentomics.runtime.read_write_utils import (
    does_file_contain_iteration_pattern,
    does_file_contain_string,
)


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        pytest.param('p = "/workspace/run/iteration_0/model.py"\n', True, id="absolute-iteration-path"),
        pytest.param('p = "iteration_12/weights.pt"\n', True, id="relative-iteration-path"),
        pytest.param('p = "iteration_3"\n', True, id="bare-iteration-segment"),
        pytest.param('p = f"{base}/iteration_0/model.py"\n', True, id="fstring-iteration-path"),
        pytest.param('# copied from /workspace/run/iteration_0/model.py\nx = 1\n', False, id="comment-ignored"),
        pytest.param('a = "hello"\n# iteration_0\nb = "world"\n', False, id="bridging-comment-ignored"),
        pytest.param('"""Model adapted from iteration_0."""\nx = 1\n', False, id="module-docstring-ignored"),
        pytest.param('def f():\n    """Notes on iteration_0."""\n    return 1\n', False, id="func-docstring-ignored"),
        pytest.param('name = "my_iteration_0_score"\n', False, id="non-segment-substring-ignored"),
        pytest.param('name = "iteration_count"\n', False, id="non-numeric-suffix-ignored"),
    ],
)
def test_does_file_contain_iteration_pattern(tmp_path: Path, code: str, expected: bool):
    script = tmp_path / "script.py"
    script.write_text(code, encoding="utf-8")

    assert does_file_contain_iteration_pattern(script) is expected


@pytest.mark.parametrize(
    ("code", "search_string", "expected"),
    [
        pytest.param('p = "/data/train/labels.csv"\n', "labels.csv", True, id="absolute-labels-path"),
        pytest.param('p = "labels.csv"\n', "labels.csv", True, id="relative-labels-path"),
        pytest.param('p = "pred_labels.csv"\n', "labels.csv", False, id="prefixed-labels-ignored"),
        pytest.param('p = "/data/supplementary/ref.fa"\n', "supplementary/", True, id="absolute-supplementary-path"),
        pytest.param('p = "supplementary"\n', "supplementary/", True, id="bare-supplementary-segment"),
        pytest.param('p = "use_supplementary_features"\n', "supplementary/", False, id="supplementary-substring-ignored"),
        pytest.param(
            'p = "/workspace/run/splits/split_0/train/input/data.csv"\n',
            "/workspace/run/splits/split_0/train",
            True,
            id="absolute-split-path-nested",
        ),
        pytest.param(
            'p = "/workspace/run/splits/split_0/train_v2"\n',
            "/workspace/run/splits/split_0/train",
            False,
            id="split-prefix-mismatch-ignored",
        ),
        pytest.param(
            'a = "start"\n# /data/supplementary/ref.fa\nb = "end"\n',
            "supplementary/",
            False,
            id="comment-between-strings-ignored",
        ),
        pytest.param(
            '"""Never read labels.csv here."""\nx = "ok"\n',
            "labels.csv",
            False,
            id="docstring-ignored",
        ),
    ],
)
def test_does_file_contain_string(tmp_path: Path, code: str, search_string: str, expected: bool):
    script = tmp_path / "script.py"
    script.write_text(code, encoding="utf-8")

    assert does_file_contain_string(script, search_string) is expected


def test_forbidden_path_checks_raise_syntax_error_on_invalid_python(tmp_path: Path):
    script = tmp_path / "broken.py"
    script.write_text("def broken(:\n", encoding="utf-8")

    with pytest.raises(SyntaxError):
        does_file_contain_iteration_pattern(script)
    with pytest.raises(SyntaxError):
        does_file_contain_string(script, "labels.csv")
