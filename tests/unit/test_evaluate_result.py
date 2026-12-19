from pathlib import Path

import pytest

from agentomics.runtime.evaluate_result import get_metrics


def _csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_get_metrics_accepts_extra_columns_and_thresholded_predictions(tmp_path: Path):
    labels = _csv(tmp_path / "labels.csv", "id,numeric_label\ns1,0\ns2,1\ns3,0\ns4,1\n")
    preds = _csv(
        tmp_path / "preds.csv",
        "id,prediction,probability_0,probability_1,note\n"
        "s1,0,0.7,0.3,a\ns2,1,0.6,0.4,b\ns3,0,0.8,0.2,c\ns4,1,0.1,0.9,d\n",
    )
    assert get_metrics(preds, labels, task_type="classification")["ACC"] == 1.0


@pytest.mark.parametrize(
    ("task", "labels_csv", "preds_csv"),
    [
        pytest.param("classification", "id,numeric_label\ns1,0\ns2,1\n", "id,prediction,probability_0,probability_1\ns1,0,0.8,0.2\n", id="missing-id"),
        pytest.param("classification", "id,numeric_label\ns1,0\ns2,1\n", "id,prediction,probability_0,probability_1\ns1,0,0.8,0.2\ns1,0,0.8,0.2\ns2,1,0.2,0.8\n", id="duplicate-id"),
        pytest.param("classification", "id,numeric_label\ns1,0\ns2,1\n", "id,prediction,probability_0,probability_1\n s1 ,0,0.8,0.2\ns2,1,0.2,0.8\n", id="padded-id"),
        pytest.param("classification", "id,numeric_label\ns1,0\ns2,1\n", "id,prediction,probability_0,probability_1\ns1,0,5.0,-2.0\ns2,1,-1.0,4.0\n", id="logits"),
        pytest.param("classification", "id,numeric_label\ns1,0\ns2,1\n", "id,prediction,probability_0,probability_1\ns1,0,nan,0.2\ns2,1,0.2,0.8\n", id="nan-prob"),
        pytest.param("classification", "id,numeric_label\ns1,0\ns2,1\n", "id,prediction,probability_0,probability_1\ns1,2,0.8,0.2\ns2,1,0.2,0.8\n", id="bad-class"),
        pytest.param("classification", "id,numeric_label\ns1,0\ns2,1\n", "id,prediction,probability_0,probability_2\ns1,0,0.8,0.2\ns2,1,0.2,0.8\n", id="non-contiguous-probs"),
        pytest.param("regression", "id,numeric_label\ns1,1.0\ns2,2.0\n", "id,prediction\ns1,1.0\ns2,nan\n", id="nan-regression"),
    ],
)
def test_get_metrics_rejects_invalid_predictions(tmp_path: Path, task: str, labels_csv: str, preds_csv: str):
    with pytest.raises(ValueError):
        get_metrics(_csv(tmp_path / "p.csv", preds_csv), _csv(tmp_path / "l.csv", labels_csv), task_type=task)
