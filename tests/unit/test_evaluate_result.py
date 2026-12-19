from pathlib import Path
import textwrap

import pytest

from agentomics.runtime.evaluate_result import get_metrics


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")
    return path


def test_get_metrics_accepts_extra_columns_and_thresholded_predictions(tmp_path: Path):
    labels = _write_csv(
        tmp_path / "labels.csv",
        """
        id,numeric_label
        s1,0
        s2,1
        s3,0
        s4,1
        """,
    )
    # Threshold-tuned predictions where prediction != argmax, plus a run-specific extra column.
    predictions = _write_csv(
        tmp_path / "predictions.csv",
        """
        id,prediction,probability_0,probability_1,confidence_note
        s1,0,0.7,0.3,low
        s2,1,0.6,0.4,thresholded
        s3,0,0.8,0.2,low
        s4,1,0.1,0.9,high
        """,
    )

    metrics = get_metrics(predictions, labels, task_type="classification")

    assert metrics["ACC"] == 1.0
    assert metrics["AUROC"] == 1.0


def test_get_metrics_scores_multiclass_and_regression(tmp_path: Path):
    mc_labels = _write_csv(
        tmp_path / "mc_labels.csv",
        """
        id,numeric_label
        s1,0
        s2,1
        s3,2
        """,
    )
    mc_predictions = _write_csv(
        tmp_path / "mc_predictions.csv",
        """
        id,prediction,probability_2,probability_0,probability_1
        s3,2,0.8,0.1,0.1
        s1,0,0.1,0.8,0.1
        s2,1,0.1,0.1,0.8
        """,
    )
    mc_metrics = get_metrics(mc_predictions, mc_labels, task_type="classification")
    assert mc_metrics["ACC"] == 1.0
    assert mc_metrics["AUROC"] == 1.0

    reg_labels = _write_csv(
        tmp_path / "reg_labels.csv",
        """
        id,numeric_label
        s1,1.0
        s2,2.0
        s3,3.0
        """,
    )
    reg_predictions = _write_csv(
        tmp_path / "reg_predictions.csv",
        """
        id,prediction
        s1,1.0
        s2,2.0
        s3,3.0
        """,
    )
    reg_metrics = get_metrics(reg_predictions, reg_labels, task_type="regression")
    assert reg_metrics["MAE"] == 0.0
    assert reg_metrics["RMSE"] == 0.0


@pytest.mark.parametrize(
    ("predictions_csv", "error_pattern"),
    [
        pytest.param(
            "id,prediction,probability_0,probability_1\ns1,0,0.8,0.2\ns2,1,0.2,0.8\n",
            "missing from predictions",
            id="missing-label-id",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\ns1,0,0.8,0.2\ns1,0,0.8,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            "duplicate ids",
            id="duplicate-prediction-id",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\n,0,0.8,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            "empty id",
            id="empty-prediction-id",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\n s1 ,0,0.8,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            "leading or trailing whitespace",
            id="whitespace-padded-id",
        ),
        pytest.param(
            "id,probability_0,probability_1\ns1,0.8,0.2\ns2,0.2,0.8\ns3,0.7,0.3\n",
            "missing required column",
            id="missing-prediction-column",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\ns1,0,5.0,-2.0\ns2,1,-1.0,4.0\ns3,0,3.0,-1.0\n",
            r"within \[0, 1\]",
            id="raw-logits-outside-0-1",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\ns1,0,nan,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            "finite numeric values",
            id="nan-probability",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\ns1,0,inf,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            "finite numeric values",
            id="inf-probability",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\ns1,2,0.8,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            r"0\.\.1",
            id="out-of-range-predicted-class",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_1\ns1,0.5,0.8,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            "finite integer class IDs",
            id="non-integer-predicted-class",
        ),
        pytest.param(
            "id,prediction,probability_0,probability_2\ns1,0,0.8,0.2\ns2,1,0.2,0.8\ns3,0,0.7,0.3\n",
            "contiguous class IDs",
            id="non-contiguous-probability-columns",
        ),
    ],
)
def test_get_metrics_rejects_invalid_classification_predictions(
    tmp_path: Path,
    predictions_csv: str,
    error_pattern: str,
):
    labels = _write_csv(
        tmp_path / "labels.csv",
        """
        id,numeric_label
        s1,0
        s2,1
        s3,0
        """,
    )
    predictions = _write_csv(tmp_path / "predictions.csv", predictions_csv)

    with pytest.raises(ValueError, match=error_pattern):
        get_metrics(predictions, labels, task_type="classification")


@pytest.mark.parametrize(
    ("predictions_csv", "error_pattern"),
    [
        pytest.param("id,prediction\ns1,1.0\ns2,nan\n", "finite numeric values", id="nan-regression"),
        pytest.param("id,prediction\ns1,1.0\ns2,inf\n", "finite numeric values", id="inf-regression"),
        pytest.param("id,prediction\ns1,1.0\ns2,bad\n", "finite numeric values", id="non-numeric-regression"),
    ],
)
def test_get_metrics_rejects_invalid_regression_predictions(
    tmp_path: Path,
    predictions_csv: str,
    error_pattern: str,
):
    labels = _write_csv(
        tmp_path / "labels.csv",
        """
        id,numeric_label
        s1,1.0
        s2,2.0
        """,
    )
    predictions = _write_csv(tmp_path / "predictions.csv", predictions_csv)

    with pytest.raises(ValueError, match=error_pattern):
        get_metrics(predictions, labels, task_type="regression")
