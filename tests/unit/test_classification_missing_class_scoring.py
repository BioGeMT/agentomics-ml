import math
from pathlib import Path

import pytest

from agentomics.runtime.evaluate_result import get_metrics


@pytest.mark.parametrize(
    ("labels_csv", "preds_csv", "expect_nan_auprc"),
    [
        pytest.param(
            "id,numeric_label\ns1,0\ns2,0\ns3,0\n",
            "id,prediction,probability_0,probability_1\ns1,0,0.8,0.2\ns2,0,0.7,0.3\ns3,0,0.9,0.1\n",
            False,
            id="binary-single-class",
        ),
        pytest.param(
            "id,numeric_label\ns1,0\ns2,1\ns3,0\ns4,1\n",
            "id,prediction,probability_0,probability_1,probability_2\n"
            "s1,0,0.7,0.2,0.1\ns2,1,0.1,0.8,0.1\ns3,0,0.6,0.3,0.1\ns4,1,0.2,0.7,0.1\n",
            True,
            id="multiclass-missing-class",
        ),
    ],
)
def test_missing_class_scores_log_loss_and_handles_undefined_metrics(
    tmp_path: Path, labels_csv: str, preds_csv: str, expect_nan_auprc: bool,
):
    labels = tmp_path / "labels.csv"
    preds = tmp_path / "preds.csv"
    labels.write_text(labels_csv, encoding="utf-8")
    preds.write_text(preds_csv, encoding="utf-8")

    metrics = get_metrics(preds, labels, task_type="classification")

    assert math.isfinite(metrics["LOG_LOSS"])
    assert math.isnan(metrics["AUROC"])
    if expect_nan_auprc:
        assert math.isnan(metrics["AUPRC"])
