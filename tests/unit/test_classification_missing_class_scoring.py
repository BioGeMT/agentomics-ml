import math
from pathlib import Path
import textwrap

import pytest

from agentomics.runtime.evaluate_result import get_metrics


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(textwrap.dedent(text).strip() + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("present_class", [0, 1])
def test_binary_missing_class_scores_log_loss_and_returns_nan_for_undefined_ranking(
    tmp_path: Path,
    present_class: int,
):
    labels = _write_csv(
        tmp_path / "labels.csv",
        f"""
        id,numeric_label
        s1,{present_class}
        s2,{present_class}
        s3,{present_class}
        """,
    )
    predictions = _write_csv(
        tmp_path / "predictions.csv",
        f"""
        id,prediction,probability_0,probability_1
        s1,{present_class},0.8,0.2
        s2,{present_class},0.7,0.3
        s3,{present_class},0.9,0.1
        """,
    )

    metrics = get_metrics(predictions, labels, task_type="classification")

    assert metrics["ACC"] == 1.0
    assert math.isfinite(metrics["LOG_LOSS"])
    assert math.isnan(metrics["AUROC"])
    assert math.isnan(metrics["AUPRC"])


def test_multiclass_missing_class_scores_log_loss_and_returns_nan_for_undefined_ranking(
    tmp_path: Path,
):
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
    predictions = _write_csv(
        tmp_path / "predictions.csv",
        """
        id,prediction,probability_0,probability_1,probability_2
        s1,0,0.7,0.2,0.1
        s2,1,0.1,0.8,0.1
        s3,0,0.6,0.3,0.1
        s4,1,0.2,0.7,0.1
        """,
    )

    metrics = get_metrics(predictions, labels, task_type="classification")

    assert metrics["ACC"] == 1.0
    assert math.isfinite(metrics["LOG_LOSS"])
    assert math.isnan(metrics["AUROC"])
    assert math.isnan(metrics["AUPRC"])


def test_all_classes_present_still_computes_finite_ranking_and_log_loss(tmp_path: Path):
    labels = _write_csv(
        tmp_path / "labels.csv",
        """
        id,numeric_label
        s1,0
        s2,1
        s3,2
        """,
    )
    predictions = _write_csv(
        tmp_path / "predictions.csv",
        """
        id,prediction,probability_0,probability_1,probability_2
        s1,0,0.8,0.1,0.1
        s2,1,0.1,0.8,0.1
        s3,2,0.1,0.1,0.8
        """,
    )

    metrics = get_metrics(predictions, labels, task_type="classification")

    assert metrics["ACC"] == 1.0
    assert metrics["AUROC"] == 1.0
    assert metrics["AUPRC"] == 1.0
    assert math.isfinite(metrics["LOG_LOSS"])
