import math
from pathlib import Path

from agentomics.runtime.evaluate_result import get_metrics
from agentomics.utils.ml_tasks import ClassificationTask


def test_missing_class_split_returns_nan_for_undefined_metrics(tmp_path: Path):
    labels = tmp_path / "labels.csv"
    preds = tmp_path / "preds.csv"
    labels.write_text("id,numeric_label\ns1,0\ns2,1\ns3,0\ns4,1\n", encoding="utf-8")
    preds.write_text(
        "id,prediction,probability_0,probability_1,probability_2\n"
        "s1,0,0.7,0.2,0.1\ns2,1,0.1,0.8,0.1\ns3,0,0.6,0.3,0.1\ns4,1,0.2,0.7,0.1\n",
        encoding="utf-8",
    )

    metrics = get_metrics(preds, labels, task_type="classification")

    assert set(metrics) == set(ClassificationTask().metrics())
    assert all(math.isfinite(value) or math.isnan(value) for value in metrics.values())
    assert any(math.isnan(value) for value in metrics.values())
    assert any(math.isfinite(value) for value in metrics.values())
