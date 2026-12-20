import math

import pandas as pd
import pytest

from agentomics.utils.ml_tasks import ClassificationTask


@pytest.mark.parametrize(
    ("labels", "predictions", "expected"),
    [
        pytest.param(
            pd.DataFrame({"id": ["s1", "s2", "s3"], "numeric_label": [0, 1, 2]}),
            pd.DataFrame({
                "id": ["s1", "s2", "s3"],
                "prediction": [0, 1, 2],
                "probability_0": [0.8, 0.1, 0.1],
                "probability_1": [0.1, 0.8, 0.1],
                "probability_2": [0.1, 0.1, 0.8],
            }),
            {
                "ACC": 1.0,
                "AUPRC": 1.0,
                "AUROC": 1.0,
                "F1": 1.0,
                "LOG_LOSS": -math.log(0.8),
                "MCC": 1.0,
            },
            id="all-classes-present",
        ),
        pytest.param(
            pd.DataFrame({"id": ["s1", "s2", "s3", "s4"], "numeric_label": [0, 1, 0, 1]}),
            pd.DataFrame({
                "id": ["s1", "s2", "s3", "s4"],
                "prediction": [0, 1, 0, 1],
                "probability_0": [0.7, 0.1, 0.6, 0.2],
                "probability_1": [0.2, 0.8, 0.3, 0.7],
                "probability_2": [0.1, 0.1, 0.1, 0.1],
            }),
            {
                "ACC": 1.0,
                "AUPRC": float("nan"),
                "AUROC": float("nan"),
                "F1": 1.0,
                "LOG_LOSS": float("nan"),
                "MCC": 1.0,
            },
            id="multiclass-missing-class",
        ),
        pytest.param(
            pd.DataFrame({"id": ["s1", "s2", "s3"], "numeric_label": [0, 0, 0]}),
            pd.DataFrame({
                "id": ["s1", "s2", "s3"],
                "prediction": [0, 0, 0],
                "probability_0": [0.8, 0.7, 0.9],
                "probability_1": [0.2, 0.3, 0.1],
            }),
            {
                "ACC": 1.0,
                "AUPRC": 0.0,
                "AUROC": float("nan"),
                "F1": 1.0,
                "LOG_LOSS": float("nan"),
                "MCC": 0.0,
            },
            id="binary-single-class",
        ),
    ],
)
def test_classification_score_returns_expected_values_and_nan_on_missing_classes(
    labels: pd.DataFrame,
    predictions: pd.DataFrame,
    expected: dict[str, float],
):
    metrics = ClassificationTask().score(labels, predictions)

    assert set(metrics) == set(expected)
    for name, expected_value in expected.items():
        if math.isnan(expected_value):
            assert math.isnan(metrics[name]), name
        else:
            assert metrics[name] == pytest.approx(expected_value), name
