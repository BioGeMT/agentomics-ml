import json
import math
from pathlib import Path

import numpy as np
import pytest

from agentomics.agents.steps.validation_evaluation import ValidationEvaluationStep
from agentomics.datasets.dataset_preparation import check_dataset, prepare_dataset, prepare_test_dataset
from agentomics.runtime.evaluate_result import get_metrics
from agentomics.utils.ml_tasks import get_task, resolve_val_metric
from tests.helpers import write_jsonl

TASK = get_task("generation")


def _write_inline_distribution_dataset(
    dataset_dir: Path,
    splits: dict[str, tuple[list[dict], list[dict]]],
    task_metadata: dict,
) -> None:
    for split_name, (requests, references) in splits.items():
        write_jsonl(dataset_dir / f"{split_name}/input/requests.jsonl", requests)
        write_jsonl(dataset_dir / f"{split_name}/references.jsonl", references)
    (dataset_dir / "metadata.json").write_text(
        json.dumps({"task_type": TASK.name, "task_metadata": task_metadata}),
        encoding="utf-8",
    )


def _write_npy_vectors(directory: Path, prefix: str, vectors: np.ndarray, request_id: str) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, vector in enumerate(vectors):
        rel = Path(prefix) / f"{request_id}_{index}.npy"
        target = directory / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, vector)
        rows.append({"id": f"{request_id}-{index}", "request_id": request_id, "path": rel.as_posix()})
    return rows


def test_distribution_energy_and_mmd_match_hand_calculated_values_and_retain_negatives(tmp_path):
    split = tmp_path / "validation"
    write_jsonl(split / "input/requests.jsonl", [{"id": "u", "output_count": 2}])
    write_jsonl(split / "references.jsonl", [
        {"id": "r0", "request_id": "u", "value": [0.0]},
        {"id": "r1", "request_id": "u", "value": [2.0]},
    ])
    predictions = tmp_path / "predictions.jsonl"
    write_jsonl(predictions, [
        {"id": "p0", "request_id": "u", "value": [0.0]},
        {"id": "p1", "request_id": "u", "value": [2.0]},
    ])
    metadata = {"scorer": "distribution", "output_count": 2, "distribution_scale": 2.0, "vector_dim": 1}

    assert resolve_val_metric(TASK.name, None, metadata) == "MMD"
    scores = get_metrics(predictions, split, TASK.name, task_metadata=metadata)

    # Identical two-point samples [0, 2]: unbiased energy = 2*(1) - 2 - 2 = -2.0.
    assert scores["ENERGY_DISTANCE"] == pytest.approx(-2.0)
    # Identical two-point samples [0, 2]: for each sigma, E_xx = E_yy = exp(-4/(2*s^2)), E_xy = (1 + exp(-4/(2*s^2)))/2,
    # so MMD_u^2(sigma) = exp(-2/s^2) - 1 < 0.
    expected_mmd = sum(math.exp(-2.0 / (s * s)) - 1.0 for s in (1.0, 2.0, 4.0)) / 3.0
    assert scores["MMD"] == pytest.approx(expected_mmd)
    assert scores["MMD"] < 0.0
    assert scores["SLICED_WASSERSTEIN"] == pytest.approx(0.0)
    assert scores["UNIQUENESS"] == pytest.approx(1.0)
    # Only 2 samples: density/coverage (needs >5) and C2ST (needs >=5) must be omitted.
    assert "DENSITY" not in scores
    assert "COVERAGE" not in scores
    assert "C2ST_BALANCED_ACCURACY" not in scores


def test_distribution_detects_shift_collapse_and_swapped_conditions_and_is_deterministic(tmp_path):
    rng = np.random.default_rng(42)
    ref_a = rng.normal(loc=0.0, scale=1.0, size=(40, 4))
    ref_b = rng.normal(loc=5.0, scale=1.0, size=(30, 4))
    good_a = rng.normal(loc=0.0, scale=1.0, size=(35, 4))
    good_b = rng.normal(loc=5.0, scale=1.0, size=(35, 4))
    shifted_a = rng.normal(loc=3.0, scale=1.0, size=(35, 4))
    shifted_b = rng.normal(loc=8.0, scale=1.0, size=(35, 4))
    collapsed_a = np.zeros((35, 4))
    collapsed_b = np.full((35, 4), 5.0)

    split = tmp_path / "validation"
    write_jsonl(split / "input/requests.jsonl", [
        {"id": "a", "condition": {"value": "A"}, "output_count": 35},
        {"id": "b", "condition": {"value": "B"}, "output_count": 35},
    ])
    refs = [
        *({"id": f"ra-{i}", "request_id": "a", "value": row.tolist()} for i, row in enumerate(ref_a)),
        *({"id": f"rb-{i}", "request_id": "b", "value": row.tolist()} for i, row in enumerate(ref_b)),
    ]
    write_jsonl(split / "references.jsonl", refs)
    metadata = {"scorer": "distribution", "output_count": 35, "distribution_scale": 2.5, "vector_dim": 4}

    def score_pair(pred_a: np.ndarray, pred_b: np.ndarray, filename: str) -> dict[str, float]:
        path = tmp_path / filename
        rows = [
            *({"id": f"pa-{i}", "request_id": "a", "value": row.tolist()} for i, row in enumerate(pred_a)),
            *({"id": f"pb-{i}", "request_id": "b", "value": row.tolist()} for i, row in enumerate(pred_b)),
        ]
        write_jsonl(path, rows)
        return get_metrics(path, split, TASK.name, task_metadata=metadata)

    good = score_pair(good_a, good_b, "good.jsonl")
    good_repeat = score_pair(good_a, good_b, "good_repeat.jsonl")
    shifted = score_pair(shifted_a, shifted_b, "shifted.jsonl")
    collapsed = score_pair(collapsed_a, collapsed_b, "collapsed.jsonl")
    swapped = score_pair(good_b, good_a, "swapped.jsonl")

    assert good == good_repeat
    assert {"MMD", "ENERGY_DISTANCE", "SLICED_WASSERSTEIN", "DENSITY", "COVERAGE", "C2ST_BALANCED_ACCURACY", "UNIQUENESS"} == set(good)
    assert good["MMD"] < shifted["MMD"]
    assert good["MMD"] < collapsed["MMD"]
    assert good["MMD"] < swapped["MMD"]
    assert good["ENERGY_DISTANCE"] < shifted["ENERGY_DISTANCE"]
    assert good["ENERGY_DISTANCE"] < swapped["ENERGY_DISTANCE"]
    assert good["SLICED_WASSERSTEIN"] < shifted["SLICED_WASSERSTEIN"]
    assert collapsed["UNIQUENESS"] == pytest.approx(1.0 / 35.0)
    assert collapsed["COVERAGE"] < good["COVERAGE"]
    assert shifted["C2ST_BALANCED_ACCURACY"] > 0.85
    assert swapped["C2ST_BALANCED_ACCURACY"] > 0.90


def test_distribution_scale_calibration_prevents_validation_leakage(tmp_path):
    no_val_dir = tmp_path / "no_val"
    _write_inline_distribution_dataset(
        no_val_dir,
        {
            "train": (
                [{"id": "u", "output_count": 3}],
                [{"id": f"r{i}", "request_id": "u", "value": [float(i), 0.0]} for i in range(6)],
            ),
        },
        {"scorer": "distribution", "split_mode": "by_sample", "output_count": 3},
    )
    with pytest.raises(ValueError, match="requires an explicit positive task_metadata.distribution_scale"):
        check_dataset(no_val_dir)

    with_val_dir = tmp_path / "with_val"
    _write_inline_distribution_dataset(
        with_val_dir,
        {
            "train": (
                [{"id": "a", "condition": {"value": "A"}, "output_count": 3}, {"id": "b", "condition": {"value": "B"}, "output_count": 3}],
                [
                    {"id": "ta0", "request_id": "a", "value": [0.0, 0.0]},
                    {"id": "ta1", "request_id": "a", "value": [1.0, 0.0]},
                    {"id": "tb0", "request_id": "b", "value": [100.0, 0.0]},
                    {"id": "tb1", "request_id": "b", "value": [101.0, 0.0]},
                ],
            ),
            "validation": (
                [{"id": "a", "condition": {"value": "A"}, "output_count": 3}, {"id": "b", "condition": {"value": "B"}, "output_count": 3}],
                [
                    {"id": "va0", "request_id": "a", "value": [0.2, 0.0]},
                    {"id": "va1", "request_id": "a", "value": [0.8, 0.0]},
                    {"id": "vb0", "request_id": "b", "value": [100.2, 0.0]},
                    {"id": "vb1", "request_id": "b", "value": [100.8, 0.0]},
                ],
            ),
            "test": (
                [{"id": "a", "condition": {"value": "A"}, "output_count": 3}],
                [
                    {"id": "xa0", "request_id": "a", "value": [0.1, 0.0]},
                    {"id": "xa1", "request_id": "a", "value": [0.9, 0.0]},
                ],
            ),
        },
        {"scorer": "distribution", "split_mode": "by_sample", "output_count": 3},
    )
    prepared_train = prepare_dataset(with_val_dir, tmp_path / "prepared")
    # Within-request distances are all 1.0 even though groups A and B are 100 units apart!
    assert prepared_train["task_metadata"]["distribution_scale"] == pytest.approx(1.0)
    assert prepared_train["task_metadata"]["vector_dim"] == 2
    assert prepared_train["splits"]["train_rows"] == 4
    assert prepared_train["splits"]["validation_rows"] == 4

    prepared_test = prepare_test_dataset(
        with_val_dir,
        tmp_path / "prepared_test",
        task_type="generation",
        input_structure=prepared_train["input_structure"],
        task_metadata=prepared_train["task_metadata"],
    )
    assert prepared_test["task_metadata"]["distribution_scale"] == pytest.approx(1.0)


def test_distribution_file_backed_npy_round_trip_and_validation(tmp_path):
    dataset_dir = tmp_path / "npy_dataset"
    rng = np.random.default_rng(7)
    train_refs = _write_npy_vectors(dataset_dir / "train", "targets", rng.normal(size=(8, 3)), "u")
    val_refs = _write_npy_vectors(dataset_dir / "validation", "targets", rng.normal(size=(8, 3)), "u")
    # Make validation reference IDs distinct from train reference IDs for by_sample mode.
    for row in val_refs:
        row["id"] = f"val-{row['id']}"
    write_jsonl(dataset_dir / "train/input/requests.jsonl", [{"id": "u", "output_count": 6}])
    write_jsonl(dataset_dir / "train/references.jsonl", train_refs)
    write_jsonl(dataset_dir / "validation/input/requests.jsonl", [{"id": "u", "output_count": 6}])
    write_jsonl(dataset_dir / "validation/references.jsonl", val_refs)
    (dataset_dir / "metadata.json").write_text(
        json.dumps({
            "task_type": TASK.name,
            "task_metadata": {
                "scorer": "distribution",
                "split_mode": "by_sample",
                "output_format": "file",
                "output_count": 6,
            },
        }),
        encoding="utf-8",
    )

    prepared_dir = tmp_path / "prepared"
    prepared = prepare_dataset(dataset_dir, prepared_dir)
    task_metadata = prepared["task_metadata"]
    assert task_metadata["vector_dim"] == 3
    assert task_metadata["distribution_scale"] > 0

    pred_dir = tmp_path / "preds"
    pred_rows = _write_npy_vectors(pred_dir, "samples", rng.normal(size=(6, 3)), "u")
    pred_manifest = pred_dir / "predictions.jsonl"
    write_jsonl(pred_manifest, pred_rows)

    TASK.validate_predictions(prepared_dir / "validation", pred_manifest, task_metadata)
    scores = TASK.score_predictions(prepared_dir / "validation", pred_manifest, task_metadata)
    assert math.isfinite(scores["MMD"])
    assert math.isfinite(scores["DENSITY"])
    assert math.isfinite(scores["C2ST_BALANCED_ACCURACY"])


@pytest.mark.parametrize(
    ("bad_value", "error"),
    [
        ([True, 1.0], "vector elements must be real numbers"),
        ([], "nonempty 1D list"),
        ([[1.0, 2.0]], "vector elements must be real numbers"),
        ([1.0, 2.0, 3.0], "expected vector length 2"),
    ],
)
def test_distribution_rejects_malformed_inline_vectors(tmp_path, bad_value, error):
    split = tmp_path / "test"
    write_jsonl(split / "input/requests.jsonl", [{"id": "u", "output_count": 2}])
    preds = tmp_path / "predictions.jsonl"
    write_jsonl(preds, [
        {"id": "p0", "request_id": "u", "value": [0.0, 1.0]},
        {"id": "p1", "request_id": "u", "value": bad_value},
    ])
    metadata = {"scorer": "distribution", "output_count": 2, "vector_dim": 2, "distribution_scale": 1.0}
    with pytest.raises(ValueError, match=error):
        TASK.validate_predictions(split, preds, metadata)


def test_distribution_rejects_2d_and_npz_and_nonfinite_npy_files(tmp_path):
    split = tmp_path / "test"
    write_jsonl(split / "input/requests.jsonl", [{"id": "u", "output_count": 2}])
    metadata = {
        "scorer": "distribution",
        "output_format": "file",
        "output_count": 2,
        "vector_dim": 2,
        "distribution_scale": 1.0,
    }
    good = tmp_path / "good.npy"
    np.save(good, np.array([1.0, 2.0]))

    matrix_path = tmp_path / "matrix.npy"
    np.save(matrix_path, np.ones((2, 2)))
    preds = tmp_path / "predictions.jsonl"
    write_jsonl(preds, [
        {"id": "p0", "request_id": "u", "path": "good.npy"},
        {"id": "p1", "request_id": "u", "path": "matrix.npy"},
    ])
    with pytest.raises(ValueError, match="must be a nonempty 1D array"):
        TASK.validate_predictions(split, preds, metadata)

    nan_path = tmp_path / "nan.npy"
    np.save(nan_path, np.array([1.0, np.nan]))
    write_jsonl(preds, [
        {"id": "p0", "request_id": "u", "path": "good.npy"},
        {"id": "p1", "request_id": "u", "path": "nan.npy"},
    ])
    with pytest.raises(ValueError, match="non-finite values"):
        TASK.validate_predictions(split, preds, metadata)

    npz_path = tmp_path / "fake.npz"
    np.savez(npz_path, a=np.array([1.0, 2.0]))
    renamed = tmp_path / "fake.npy"
    npz_path.rename(renamed)
    write_jsonl(preds, [
        {"id": "p0", "request_id": "u", "path": "good.npy"},
        {"id": "p1", "request_id": "u", "path": "fake.npy"},
    ])
    with pytest.raises(ValueError, match="not an archive"):
        TASK.validate_predictions(split, preds, metadata)


def test_non_finite_validation_metric_is_never_selected_as_best(config_factory):
    config = config_factory(
        task_type="generation",
        task_metadata={"scorer": "distribution", "output_count": 2, "distribution_scale": 1.0},
        val_metric="MMD",
    )
    assert ValidationEvaluationStep.is_new_best_iteration(config, {"validation/MMD": float("nan")}) is False
    assert ValidationEvaluationStep.is_new_best_iteration(config, {"validation/MMD": float("inf")}) is False
    assert ValidationEvaluationStep.is_new_best_iteration(config, {"validation/MMD": -0.01}) is True
