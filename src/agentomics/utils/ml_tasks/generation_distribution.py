"""Numeric vector distribution scorer for generation tasks."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from agentomics.datasets.data_contract import TRAIN_SPLIT, VALIDATION_SPLIT
from agentomics.datasets.generation_manifest import GenerationRequest, ManifestRecord, output_count
from agentomics.datasets.generation_split import GenerationSplit
from agentomics.utils.metrics import Metric

_MAX_EVAL_SAMPLES = 2000
_BANDWIDTH_MULTIPLIERS = (0.5, 1.0, 2.0)
_SLICED_WASSERSTEIN_PROJECTIONS = 128
_DENSITY_COVERAGE_K = 5
_C2ST_FOLDS = 5
_MIN_DISTRIBUTION_SAMPLES = 2
_DEFAULT_ZERO_MEDIAN_SCALE = 1.0


def _validate_positive_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"task_metadata.{name} must be a positive finite number")
    return float(value)


def _validate_positive_int(value: object, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"task_metadata.{name} must be a positive integer")
    return value


def _validate_effective_output_counts(requests: dict[str, GenerationRequest], default_count: int) -> None:
    default = output_count(default_count)
    for request in requests.values():
        effective = request.output_count if request.output_count is not None else default
        if effective < _MIN_DISTRIBUTION_SAMPLES:
            raise ValueError(
                f"distribution scorer requires at least {_MIN_DISTRIBUTION_SAMPLES} outputs per request "
                f"(request {request.id!r} has output_count={effective})"
            )


def _load_inline_vector(record: ManifestRecord) -> np.ndarray:
    value = record.value
    if not isinstance(value, list) or not value:
        raise ValueError(f"sample {record.id!r}: expected a nonempty 1D list of numbers")
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"sample {record.id!r}: vector elements must be real numbers")
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"sample {record.id!r}: failed to convert vector to float64: {error}") from error
    if vector.ndim != 1 or vector.size < 1 or not np.isfinite(vector).all():
        raise ValueError(f"sample {record.id!r}: expected a finite 1D numeric vector")
    return vector


def _load_npy_vector(record: ManifestRecord, base_dir: Path) -> np.ndarray:
    assert record.path is not None
    if record.path.suffix.lower() != ".npy":
        raise ValueError(f"sample {record.id!r}: distribution file payloads must use .npy files: {record.path}")
    path = record.path if record.path.is_absolute() else base_dir / record.path
    try:
        loaded = np.load(path, allow_pickle=False, mmap_mode="r")
    except (OSError, ValueError) as error:
        raise ValueError(f"sample {record.id!r}: could not load .npy vector {record.path}: {error}") from error
    if not isinstance(loaded, np.ndarray):
        close = getattr(loaded, "close", None)
        if callable(close):
            close()
        raise ValueError(f"sample {record.id!r}: expected a single .npy array, not an archive: {record.path}")
    if loaded.dtype.kind not in {"i", "u", "f"}:
        raise ValueError(f"sample {record.id!r}: .npy vector must have real integer or float dtype, got {loaded.dtype}")
    if loaded.ndim != 1 or loaded.size < 1:
        raise ValueError(
            f"sample {record.id!r}: .npy vector must be a nonempty 1D array, got shape {loaded.shape}"
        )
    try:
        vector = np.asarray(loaded, dtype=np.float64)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"sample {record.id!r}: failed to convert .npy vector to float64: {error}") from error
    if not np.isfinite(vector).all():
        raise ValueError(f"sample {record.id!r}: .npy vector contains non-finite values")
    return vector


def _load_vector(record: ManifestRecord, base_dir: Path, output_format: str) -> np.ndarray:
    if output_format == "inline" and record.path is not None:
        raise ValueError(f"sample {record.id!r} must have an inline value")
    if output_format == "file" and record.path is None:
        raise ValueError(f"sample {record.id!r} must have a file path")
    if record.path is None:
        return _load_inline_vector(record)
    return _load_npy_vector(record, base_dir)


def _load_grouped_vectors(
    requests: dict[str, GenerationRequest],
    records: dict[str, ManifestRecord],
    base_dir: Path,
    output_format: str,
    expected_dim: int | None,
) -> tuple[dict[str, np.ndarray], int]:
    grouped_rows: dict[str, list[np.ndarray]] = defaultdict(list)
    dimension = expected_dim
    for record in records.values():
        vector = _load_vector(record, base_dir, output_format)
        if dimension is None:
            dimension = int(vector.shape[0])
        elif vector.shape[0] != dimension:
            raise ValueError(
                f"sample {record.id!r}: expected vector length {dimension}, got {vector.shape[0]}"
            )
        grouped_rows[record.request_id].append(vector)
    if dimension is None:
        raise ValueError("distribution scorer requires at least one numeric sample")
    grouped = {
        request_id: np.vstack(grouped_rows[request_id])
        for request_id in requests
        if grouped_rows[request_id]
    }
    return grouped, dimension


def _subsample_rows(matrix: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if len(matrix) <= limit:
        return matrix
    indices = rng.choice(len(matrix), size=limit, replace=False)
    indices.sort()
    return matrix[indices]


def _calibrate_within_request_scale(grouped: dict[str, np.ndarray]) -> float:
    rng = np.random.default_rng(0)
    upper_distances: list[np.ndarray] = []
    for matrix in grouped.values():
        subset = _subsample_rows(matrix, _MAX_EVAL_SAMPLES, rng)
        distances = cdist(subset, subset, metric="euclidean")
        if not np.isfinite(distances).all():
            raise ValueError("non-finite pairwise distances encountered while calibrating distribution_scale")
        upper = distances[np.triu_indices(len(subset), k=1)]
        if upper.size:
            upper_distances.append(upper)
    if not upper_distances:
        raise ValueError("cannot calibrate distribution_scale without at least two references in a request")
    pooled = np.concatenate(upper_distances)
    median = float(np.median(pooled))
    if not math.isfinite(median):
        raise ValueError("calibrated distribution_scale is non-finite")
    # Constant reference features yield zero median distance; fall back to unit bandwidth scale.
    return _DEFAULT_ZERO_MEDIAN_SCALE if median == 0.0 else median


def _unbiased_multi_bandwidth_mmd2(
    d_xx: np.ndarray, d_yy: np.ndarray, d_xy: np.ndarray, scale: float,
) -> float:
    n = d_xx.shape[0]
    m = d_yy.shape[0]
    d2_xx = d_xx * d_xx
    d2_yy = d_yy * d_yy
    d2_xy = d_xy * d_xy
    total = 0.0
    for multiplier in _BANDWIDTH_MULTIPLIERS:
        sigma = scale * multiplier
        inv_two_sigma_sq = 1.0 / (2.0 * sigma * sigma)
        # Diagonal of d2_xx and d2_yy is zero, so exp(0) == 1.0 is subtracted once per row.
        mean_xx = (float(np.exp(-d2_xx * inv_two_sigma_sq).sum()) - n) / (n * (n - 1))
        mean_yy = (float(np.exp(-d2_yy * inv_two_sigma_sq).sum()) - m) / (m * (m - 1))
        mean_xy = float(np.exp(-d2_xy * inv_two_sigma_sq).mean())
        total += mean_xx + mean_yy - 2.0 * mean_xy
    return total / len(_BANDWIDTH_MULTIPLIERS)


def _unbiased_energy_distance(d_xx: np.ndarray, d_yy: np.ndarray, d_xy: np.ndarray) -> float:
    n = d_xx.shape[0]
    m = d_yy.shape[0]
    mean_xx = float(d_xx.sum()) / (n * (n - 1))
    mean_yy = float(d_yy.sum()) / (m * (m - 1))
    mean_xy = float(d_xy.mean())
    return 2.0 * mean_xy - mean_xx - mean_yy


def _unit_directions(dimension: int) -> np.ndarray:
    rng = np.random.default_rng(0)
    directions = rng.standard_normal((dimension, _SLICED_WASSERSTEIN_PROJECTIONS))
    norms = np.linalg.norm(directions, axis=0, keepdims=True)
    zero_mask = norms[0] == 0.0
    while zero_mask.any():
        replacement = rng.standard_normal((dimension, int(zero_mask.sum())))
        directions[:, zero_mask] = replacement
        norms = np.linalg.norm(directions, axis=0, keepdims=True)
        zero_mask = norms[0] == 0.0
    return directions / norms


def _sliced_wasserstein_distance(x: np.ndarray, y: np.ndarray, directions: np.ndarray) -> float:
    proj_x = x @ directions
    proj_y = y @ directions
    distances = [
        float(wasserstein_distance(proj_x[:, index], proj_y[:, index]))
        for index in range(directions.shape[1])
    ]
    return sum(distances) / len(distances)


def _density_and_coverage(d_xx: np.ndarray, d_xy: np.ndarray) -> tuple[float, float]:
    n, m = d_xy.shape
    without_self = d_xx.copy()
    np.fill_diagonal(without_self, np.inf)
    radii = np.partition(without_self, _DENSITY_COVERAGE_K - 1, axis=1)[:, _DENSITY_COVERAGE_K - 1]
    inside = d_xy < radii[:, None]
    density = float(inside.sum()) / (_DENSITY_COVERAGE_K * m)
    coverage = float(inside.any(axis=1).mean())
    return density, coverage


def _c2st_balanced_accuracy(x: np.ndarray, y: np.ndarray) -> float:
    features = np.vstack([x, y])
    labels = np.concatenate([np.zeros(len(x), dtype=int), np.ones(len(y), dtype=int)])
    splitter = StratifiedKFold(n_splits=_C2ST_FOLDS, shuffle=True, random_state=0)
    oof_predictions = np.empty_like(labels)
    for train_idx, test_idx in splitter.split(features, labels):
        classifier = RandomForestClassifier(
            n_estimators=50,
            max_depth=6,
            class_weight="balanced",
            random_state=0,
            n_jobs=1,
        )
        classifier.fit(features[train_idx], labels[train_idx])
        oof_predictions[test_idx] = classifier.predict(features[test_idx])
    return float(balanced_accuracy_score(labels, oof_predictions))


def validate_distribution_split(split: GenerationSplit, task_metadata: dict) -> None:
    output_format = task_metadata.get("output_format", "inline")
    _validate_effective_output_counts(split.requests, task_metadata.get("output_count", 1))
    expected_dim = _validate_positive_int(task_metadata["vector_dim"], "vector_dim") if "vector_dim" in task_metadata else None
    grouped, _ = _load_grouped_vectors(
        split.requests, split.references, split.directory, output_format, expected_dim,
    )
    for request_id in split.requests:
        count = len(grouped.get(request_id, ()))
        if count < _MIN_DISTRIBUTION_SAMPLES:
            raise ValueError(
                f"{split.directory}: distribution scorer requires at least {_MIN_DISTRIBUTION_SAMPLES} references "
                f"for request {request_id!r}, found {count}"
            )


def prepare_distribution_metadata(
    splits: dict[str, GenerationSplit], task_metadata: dict, *, fit: bool,
) -> dict:
    updated = dict(task_metadata)
    output_format = updated.get("output_format", "inline")
    has_explicit_scale = "distribution_scale" in updated
    if not fit:
        if "vector_dim" not in updated:
            raise ValueError("distribution scorer requires task_metadata.vector_dim in prepared metadata")
        if not has_explicit_scale:
            raise ValueError("distribution scorer requires task_metadata.distribution_scale in prepared metadata")
    expected_dim = _validate_positive_int(updated["vector_dim"], "vector_dim") if "vector_dim" in updated else None
    if has_explicit_scale:
        updated["distribution_scale"] = _validate_positive_finite_float(
            updated["distribution_scale"], "distribution_scale",
        )

    grouped_by_split: dict[str, dict[str, np.ndarray]] = {}
    for split_name, split in splits.items():
        _validate_effective_output_counts(split.requests, updated["output_count"])
        grouped, observed_dim = _load_grouped_vectors(
            split.requests, split.references, split.directory, output_format, expected_dim,
        )
        expected_dim = observed_dim
        for request_id in split.requests:
            count = len(grouped.get(request_id, ()))
            if count < _MIN_DISTRIBUTION_SAMPLES:
                raise ValueError(
                    f"{split.directory}: distribution scorer requires at least {_MIN_DISTRIBUTION_SAMPLES} references "
                    f"for request {request_id!r}, found {count}"
                )
        grouped_by_split[split_name] = grouped

    if fit:
        updated["vector_dim"] = expected_dim
        if not has_explicit_scale:
            if VALIDATION_SPLIT not in splits:
                raise ValueError(
                    "distribution scorer requires an explicit positive task_metadata.distribution_scale "
                    "when no validation split is provided"
                )
            updated["distribution_scale"] = _calibrate_within_request_scale(grouped_by_split[TRAIN_SPLIT])

    return updated


def validate_distribution_predictions(
    requests: dict[str, GenerationRequest],
    predictions: dict[str, ManifestRecord],
    predictions_dir: Path,
    task_metadata: dict,
) -> None:
    _validate_effective_output_counts(requests, task_metadata["output_count"])
    output_format = task_metadata.get("output_format", "inline")
    expected_dim = _validate_positive_int(task_metadata["vector_dim"], "vector_dim") if "vector_dim" in task_metadata else None
    _load_grouped_vectors(requests, predictions, predictions_dir, output_format, expected_dim)


def score_distribution(
    split: GenerationSplit,
    predictions: dict[str, ManifestRecord],
    task_metadata: dict,
) -> dict[str, float]:
    output_format = task_metadata.get("output_format", "inline")
    scale = _validate_positive_finite_float(task_metadata.get("distribution_scale"), "distribution_scale")
    expected_dim = _validate_positive_int(task_metadata["vector_dim"], "vector_dim") if "vector_dim" in task_metadata else None
    ref_grouped, dim = _load_grouped_vectors(split.requests, split.references, split.directory, output_format, expected_dim)
    pred_grouped, _ = _load_grouped_vectors(split.requests, predictions, split.directory, output_format, dim)

    directions = _unit_directions(dim)
    rng = np.random.default_rng(0)

    mmds: list[float] = []
    energies: list[float] = []
    swds: list[float] = []
    uniqueness_scores: list[float] = []
    densities: list[float] = []
    coverages: list[float] = []
    c2st_scores: list[float] = []

    eligible_density = all(len(ref_grouped[request_id]) > _DENSITY_COVERAGE_K for request_id in split.requests)
    eligible_c2st = all(
        min(len(ref_grouped[request_id]), len(pred_grouped[request_id])) >= _C2ST_FOLDS
        for request_id in split.requests
    )

    for request_id in split.requests:
        x_all = ref_grouped[request_id]
        y_all = pred_grouped[request_id]
        uniqueness_scores.append(len(np.unique(y_all, axis=0)) / len(y_all))

        x = _subsample_rows(x_all, _MAX_EVAL_SAMPLES, rng)
        y = _subsample_rows(y_all, _MAX_EVAL_SAMPLES, rng)

        d_xx = cdist(x, x, metric="euclidean")
        d_yy = cdist(y, y, metric="euclidean")
        d_xy = cdist(x, y, metric="euclidean")
        if not (np.isfinite(d_xx).all() and np.isfinite(d_yy).all() and np.isfinite(d_xy).all()):
            raise ValueError(f"non-finite pairwise distances for request {request_id!r}")

        mmds.append(_unbiased_multi_bandwidth_mmd2(d_xx, d_yy, d_xy, scale))
        energies.append(_unbiased_energy_distance(d_xx, d_yy, d_xy))
        swds.append(_sliced_wasserstein_distance(x, y, directions))

        if eligible_density:
            density, coverage = _density_and_coverage(d_xx, d_xy)
            densities.append(density)
            coverages.append(coverage)
        if eligible_c2st:
            c2st_scores.append(_c2st_balanced_accuracy(x, y))

    num_requests = len(split.requests)
    metrics: dict[str, float] = {
        "MMD": sum(mmds) / num_requests,
        "ENERGY_DISTANCE": sum(energies) / num_requests,
        "SLICED_WASSERSTEIN": sum(swds) / num_requests,
        "UNIQUENESS": sum(uniqueness_scores) / num_requests,
    }
    if eligible_density:
        metrics["DENSITY"] = sum(densities) / num_requests
        metrics["COVERAGE"] = sum(coverages) / num_requests
    if eligible_c2st:
        metrics["C2ST_BALANCED_ACCURACY"] = sum(c2st_scores) / num_requests
    return metrics


def distribution_task_knowledge(task_metadata: dict) -> str:
    parts = [
        "Distribution generation evaluates generated numeric vectors against the reference distribution per request "
        "and macro-averages across requests.",
        "Primary metrics (lower is better): MMD (unbiased multi-bandwidth RBF MMD^2; negative finite values are valid), "
        "ENERGY_DISTANCE, and SLICED_WASSERSTEIN.",
        "Diagnostics logged alongside them: DENSITY, COVERAGE, C2ST_BALANCED_ACCURACY (closer to 0.5 means harder to "
        "distinguish from real samples), and UNIQUENESS.",
    ]
    if "vector_dim" in task_metadata:
        parts.append(f"Each generated sample must be a finite 1D numeric vector of length {task_metadata['vector_dim']}.")
    return " ".join(parts)


def distribution_output_description(task_metadata: dict) -> str:
    dim = task_metadata.get("vector_dim")
    dim_text = f" of length {dim}" if dim is not None else ""
    output_format = task_metadata.get("output_format", "inline")
    if output_format == "file":
        return f"Each generated file must be a 1D float/int .npy array{dim_text} with finite values."
    if output_format == "either":
        return f"Each sample must be a finite 1D numeric JSON list or a 1D .npy array{dim_text}."
    return f"Each sample value must be a finite 1D JSON list of numbers{dim_text}."


DISTRIBUTION_METRICS: dict[str, Metric] = {
    "MMD": Metric(None, needs_probabilities=False, higher_is_better=False),
    "ENERGY_DISTANCE": Metric(None, needs_probabilities=False, higher_is_better=False),
    "SLICED_WASSERSTEIN": Metric(None, needs_probabilities=False, higher_is_better=False),
}
