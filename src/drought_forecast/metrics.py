"""Exact competition metric and trustworthiness diagnostics."""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .schema import ID_COLUMN, TARGET_COLUMN


def _numeric_vector(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        array = np.ravel(array)
    if array.size == 0:
        raise ValueError(f"{name} cannot be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite numeric values")
    return array


def rmse(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    sample_weight: Optional[Sequence[float]] = None,
) -> float:
    """Compute root mean squared error using all rows exactly once."""

    truth = _numeric_vector(y_true, "y_true")
    prediction = _numeric_vector(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ValueError(
            f"y_true and y_pred lengths differ: {len(truth)} != {len(prediction)}"
        )
    squared_error = np.square(prediction - truth)
    if sample_weight is None:
        mean_error = np.mean(squared_error, dtype=np.float64)
    else:
        weight = _numeric_vector(sample_weight, "sample_weight")
        if weight.shape != truth.shape:
            raise ValueError("sample_weight must have the same length as y_true")
        if (weight < 0.0).any() or float(weight.sum()) <= 0.0:
            raise ValueError("sample_weight must be nonnegative with a positive sum")
        mean_error = np.average(squared_error, weights=weight)
    return float(np.sqrt(mean_error))


root_mean_squared_error = rmse
calculate_rmse = rmse


def regression_metrics(
    y_true: Sequence[float], y_pred: Sequence[float]
) -> Dict[str, float]:
    """Return a compact, stable set of overall error diagnostics."""

    truth = _numeric_vector(y_true, "y_true")
    prediction = _numeric_vector(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have equal lengths")
    residual = prediction - truth
    return {
        "n": float(len(truth)),
        "rmse": rmse(truth, prediction),
        "mae": float(np.mean(np.abs(residual), dtype=np.float64)),
        "bias": float(np.mean(residual, dtype=np.float64)),
    }


def evaluate_forecast(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    persistence_prediction: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Evaluate a model and, when supplied, its gain over TWS persistence."""

    metrics = regression_metrics(y_true, y_pred)
    if persistence_prediction is not None:
        baseline_rmse = rmse(y_true, persistence_prediction)
        metrics["persistence_rmse"] = baseline_rmse
        metrics["rmse_improvement"] = baseline_rmse - metrics["rmse"]
        metrics["rmse_improvement_percent"] = (
            100.0 * (baseline_rmse - metrics["rmse"]) / baseline_rmse
            if baseline_rmse > 0.0
            else 0.0
        )
    return metrics


def grouped_metrics(
    frame: pd.DataFrame,
    y_true: Sequence[float],
    y_pred: Sequence[float],
    by: Sequence[str],
    min_count: int = 1,
) -> pd.DataFrame:
    """Calculate slice metrics by one or more existing diagnostic columns."""

    if min_count < 1:
        raise ValueError("min_count must be positive")
    missing = [column for column in by if column not in frame.columns]
    if missing:
        raise KeyError(f"Grouping columns are missing: {missing}")
    truth = _numeric_vector(y_true, "y_true")
    prediction = _numeric_vector(y_pred, "y_pred")
    if len(frame) != len(truth) or truth.shape != prediction.shape:
        raise ValueError("frame, y_true, and y_pred must contain the same number of rows")

    working = frame.loc[:, list(by)].reset_index(drop=True).copy()
    working["__truth"] = truth
    working["__prediction"] = prediction
    records = []
    group_key = list(by) if len(by) > 1 else by[0]
    for key, group in working.groupby(group_key, dropna=False, sort=True):
        if len(group) < min_count:
            continue
        key_values = key if isinstance(key, tuple) else (key,)
        record = {column: value for column, value in zip(by, key_values)}
        record.update(regression_metrics(group["__truth"], group["__prediction"]))
        records.append(record)
    return pd.DataFrame.from_records(records, columns=list(by) + ["n", "rmse", "mae", "bias"])


def extreme_value_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    lower_quantile: float = 0.1,
    upper_quantile: float = 0.9,
) -> Mapping[str, Dict[str, float]]:
    """Report errors in low, central, and high observed-water-storage regimes."""

    if not 0.0 < lower_quantile < upper_quantile < 1.0:
        raise ValueError("Quantiles must satisfy 0 < lower < upper < 1")
    truth = _numeric_vector(y_true, "y_true")
    prediction = _numeric_vector(y_pred, "y_pred")
    if truth.shape != prediction.shape:
        raise ValueError("y_true and y_pred must have equal lengths")
    lower, upper = np.quantile(truth, [lower_quantile, upper_quantile])
    masks = {
        "low": truth <= lower,
        "central": (truth > lower) & (truth < upper),
        "high": truth >= upper,
    }
    return {
        label: regression_metrics(truth[mask], prediction[mask])
        for label, mask in masks.items()
        if mask.any()
    }


def aligned_rmse(
    truth: pd.DataFrame,
    predictions: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    prediction_column: str = "prediction",
) -> float:
    """Compute RMSE after a validated one-to-one ID join, never row order."""

    for name, frame, value_column in (
        ("truth", truth, target_column),
        ("predictions", predictions, prediction_column),
    ):
        required = {id_column, value_column}
        missing = required - set(frame.columns)
        if missing:
            raise KeyError(f"{name} is missing columns: {sorted(missing)}")
        if frame[id_column].astype(str).duplicated().any():
            raise ValueError(f"{name} contains duplicate IDs")

    left = truth[[id_column, target_column]].copy()
    right = predictions[[id_column, prediction_column]].copy()
    left["__key"] = left[id_column].astype(str)
    right["__key"] = right[id_column].astype(str)
    merged = left.merge(
        right[["__key", prediction_column]], on="__key", how="inner", validate="one_to_one"
    )
    if len(merged) != len(left) or len(merged) != len(right):
        raise ValueError("Truth and prediction ID sets differ")
    return rmse(merged[target_column], merged[prediction_column])

