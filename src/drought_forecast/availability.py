"""Prediction-time availability and recursive-depth diagnostics."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from .schema import ID_COLUMN, DatasetSchema, extract_spatiotemporal, infer_schema


# BASE-005 reconciliation (Phase 2): the canonical split_freeze.py (see that
# module's own reconciliation note) imports this constant as its default
# TWS_t column name. Restored here -- both prior implementations agreed on
# the same value ("TWS_t"), so this is a pure addition, never a behavior
# change to anything that already worked.
DEFAULT_TWS_COLUMN = "TWS_t"


def _spatiotemporal_view(
    frame: pd.DataFrame,
    *,
    schema: Optional[DatasetSchema] = None,
    id_column: str = ID_COLUMN,
) -> pd.DataFrame:
    resolved = schema or infer_schema(frame, id_column=id_column)
    space_time = extract_spatiotemporal(frame, schema=resolved, strict=True)
    view = pd.DataFrame(
        {
            "__row_position": np.arange(len(frame), dtype=int),
            "__timestamp": pd.to_datetime(space_time["timestamp"], errors="raise"),
            "__latitude": pd.to_numeric(space_time["latitude"], errors="raise"),
            "__longitude": pd.to_numeric(space_time["longitude"], errors="raise"),
        },
        index=frame.index,
    )
    if view[["__timestamp", "__latitude", "__longitude"]].isna().any().any():
        raise ValueError("Prediction-time availability requires complete timestamp and coordinates")
    return view


def simulate_tws_t_masking(
    frame: pd.DataFrame,
    *,
    schema: Optional[DatasetSchema] = None,
    id_column: str = ID_COLUMN,
) -> pd.Series:
    """Return the causal ``TWS_t`` mask for one held-out population.

    A row is masked exactly when the same cell has another row one calendar
    month earlier inside the same population. The computation is target-
    independent and does not read ``TWS_t`` itself.
    """

    view = _spatiotemporal_view(frame, schema=schema, id_column=id_column)
    duplicated = view.duplicated(subset=["__timestamp", "__latitude", "__longitude"], keep=False)
    if duplicated.any():
        examples = view.loc[duplicated, ["__timestamp", "__latitude", "__longitude"]].head(5)
        raise ValueError(
            "Prediction-time availability requires one row per cell/month; duplicates found: %s"
            % examples.to_dict(orient="records")
        )

    sorted_view = view.sort_values(
        by=["__timestamp", "__latitude", "__longitude", "__row_position"],
        kind="mergesort",
    ).copy()
    prev_timestamp = sorted_view.groupby(["__latitude", "__longitude"], sort=False)[
        "__timestamp"
    ].shift(1)
    mask_sorted = prev_timestamp.notna() & (
        sorted_view["__timestamp"].dt.to_period("M")
        == (prev_timestamp.dt.to_period("M") + 1)
    )
    mask = np.zeros(len(frame), dtype=bool)
    mask[sorted_view["__row_position"].to_numpy(dtype=int)] = mask_sorted.to_numpy(dtype=bool)
    return pd.Series(mask, index=frame.index, name="simulated_tws_t_masked")


# BASE-005 reconciliation (device/cloud-sandbox correction round): this
# module and an independently-developed cloud-sandbox module converged on
# the SAME masking rule under two different names/algorithms
# (``simulate_tws_t_masking``'s groupby+shift here vs. the other's
# lat/lon/time set-membership lookup). Empirically verified identical on the
# real official data before this alias was added: 0 row-for-row
# disagreements across all 280,961 real Test.csv rows and all 2,154,021 real
# Train.csv rows, and both independently reproduce the official
# ``TWS_t_masked`` column exactly (186,913 of 280,961 masked, 0 mismatches;
# see tests/test_availability.py). Per the reconciliation mission's explicit
# instruction ("update all callers to simulate_tws_t_masking or provide a
# documented compatibility alias; never maintain two independent
# implementations"), ``simulate_tws_t_masking`` (this module's groupby+shift
# implementation, which also rejects duplicate cell/month rows -- a stricter
# guard the set-membership version lacked) is kept as the SOLE
# implementation; the other module's name is kept only as this alias so any
# caller still using it (e.g. tests/test_recursive_cv_integration.py) keeps
# working unchanged. Prefer ``simulate_tws_t_masking`` in new code.
simulate_tws_t_availability_mask = simulate_tws_t_masking


def apply_recursive_mask(
    frame: pd.DataFrame,
    masked: Sequence[bool],
    *,
    column: str = "TWS_t",
) -> pd.DataFrame:
    """Return a copy with ``column`` replaced by ``NaN`` on masked rows."""

    if column not in frame.columns:
        raise KeyError(f"{column!r} is absent from the frame")
    mask = np.asarray(masked, dtype=bool)
    if len(mask) != len(frame):
        raise ValueError("Mask length does not match the frame")
    result = frame.copy()
    result.loc[mask, column] = np.nan
    return result


def recursive_chain_depth(
    frame: pd.DataFrame,
    masked: Optional[Sequence[bool]] = None,
    *,
    schema: Optional[DatasetSchema] = None,
    id_column: str = ID_COLUMN,
) -> pd.Series:
    """Return the recursive state depth for every row in a population.

    Visible rows reset depth to zero. Masked rows increment depth from the
    immediately preceding month for the same cell. A masked row without an
    immediately preceding row raises rather than being silently imputed.
    """

    view = _spatiotemporal_view(frame, schema=schema, id_column=id_column)
    if masked is None:
        masked = simulate_tws_t_masking(frame, schema=schema, id_column=id_column)
    mask = np.asarray(masked, dtype=bool)
    if len(mask) != len(frame):
        raise ValueError("Mask length does not match the frame")

    sorted_view = view.copy()
    sorted_view["__masked"] = mask
    sorted_view = sorted_view.sort_values(
        by=["__timestamp", "__latitude", "__longitude", "__row_position"],
        kind="mergesort",
    )
    depths = np.zeros(len(frame), dtype=np.int64)
    last_depth: dict[tuple[float, float], int] = {}
    last_timestamp: dict[tuple[float, float], pd.Timestamp] = {}
    for row_position, timestamp, latitude, longitude, masked in sorted_view[
        ["__row_position", "__timestamp", "__latitude", "__longitude", "__masked"]
    ].itertuples(index=False, name=None):
        key = (float(latitude), float(longitude))
        timestamp = pd.Timestamp(timestamp)
        if not bool(masked):
            depth = 0
        else:
            previous_timestamp = last_timestamp.get(key)
            previous_depth = last_depth.get(key)
            if previous_timestamp is None or previous_depth is None:
                raise ValueError(
                    "Masked row at %s for cell %s has no immediately preceding prediction"
                    % (timestamp, key)
                )
            if previous_timestamp.to_period("M") + 1 != timestamp.to_period("M"):
                raise ValueError(
                    "Masked row at %s for cell %s does not follow the immediately preceding month"
                    % (timestamp, key)
                )
            depth = previous_depth + 1
        depths[int(row_position)] = depth
        last_depth[key] = depth
        last_timestamp[key] = timestamp
    return pd.Series(depths, index=frame.index, name="chain_depth")


def apply_tws_t_availability_mask(
    frame: pd.DataFrame,
    mask: pd.Series,
    tws_column: str = "TWS_t",
) -> pd.DataFrame:
    """Backward-compatible alias for :func:`apply_recursive_mask`.

    BASE-005 reconciliation (device/cloud-sandbox correction round): an
    earlier implementation of this module exposed ``apply_tws_t_availability_mask``
    with a ``pd.Series`` mask that must share ``frame``'s index exactly. No
    production caller uses this name today (the canonical recursive pipeline
    applies masks inline via ``.loc[mask, column] = np.nan``), but the name is
    kept, thinly wrapping :func:`apply_recursive_mask`, so any external
    script or notebook still calling it does not silently break. Prefer
    :func:`apply_recursive_mask` in new code.
    """

    if tws_column not in frame.columns:
        raise KeyError(f"{tws_column!r} is not a column of the frame being masked")
    if not mask.index.equals(frame.index):
        raise ValueError("mask must share the frame's index exactly")
    return apply_recursive_mask(frame, mask.to_numpy(dtype=bool), column=tws_column)


def recursive_depth_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    chain_depth: Sequence[int],
    *,
    max_depth: int = 6,
) -> pd.DataFrame:
    """Return per-depth RMSE/bias diagnostics for recursive forecasts."""

    truth = np.asarray(y_true, dtype=float)
    prediction = np.asarray(y_pred, dtype=float)
    depth = np.asarray(chain_depth, dtype=int)
    if truth.shape != prediction.shape or truth.shape != depth.shape:
        raise ValueError("y_true, y_pred, and chain_depth must have equal lengths")
    records = []
    for current_depth in range(max_depth + 1):
        mask = depth == current_depth
        if not mask.any():
            continue
        residual = prediction[mask] - truth[mask]
        records.append(
            {
                "chain_depth": current_depth,
                "n": int(mask.sum()),
                "rmse": float(np.sqrt(np.mean(np.square(residual), dtype=np.float64))),
                "bias": float(np.mean(residual, dtype=np.float64)),
            }
        )
    return pd.DataFrame.from_records(records, columns=["chain_depth", "n", "rmse", "bias"])
