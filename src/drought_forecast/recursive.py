"""Causal recursive rollout for chain-dependent masked ``TWS_t`` inference.

BASE-005 / Mission 2, Phase 2. The real Test set (and, faithfully simulated,
one VAL-001 validation fold) withholds ``TWS_t`` on a row exactly when
another row for the SAME grid cell exists one calendar month earlier in the
SAME held-out population (``drought_forecast.availability``). Because this
competition's target is literally next month's ``TWS_t`` for the same cell
(``docs/data_contract.md``; independently reconfirmed in BASE-005 Phase 1:
1,977,398 matched Train transitions, RMSE 0, max abs diff 0), a masked row's
missing ``TWS_t`` is exactly the PREDICTED target of the row one month
earlier for that cell -- never a value that can be safely median-imputed
without collapsing prediction variance (BASE-005 Phase 1 item 4: masked-row
OOF prediction variance is ~40x smaller than visible-row variance under the
locked reference's median imputer).

This module implements ``docs/leakage_policy.md``'s lag/rolling-feature rule
("If the test set represents a future sequence whose previous predictions
would be needed recursively, simulate that same recursive process in
validation; never feed hidden truth") as a single, reusable, chronological,
batch-by-timestamp state machine, used IDENTICALLY for frozen OOF validation
and for Test inference:

1. Forecast origins are processed in ascending calendar-month order.
2. All cells sharing one timestamp are processed together as one batch.
3. A visible row uses its own true ``TWS_t`` and freshly overwrites
   ("resets") its cell's stored state.
4. A masked row uses ONLY the prediction made for that cell exactly one
   calendar month earlier -- never the row's own true/hidden ``TWS_t`` or
   Target.
5. Every TWS-dependent derived feature (e.g. ``tws_x_soil_moisture``) is
   rebuilt fresh, per batch, AFTER the causal substitution -- never computed
   once globally beforehand and reused stale.
6. Every row's own predicted Target is stored as state, valid only for that
   cell's immediately next calendar month.
7. A masked row whose cell has no state valid for exactly one month earlier
   (never written, or written for an earlier, non-adjacent month -- a
   calendar gap) fails loudly with :class:`RolloutStateError`. Recursive
   inference never silently median-imputes.

Processing order across DIFFERENT months is the only order that matters:
within one batch, a row's causal ``TWS_t`` depends only on its own cell's
prior state, never on a sibling row in the same batch, so results are
invariant to the caller's original row order (rows are always internally
regrouped by ascending timestamp; the returned frame is keyed by ID/original
position, not processing order).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd

from .features import build_features, select_configured_feature_columns
from .metrics import evaluate_forecast, rmse
from .models import (
    create_estimator,
    feature_importance,
    fit_estimator,
    persistence_values,
    split_model_config,
    target_transform_from_config,
)
from .schema import ID_COLUMN, TARGET_COLUMN, DatasetSchema, extract_spatiotemporal
from .splits import IndexSplit, freeze_split_assignments, split_signature


PredictFn = Callable[[pd.DataFrame], np.ndarray]


class RolloutStateError(RuntimeError):
    """A masked row has no valid, exactly-one-calendar-month-old predecessor
    prediction. Recursive inference must fail loudly here (Phase 2, point
    11) -- never fall back to median imputation or any other silent guess.
    """


# ---------------------------------------------------------------------------
# Per-batch feature construction
# ---------------------------------------------------------------------------


def build_batch_features(
    raw_batch: pd.DataFrame,
    schema: DatasetSchema,
    feature_config: Mapping[str, Any],
    target_column: str,
    excluded_target_columns: Sequence[str],
    expected_columns: Sequence[str],
    dtype: Optional[str] = None,
    spatial_block_degrees: float = 10.0,
) -> pd.DataFrame:
    """Build one rollout batch's feature matrix from raw rows whose ``TWS_t``
    has already been causally substituted (real value if visible, this
    module's own prior-month prediction if masked).

    Uses the exact same :func:`drought_forecast.features.build_features` +
    :func:`drought_forecast.features.select_configured_feature_columns`
    pipeline the bulk, non-recursive builder
    (``experiment._build_feature_frames``) uses -- so every TWS-dependent
    derived feature (``tws_x_soil_moisture``, ``soil_moisture_minus_tws``)
    is recomputed fresh from the batch's now-causally-correct ``TWS_t``
    (Phase 2, point 9), and the resulting column set/order/dtype is
    guaranteed identical to what the estimator was actually fit on.
    Raises if any fitted column is absent from what this batch can build --
    surfacing a config/schema mismatch immediately rather than silently
    misaligning columns.
    """

    built = build_features(
        raw_batch,
        schema=schema,
        target_column=target_column,
        spatial_block_degrees=spatial_block_degrees,
        excluded_target_columns=excluded_target_columns,
    )
    built = select_configured_feature_columns(built, feature_config)
    missing = [column for column in expected_columns if column not in built.columns]
    if missing:
        raise KeyError(
            "Recursive batch feature matrix is missing fitted column(s) %s; batch produced %s"
            % (missing, list(built.columns))
        )
    built = built.loc[:, list(expected_columns)]
    dtype_value = str(dtype or "").strip().lower()
    if dtype_value in ("float32", "single"):
        built = built.astype(np.float32)
    elif dtype_value not in ("", "float64", "double", "auto"):
        raise ValueError("dtype must be one of float32/float64/auto, got %r" % dtype_value)
    return built


# ---------------------------------------------------------------------------
# Chain-depth diagnostics (pure function of lat/lon/time + mask -- no model)
# ---------------------------------------------------------------------------


def _cell_month_arrays(
    raw_population: pd.DataFrame, schema: DatasetSchema
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    space_time = extract_spatiotemporal(raw_population, schema=schema, strict=True)
    latitude = space_time["latitude"].round(6).to_numpy()
    longitude = space_time["longitude"].round(6).to_numpy()
    timestamp = space_time["timestamp"]
    month_index = (timestamp.dt.year * 12 + timestamp.dt.month).to_numpy()
    return latitude, longitude, month_index


def compute_chain_depths(
    raw_population: pd.DataFrame,
    schema: DatasetSchema,
    mask_lookup: Mapping[str, bool],
    id_column: str,
) -> pd.Series:
    """Pure diagnostic: chain depth per row -- 0 if visible, else one plus
    the same cell's row exactly one calendar month earlier in the SAME
    population. Independent of any model or of :func:`recursive_rollout`;
    used both for reporting and as a decisive cross-check that the rollout's
    own returned ``chain_depth`` column agrees row-for-row (see
    ``run_recursive_cv``).
    """

    if raw_population.empty:
        return pd.Series([], index=raw_population.index, name="chain_depth", dtype=np.int64)
    latitude, longitude, month_index = _cell_month_arrays(raw_population, schema)
    ids = raw_population[id_column].astype(str).to_numpy()
    unknown = [row_id for row_id in ids if row_id not in mask_lookup]
    if unknown:
        raise KeyError(
            "compute_chain_depths: %d row ID(s) missing from mask_lookup, e.g. %s"
            % (len(unknown), unknown[:5])
        )

    n = len(raw_population)
    order = np.lexsort((month_index, longitude, latitude))
    depth = np.full(n, -1, dtype=np.int64)
    depth_by_key: Dict[Tuple[float, float, int], int] = {}
    for position in order:
        key = (float(latitude[position]), float(longitude[position]), int(month_index[position]))
        if bool(mask_lookup[ids[position]]):
            prev_key = (key[0], key[1], key[2] - 1)
            if prev_key not in depth_by_key:
                raise RolloutStateError(
                    "compute_chain_depths: masked row %r (cell %s, month_index %d) has no "
                    "predecessor at month_index %d in this population"
                    % (ids[position], (key[0], key[1]), key[2], prev_key[2])
                )
            value = depth_by_key[prev_key] + 1
        else:
            value = 0
        depth_by_key[key] = value
        depth[position] = value
    return pd.Series(depth, index=raw_population.index, name="chain_depth")


# Predeclared, frozen BEFORE any Phase 4 model runs (mission requirement:
# "Do not change these weights after seeing model results"). Sourced
# verbatim from BASE-005 Phase 1 item 3's independently reproduced Test
# recursive-chain-depth histogram (exact match against the mission's stated
# expected evidence; total 280,961 rows -- see run notes / DECISIONS.md).
TEST_CHAIN_DEPTH_COUNTS: Mapping[int, int] = {
    0: 94048,
    1: 62576,
    2: 46777,
    3: 31076,
    4: 15560,
    5: 15479,
    6: 15445,
}
_TEST_CHAIN_DEPTH_TOTAL = sum(TEST_CHAIN_DEPTH_COUNTS.values())
assert _TEST_CHAIN_DEPTH_TOTAL == 280961, "TEST_CHAIN_DEPTH_COUNTS must sum to Test's 280,961 rows"
MAX_NAMED_DEPTH = max(TEST_CHAIN_DEPTH_COUNTS)  # 6; depth >= 6 is pooled as one "6+" bucket throughout


def _bucketed_depth(depth: pd.Series, max_named_depth: int = MAX_NAMED_DEPTH) -> pd.Series:
    """Cap chain depth at ``max_named_depth`` (pool the tail as one bucket).

    Test's own maximum observed depth is exactly ``MAX_NAMED_DEPTH`` (6), so
    Test needs no pooling. A frozen OOF validation fold spans up to 18
    contiguous months and can produce deeper chains than Test ever will
    (mission: "The frozen primary OOF contains longer/denser chains than
    Test"); pooling depth >= 6 into one bucket is what makes an OOF
    depth-indexed table alignable against ``TEST_CHAIN_DEPTH_COUNTS`` at all.
    """

    return depth.clip(upper=max_named_depth)


def chain_depth_metrics_table(
    truth: np.ndarray,
    prediction: np.ndarray,
    chain_depth: pd.Series,
    max_named_depth: int = MAX_NAMED_DEPTH,
) -> pd.DataFrame:
    """Per-depth-bucket ``n``/``rmse``/``bias`` table (depths 0..max_named_depth,
    with ``max_named_depth`` pooling that depth and deeper as "N+")."""

    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    bucketed = _bucketed_depth(pd.Series(chain_depth).reset_index(drop=True), max_named_depth)
    frame = pd.DataFrame(
        {"chain_depth": bucketed, "truth": truth, "prediction": prediction}
    )
    records = []
    for depth_value, group in frame.groupby("chain_depth", sort=True):
        residual = group["prediction"].to_numpy() - group["truth"].to_numpy()
        records.append(
            {
                "chain_depth": int(depth_value),
                "n": int(len(group)),
                "rmse": float(np.sqrt(np.mean(np.square(residual)))),
                "bias": float(np.mean(residual)),
            }
        )
    return pd.DataFrame.from_records(records, columns=["chain_depth", "n", "rmse", "bias"])


def test_depth_weighted_rmse(
    depth_table: pd.DataFrame,
    test_depth_counts: Mapping[int, int] = TEST_CHAIN_DEPTH_COUNTS,
) -> Optional[float]:
    """Predeclared secondary OOF metric (Phase 2): re-weight an OOF
    per-depth-bucket RMSE table using Test's FIXED, real depth-count
    histogram instead of OOF's own (denser/deeper) depth distribution --
    "what OOF's error would look like if it faced Test's actual chain-depth
    mix". ``depth_table`` must come from :func:`chain_depth_metrics_table`
    with the SAME ``max_named_depth`` pooling ``TEST_CHAIN_DEPTH_COUNTS``
    itself uses (6), so depth buckets line up exactly.

    Returns ``None`` if ``depth_table`` has no row for a depth bucket Test
    actually needs a weight for (cannot be computed -- never silently
    dropped/zero-filled).
    """

    total = sum(test_depth_counts.values())
    if total <= 0:
        raise ValueError("test_depth_counts must sum to a positive count")
    by_depth = {int(row.chain_depth): row for row in depth_table.itertuples(index=False)}
    weighted_mse = 0.0
    for depth_value, count in test_depth_counts.items():
        row = by_depth.get(int(depth_value))
        if row is None:
            return None
        weight = count / total
        weighted_mse += weight * (row.rmse ** 2)
    return float(np.sqrt(weighted_mse))


# ---------------------------------------------------------------------------
# The rollout itself
# ---------------------------------------------------------------------------


def recursive_rollout(
    raw_population: pd.DataFrame,
    schema: DatasetSchema,
    mask_lookup: Mapping[str, bool],
    predict_fn: PredictFn,
    id_column: str,
    tws_column: str = "TWS_t",
    feature_config: Optional[Mapping[str, Any]] = None,
    target_column: str = "Target",
    excluded_target_columns: Sequence[str] = (),
    expected_feature_columns: Optional[Sequence[str]] = None,
    dtype: Optional[str] = None,
    spatial_block_degrees: float = 10.0,
) -> pd.DataFrame:
    """Run the causal, chronological, batch-by-timestamp rollout described in
    this module's docstring and return one row per input row: ``id_column``,
    ``prediction`` (the model's final restored Target prediction),
    ``chain_depth`` (0 for visible, else predecessor depth + 1), and
    ``tws_source`` (``"visible"`` or ``"recursive"``).

    ``raw_population`` must be raw, per-row feature columns ONLY, restricted
    to exactly the population being predicted (one validation fold, or the
    real Test frame) -- it must NEVER contain the target column (checked
    below): predictions are computed from ``TWS_t``/covariates and the
    model's own prior-month output alone, and truth may only be read
    separately, after this function returns, for scoring (Phase 2, point 8).

    ``predict_fn`` is a black box ``DataFrame -> np.ndarray`` that must
    itself already restore any residual-mode target transform (i.e. it must
    return final Target-space predictions, not raw model output) using the
    SAME causally-substituted feature frame it is called with -- so
    residual-mode restoration (``recursive_current_TWS + predicted_residual``,
    Phase 4 hypothesis B) automatically uses the causal, never the hidden
    true, ``TWS_t``.
    """

    if target_column in raw_population.columns:
        raise AssertionError(
            "recursive_rollout must never receive the target column (%r); pass only raw "
            "feature-relevant columns and read truth separately, after predictions are "
            "frozen, for scoring (Phase 2, point 8)" % target_column
        )
    if expected_feature_columns is None:
        raise ValueError("expected_feature_columns is required")
    feature_config = dict(feature_config or {})

    latitude, longitude, month_index = _cell_month_arrays(raw_population, schema)
    ids = raw_population[id_column].astype(str).to_numpy()
    n = len(raw_population)

    seen_ids: Dict[str, int] = {}
    for position in range(n):
        row_id = ids[position]
        if row_id in seen_ids:
            raise AssertionError("Duplicate ID in recursive_rollout population: %r" % row_id)
        seen_ids[row_id] = position
    unknown = [row_id for row_id in ids if row_id not in mask_lookup]
    if unknown:
        raise KeyError(
            "recursive_rollout: %d row ID(s) missing from mask_lookup, e.g. %s"
            % (len(unknown), unknown[:5])
        )
    masked = np.fromiter((bool(mask_lookup[row_id]) for row_id in ids), dtype=bool, count=n)

    if tws_column not in raw_population.columns:
        raise KeyError("%r is not a column of raw_population" % tws_column)
    raw_tws = pd.to_numeric(raw_population[tws_column], errors="coerce").to_numpy(dtype=float)
    if n and not np.isfinite(raw_tws[~masked]).all():
        raise ValueError(
            "recursive_rollout: a visible row's true %r is missing/non-finite -- visible rows "
            "must always supply a real value" % tws_column
        )

    predictions = np.full(n, np.nan, dtype=float)
    depths = np.full(n, -1, dtype=np.int64)
    sources = np.array([""] * n, dtype=object)

    # state[(lat, lon)] = (valid_for_month_index, predicted_value, depth)
    state: Dict[Tuple[float, float], Tuple[int, float, int]] = {}

    order = np.argsort(month_index, kind="stable")
    cursor = 0
    while cursor < n:
        month = month_index[order[cursor]]
        end = cursor
        while end < n and month_index[order[end]] == month:
            end += 1
        batch_positions = order[cursor:end]
        cursor = end

        seen_cells: Dict[Tuple[float, float], str] = {}
        effective_tws = np.empty(len(batch_positions), dtype=float)
        batch_depth = np.empty(len(batch_positions), dtype=np.int64)
        batch_source = np.empty(len(batch_positions), dtype=object)
        for local_index, position in enumerate(batch_positions):
            cell = (float(latitude[position]), float(longitude[position]))
            if cell in seen_cells:
                raise AssertionError(
                    "recursive_rollout: duplicate cell %r in the same calendar month "
                    "(IDs %r and %r) -- would make recursive state ambiguous"
                    % (cell, seen_cells[cell], ids[position])
                )
            seen_cells[cell] = ids[position]
            if masked[position]:
                entry = state.get(cell)
                # `state[cell]` stores a forward-looking "valid_for" label:
                # it was written as `(row_month + 1, ...)` by whichever row
                # produced it, i.e. it already names the exact month it is
                # meant to feed. A masked row at `month` therefore needs
                # `entry[0] == month` -- NOT `month - 1` -- and any mismatch
                # (state absent, or labelled for some other month, e.g. after
                # a calendar gap where no row ever refreshed it) must fail
                # loudly rather than silently reuse stale state.
                if entry is None or entry[0] != month:
                    raise RolloutStateError(
                        "Masked row %r (cell %s, month_index %d) has no immediately preceding "
                        "prediction (%s); refusing to silently impute"
                        % (
                            ids[position],
                            cell,
                            month,
                            "no state at all"
                            if entry is None
                            else "state is valid for month_index=%d, need %d" % (entry[0], month),
                        )
                    )
                effective_tws[local_index] = entry[1]
                batch_depth[local_index] = entry[2] + 1
                batch_source[local_index] = "recursive"
            else:
                effective_tws[local_index] = raw_tws[position]
                batch_depth[local_index] = 0
                batch_source[local_index] = "visible"

        batch_frame = raw_population.iloc[batch_positions].copy()
        batch_frame[tws_column] = effective_tws
        features = build_batch_features(
            batch_frame,
            schema=schema,
            feature_config=feature_config,
            target_column=target_column,
            excluded_target_columns=excluded_target_columns,
            expected_columns=expected_feature_columns,
            dtype=dtype,
            spatial_block_degrees=spatial_block_degrees,
        )
        raw_predictions = np.asarray(predict_fn(features), dtype=float).reshape(-1)
        if raw_predictions.shape[0] != len(batch_positions):
            raise AssertionError(
                "predict_fn returned %d prediction(s) for a %d-row batch at month_index %d"
                % (raw_predictions.shape[0], len(batch_positions), month)
            )
        if not np.isfinite(raw_predictions).all():
            raise ValueError(
                "recursive_rollout: predict_fn produced non-finite prediction(s) at "
                "month_index %d (chain depths 0-6 must always be finite)" % month
            )

        for local_index, position in enumerate(batch_positions):
            value = float(raw_predictions[local_index])
            predictions[position] = value
            depths[position] = batch_depth[local_index]
            sources[position] = batch_source[local_index]
            cell = (float(latitude[position]), float(longitude[position]))
            # Point 6 (store as next month's state) applies unconditionally;
            # this same unconditional overwrite is what implements point 3/7
            # ("reset") for a visible row -- any stale prior entry for this
            # cell is discarded the moment a fresh row is processed for it.
            state[cell] = (int(month) + 1, value, int(batch_depth[local_index]))

    if n and ((depths < 0).any() or not np.isfinite(predictions).all()):
        bad = np.flatnonzero((depths < 0) | ~np.isfinite(predictions))
        raise AssertionError(
            "recursive_rollout: %d row(s) never received a prediction: %s"
            % (len(bad), ids[bad][:5].tolist())
        )

    return pd.DataFrame(
        {
            id_column: ids,
            "prediction": predictions,
            "chain_depth": depths,
            "tws_source": sources,
        },
        index=raw_population.index,
    )


# ---------------------------------------------------------------------------
# predict_fn helpers
# ---------------------------------------------------------------------------


def persistence_predict_fn(tws_column: str = "TWS_t") -> PredictFn:
    """Hypothesis A (recursive persistence): predicted Target = current
    (real-or-recursive) ``TWS_t``. No estimator; a pure plumbing/rollout
    baseline that only exercises the causal state machine itself.
    """

    def _predict(features: pd.DataFrame) -> np.ndarray:
        values = pd.to_numeric(features[tws_column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("persistence_predict_fn: non-finite %r in batch" % tws_column)
        return values

    return _predict


def make_model_predict_fn(estimator: Any, transform: Any) -> PredictFn:
    """Wrap a fitted estimator + :class:`drought_forecast.models.TargetTransform`
    into a rollout ``predict_fn``. Restoration (residual mode:
    ``recursive_current_TWS + predicted_residual``) always uses the SAME
    causally-substituted batch frame the estimator itself was called with --
    never the row's true/hidden ``TWS_t`` -- because ``features`` here is
    whatever :func:`recursive_rollout` built for this batch after causal
    substitution.
    """

    def _predict(features: pd.DataFrame) -> np.ndarray:
        raw = estimator.predict(features)
        return np.asarray(transform.restore_predictions(raw, features), dtype=float)

    return _predict


# ---------------------------------------------------------------------------
# CV orchestration: fold-specific OOF (recursive inference) + Phase 3's
# full-Train refit for Test inference.
# ---------------------------------------------------------------------------


@dataclass
class RecursiveCVResult:
    """Everything ``experiment.run_experiment``'s recursive branch needs to
    assemble the same artifact set (and audit-compatible schema) a
    non-recursive ``_run_cv`` result would, plus BASE-005's extra evidence.
    """

    oof_frame: pd.DataFrame
    test_frame: pd.DataFrame
    fold_metrics: pd.DataFrame
    feature_importance: Optional[pd.DataFrame]
    assignments: pd.DataFrame
    split_hash: str
    fold_model_paths: List[Path]
    full_fit_model_path: Path
    full_fit_provenance: Dict[str, Any]
    oof_chain_depth_table: pd.DataFrame
    test_chain_depth_counts: Dict[int, int]
    test_depth_weighted_oof_rmse: Optional[float]


def run_recursive_cv(
    raw_train: pd.DataFrame,
    train_features: pd.DataFrame,
    raw_test: pd.DataFrame,
    y: np.ndarray,
    ids: pd.Series,
    test_ids: pd.Series,
    splits: Sequence[IndexSplit],
    model_config: Mapping[str, Any],
    full_config: Mapping[str, Any],
    seed: int,
    raw_id_column: str,
    test_id_column: str,
    run_dir: Path,
    train_schema: DatasetSchema,
    test_schema: DatasetSchema,
    validation_mask_lookup: Mapping[str, bool],
    test_mask_lookup: Mapping[str, bool],
    target_column: str,
    mask_column: str = "TWS_t",
    model_prefix: str = "fold",
    deadline: Optional[float] = None,
    expected_max_train_time: Optional[str] = None,
) -> RecursiveCVResult:
    """Fold-specific OOF via :func:`recursive_rollout` (Phase 2) plus one
    full-Train refit for Test inference (Phase 3), replacing ``_run_cv``'s
    fold-averaged Test prediction entirely for a recursive-mode run.

    Fitting itself is never recursive -- Train's own ``TWS_t`` is always
    true throughout, and a fold's TRUE validation X/y may still be used as
    an ``eval_set`` for early stopping (legitimate CV practice, orthogonal
    to the causal-inference concern this module exists for). Only
    PREDICTING on masked validation/Test rows goes through the rollout.

    ``expected_max_train_time`` (``"YYYY-MM"``, optional): asserts the full
    refit's Train data actually reaches this calendar month -- e.g. the real
    competition's ``"2015-08"`` -- via the run's own config (never hardcoded
    here, since this module is also exercised by synthetic test fixtures
    with unrelated date ranges). Omit to skip that specific check; the
    row-count check below (every ``train_features`` row reaches the full
    refit) always runs regardless.
    """

    transform = target_transform_from_config(full_config)
    if transform.persistence_column != mask_column:
        raise ValueError(
            "run_recursive_cv requires the target transform's persistence_column (%r) to "
            "equal mask_column (%r) -- residual-mode restoration and the causal rollout "
            "must substitute the SAME column" % (transform.persistence_column, mask_column)
        )
    _, _, fit_params = split_model_config(model_config)
    feature_config = dict(full_config.get("features", {}))
    dtype = feature_config.get("dtype")
    spatial_block_degrees = float(feature_config.get("spatial_block_degrees", 10.0))
    expected_columns = list(train_features.columns)

    n = len(raw_train)
    oof_predictions = np.full(n, np.nan, dtype=float)
    oof_persistence = np.full(n, np.nan, dtype=float)
    oof_chain_depth = np.full(n, -1, dtype=np.int64)
    oof_tws_source = np.array([""] * n, dtype=object)
    fold_numbers = np.full(n, -1, dtype=int)
    extreme_labels = np.full(n, "", dtype=object)

    fold_records: List[Dict[str, Any]] = []
    importance_frames: List[pd.DataFrame] = []
    fold_model_paths: List[Path] = []
    fold_best_iterations: List[int] = []

    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    for fold, (train_index, valid_index) in enumerate(splits):
        train_index = np.asarray(train_index, dtype=int)
        valid_index = np.asarray(valid_index, dtype=int)
        if len(train_index) == 0 or len(valid_index) == 0:
            raise ValueError("Fold %d is empty" % fold)
        if np.intersect1d(train_index, valid_index).size:
            raise AssertionError("Fold %d has overlapping train/validation rows" % fold)
        if np.any(fold_numbers[valid_index] >= 0):
            raise AssertionError("A row appears in more than one validation fold")

        X_train = train_features.iloc[train_index]
        X_valid = train_features.iloc[valid_index]  # TRUE features -- visible-only persistence diagnostic ONLY
        transformed_train = transform.training_target(y[train_index], X_train)
        transformed_valid = transform.training_target(y[valid_index], X_valid)

        estimator = create_estimator(
            model_config,
            seed=seed + fold,
            persistence_column=transform.persistence_column,
            feature_index=(
                list(train_features.columns).index(transform.persistence_column)
                if transform.persistence_column in train_features.columns
                else None
            ),
            preprocessing_config=feature_config,
        )
        # Non-recursive fit: Train's true TWS_t throughout. eval_set (when
        # supported, e.g. LightGBM) uses this fold's TRUE validation X/y for
        # early-stopping/scoring only -- never as recursive rollout state
        # (Phase 4 hypothesis C's explicit requirement).
        fit_estimator(
            estimator,
            X_train,
            transformed_train,
            X_valid=X_valid,
            y_valid=transformed_valid,
            fit_params=fit_params,
        )
        best_iteration = getattr(getattr(estimator, "estimator_", estimator), "best_iteration_", None)
        if best_iteration:
            fold_best_iterations.append(int(best_iteration))

        fold_valid_ids = ids.iloc[valid_index].astype(str)
        unknown_ids = [value for value in fold_valid_ids if value not in validation_mask_lookup]
        if unknown_ids:
            raise AssertionError(
                "Fold %d has %d validation ID(s) absent from the frozen split's mask lookup: %s"
                % (fold, len(unknown_ids), unknown_ids[:5])
            )
        fold_masked = fold_valid_ids.map(validation_mask_lookup).to_numpy(dtype=bool)
        fold_mask_lookup = {row_id: bool(validation_mask_lookup[row_id]) for row_id in fold_valid_ids}

        raw_valid_population = (
            raw_train.iloc[valid_index].drop(columns=[target_column], errors="ignore").copy()
        )
        # Defense in depth (Phase 2, point 8): blank masked rows' TWS_t
        # BEFORE the rollout runs, so a hypothetical bug that fell through to
        # reading the frame directly for a masked row surfaces as a loud
        # non-finite error, never a silent leak of the true value.
        raw_valid_population.loc[fold_masked, mask_column] = np.nan

        predict_fn = make_model_predict_fn(estimator, transform)
        rollout = recursive_rollout(
            raw_population=raw_valid_population,
            schema=train_schema,
            mask_lookup=fold_mask_lookup,
            predict_fn=predict_fn,
            id_column=raw_id_column,
            tws_column=mask_column,
            feature_config=feature_config,
            target_column=target_column,
            expected_feature_columns=expected_columns,
            dtype=dtype,
            spatial_block_degrees=spatial_block_degrees,
        ).rename(columns={raw_id_column: ID_COLUMN}).set_index(ID_COLUMN)

        # Decisive self-check: the rollout's own chain_depth must agree,
        # row-for-row, with an INDEPENDENT recomputation from lat/lon/time +
        # mask alone (BASE-005 Phase 1's own verification technique, reused
        # as a standing runtime guard rather than a one-off script).
        independent_depth = compute_chain_depths(
            raw_valid_population, train_schema, fold_mask_lookup, id_column=raw_id_column
        )
        independent_depth.index = raw_valid_population[raw_id_column].astype(str).to_numpy()
        if not (rollout["chain_depth"] == independent_depth.reindex(rollout.index)).all():
            raise AssertionError(
                "Fold %d: rollout chain_depth disagrees with the independent compute_chain_depths "
                "cross-check" % fold
            )

        ordered = rollout.reindex(fold_valid_ids.to_numpy())
        valid_prediction = ordered["prediction"].to_numpy(dtype=float)
        if not np.isfinite(valid_prediction).all():
            raise ValueError("Fold %d produced non-finite validation predictions" % fold)

        oof_predictions[valid_index] = valid_prediction
        oof_chain_depth[valid_index] = ordered["chain_depth"].to_numpy(dtype=np.int64)
        oof_tws_source[valid_index] = ordered["tws_source"].to_numpy()
        fold_numbers[valid_index] = fold

        reference = persistence_values(X_valid, transform.persistence_column)
        oof_persistence[valid_index] = reference
        lower_threshold, upper_threshold = np.quantile(y[train_index], [0.05, 0.95])
        extreme_labels[valid_index] = np.where(
            y[valid_index] <= lower_threshold,
            "low",
            np.where(y[valid_index] >= upper_threshold, "high", "central"),
        )

        diagnostics = evaluate_forecast(y[valid_index], valid_prediction, reference)
        visible = ~fold_masked
        visible_count = int(visible.sum())
        masked_count = int(fold_masked.sum())
        visible_persistence_rmse = (
            rmse(y[valid_index][visible], reference[visible]) if visible_count else None
        )
        visible_model_rmse = (
            rmse(y[valid_index][visible], valid_prediction[visible]) if visible_count else None
        )
        masked_model_rmse = (
            rmse(y[valid_index][fold_masked], valid_prediction[fold_masked]) if masked_count else None
        )
        fold_records.append(
            {
                "fold": fold,
                "train_rows": len(train_index),
                "validation_rows": len(valid_index),
                "rmse": diagnostics["rmse"],
                "bias": diagnostics["bias"],
                "persistence_rmse": visible_persistence_rmse,
                "improvement": (
                    visible_persistence_rmse - visible_model_rmse
                    if (visible_persistence_rmse is not None and visible_model_rmse is not None)
                    else None
                ),
                "train_target_q05": lower_threshold,
                "train_target_q95": upper_threshold,
                "masked_rows": masked_count,
                "visible_rows": visible_count,
                "visible_persistence_coverage": (
                    visible_count / (visible_count + masked_count)
                    if (visible_count + masked_count)
                    else None
                ),
                "masked_rmse": masked_model_rmse,
                "visible_rmse": visible_model_rmse,
                "max_chain_depth": int(ordered["chain_depth"].max()) if len(ordered) else -1,
            }
        )

        current_importance = feature_importance(estimator, list(train_features.columns))
        if current_importance is not None:
            current_importance.insert(0, "fold", fold)
            importance_frames.append(current_importance)

        model_path = model_dir / ("%s_%02d.joblib" % (model_prefix, fold))
        joblib.dump(estimator, model_path, compress=3)
        fold_model_paths.append(model_path)

        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Experiment exceeded its configured runtime budget")

    covered = np.isfinite(oof_predictions)
    if not covered.any():
        raise ValueError("No OOF predictions were produced")
    oof_frame = pd.DataFrame(
        {
            ID_COLUMN: ids.iloc[np.flatnonzero(covered)].astype(str).to_numpy(),
            TARGET_COLUMN: y[covered],
            "prediction": oof_predictions[covered],
            "persistence_prediction": oof_persistence[covered],
            "fold": fold_numbers[covered],
            "target_extreme": extreme_labels[covered],
            "chain_depth": oof_chain_depth[covered],
            "tws_source": oof_tws_source[covered],
        }
    )

    fold_metrics_frame = pd.DataFrame.from_records(fold_records)
    importance: Optional[pd.DataFrame] = None
    if importance_frames:
        all_importance = pd.concat(importance_frames, ignore_index=True)
        importance = (
            all_importance.groupby("feature", as_index=False)
            .agg(
                importance=("importance", "mean"),
                normalized_importance=("normalized_importance", "mean"),
            )
            .sort_values("importance", ascending=False, ignore_index=True)
        )
    assignments = freeze_split_assignments(raw_train, splits, id_column=raw_id_column)

    # ---- Phase 3: one full-Train refit, provenance kept separate from the
    # per-fold provenance above. ----
    max_train_time = extract_spatiotemporal(raw_train, schema=train_schema, strict=True)["timestamp"].max()
    # Mission-required assertion ("final fitting receives every Train row"):
    # the full refit is fit on train_features UNSLICED (see the
    # fit_estimator call below, which passes train_features/y in full, never
    # train_features.iloc[...]) -- this row-count check is the test-visible
    # proof that no row was silently dropped before it got there.
    if len(train_features) != len(raw_train):
        raise AssertionError("Full-refit feature matrix row count does not match raw_train")
    if expected_max_train_time is not None and max_train_time.strftime("%Y-%m") != expected_max_train_time:
        raise AssertionError(
            "Full-refit expected Train's max time to be %s; found %s"
            % (expected_max_train_time, max_train_time.strftime("%Y-%m-%d"))
        )
    # BASE-005 reconciliation (Phase 3): unified full_fit_provenance.json
    # schema -- keys "mode"/"recursive_mode"/"train_rows"/
    # "train_max_timestamp"/"prediction_source" are the mission's explicit,
    # required minimum (independently cross-checked by audit.py's
    # full_fit_provenance_valid gate for any inference_mode=recursive run);
    # "fold_model_paths"/"fold_best_iterations"/"full_fit_model_path"
    # (below)/"median_best_iteration" (below, when applicable) carry the
    # richer per-fold/model evidence this module already tracked. "mode" is
    # the target-transform formulation ("direct"/"residual"/...), read
    # straight from this run's own task config -- never guessed -- so a
    # reviewer can tell how the full-fit model's raw output must be
    # interpreted without re-reading resolved_config.yaml.
    full_fit_provenance: Dict[str, Any] = {
        "mode": str(dict(full_config.get("task", {})).get("formulation", "direct")),
        "recursive_mode": True,
        "train_rows": int(len(train_features)),
        "train_max_timestamp": max_train_time.strftime("%Y-%m-%d"),
        "prediction_source": "full_refit_recursive_rollout",
        "fold_model_paths": [str(path) for path in fold_model_paths],
        "fold_best_iterations": fold_best_iterations,
    }

    full_model_config: Dict[str, Any] = dict(model_config)
    model_name, _, _ = split_model_config(model_config)
    full_fit_params = dict(fit_params)
    if model_name == "lightgbm" and fold_best_iterations:
        median_iterations = int(np.median(fold_best_iterations))
        params_key = "parameters" if "parameters" in full_model_config else "params"
        full_params = dict(full_model_config.get(params_key, {}) or {})
        full_params["n_estimators"] = median_iterations
        full_model_config[params_key] = full_params
        full_fit_provenance["median_best_iteration"] = median_iterations
        full_fit_params.pop("early_stopping_rounds", None)

    full_estimator = create_estimator(
        full_model_config,
        seed=seed,
        persistence_column=transform.persistence_column,
        feature_index=(
            list(train_features.columns).index(transform.persistence_column)
            if transform.persistence_column in train_features.columns
            else None
        ),
        preprocessing_config=feature_config,
    )
    transformed_full = transform.training_target(y, train_features)
    # No eval_set: the full refit is never Test-based early-stopped (Phase 3).
    fit_estimator(full_estimator, train_features, transformed_full, fit_params=full_fit_params)
    full_model_path = model_dir / "full_fit.joblib"
    joblib.dump(full_estimator, full_model_path, compress=3)
    full_fit_provenance["full_fit_model_path"] = str(full_model_path)

    predict_fn_full = make_model_predict_fn(full_estimator, transform)
    raw_test_population = raw_test.drop(columns=[target_column], errors="ignore").copy()
    rollout_test = recursive_rollout(
        raw_population=raw_test_population,
        schema=test_schema,
        mask_lookup=test_mask_lookup,
        predict_fn=predict_fn_full,
        id_column=test_id_column,
        tws_column=mask_column,
        feature_config=feature_config,
        target_column=target_column,
        expected_feature_columns=expected_columns,
        dtype=dtype,
        spatial_block_degrees=spatial_block_degrees,
    ).rename(columns={test_id_column: ID_COLUMN})
    if not np.isfinite(rollout_test["prediction"].to_numpy(dtype=float)).all():
        raise ValueError("Full-refit Test predictions contain non-finite value(s)")
    test_frame = rollout_test[[ID_COLUMN, "prediction", "chain_depth", "tws_source"]].reset_index(drop=True)

    oof_depth_table = chain_depth_metrics_table(
        oof_frame[TARGET_COLUMN].to_numpy(),
        oof_frame["prediction"].to_numpy(),
        pd.Series(oof_frame["chain_depth"].to_numpy()),
    )
    weighted_rmse = test_depth_weighted_rmse(oof_depth_table, TEST_CHAIN_DEPTH_COUNTS)
    test_depth_counts_actual = {
        int(depth): int(count)
        for depth, count in test_frame["chain_depth"].value_counts().sort_index().items()
    }

    return RecursiveCVResult(
        oof_frame=oof_frame,
        test_frame=test_frame,
        fold_metrics=fold_metrics_frame,
        feature_importance=importance,
        assignments=assignments,
        split_hash=split_signature(assignments),
        fold_model_paths=fold_model_paths,
        full_fit_model_path=full_model_path,
        full_fit_provenance=full_fit_provenance,
        oof_chain_depth_table=oof_depth_table,
        test_chain_depth_counts=test_depth_counts_actual,
        test_depth_weighted_oof_rmse=weighted_rmse,
    )
