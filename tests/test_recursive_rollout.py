"""BASE-005 Phase 2: causal recursive rollout -- required-property tests.

Covers every property the mission's Phase 2 explicitly requires tests for:
causal ordering, target-perturbation invariance, row-order invariance,
calendar-gap reset, no future/true-target access, correct reconstruction of
TWS-dependent derived features, no cross-cell state mixing, raw-data
immutability, and finite predictions at chain depths 0-6. Also covers the
chain-depth diagnostics and the predeclared Test-depth-weighted secondary
OOF metric.

A real-data cross-check (independent of these synthetic fixtures) is run
separately: ``compute_chain_depths`` against the real ``Test.csv`` with the
official ``TWS_t_masked`` column reproduces the exact depth histogram
(94048/62576/46777/31076/15560/15479/15445, sum 280,961) BASE-005 Phase 1
independently derived from scratch -- see the run notes / DECISIONS.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from drought_forecast.recursive import (
    MAX_NAMED_DEPTH,
    TEST_CHAIN_DEPTH_COUNTS,
    RolloutStateError,
    chain_depth_metrics_table,
    compute_chain_depths,
    recursive_rollout,
)
# Aliased on import: a bare `test_`-prefixed name at module scope would be
# collected by pytest as a test function in its own right (it is a
# production API, not a test).
from drought_forecast.recursive import test_depth_weighted_rmse as compute_test_depth_weighted_rmse
from drought_forecast.schema import infer_schema


EXPECTED_COLUMNS = [
    "TWS_t",
    "SOIL_MOISTURE_t",
    "year",
    "month",
    "month_index",
    "month_sin",
    "month_cos",
    "latitude",
    "longitude",
    "latitude_sin",
    "latitude_cos",
    "longitude_sin",
    "longitude_cos",
    "spatial_lat_bin",
    "spatial_lon_bin",
    "tws_x_soil_moisture",
    "soil_moisture_minus_tws",
]


def _row(row_id, timestamp, lat, lon, tws, soil=1.0):
    return {
        "ID": row_id,
        "time": timestamp,
        "lat": lat,
        "lon": lon,
        "TWS_t": tws,
        "SOIL_MOISTURE_t": soil,
    }


def _months(n=7, start="2020-01"):
    return pd.period_range(start, periods=n, freq="M")


def _increment_predict_fn(features: pd.DataFrame) -> np.ndarray:
    """Deterministic, hand-verifiable stand-in model: predicted Target =
    input TWS_t + 1. Chosen (over e.g. plain persistence) so a chain's
    predicted value visibly changes every month, making depth-by-depth
    propagation trivial to hand-check.
    """

    return features["TWS_t"].to_numpy(dtype=float) + 1.0


def _schema_for(frame: pd.DataFrame):
    return infer_schema(frame, id_column="ID", target_column="Target")


def _seven_month_two_cell_frame():
    """Cell A: visible month 0 (TWS=5.0), masked months 1-6 (depths 1-6).
    Cell B: visible month 0 (TWS=100.0), masked months 1-2 (depths 1-2).
    """

    months = _months(7)
    rows = []
    for i, m in enumerate(months):
        rows.append(_row(f"A_{i}", m.to_timestamp(), -10.0, 20.0, 5.0 if i == 0 else np.nan))
    for i, m in enumerate(months[:3]):
        rows.append(_row(f"B_{i}", m.to_timestamp(), 30.0, -40.0, 100.0 if i == 0 else np.nan))
    frame = pd.DataFrame(rows)
    mask_lookup = {f"A_{i}": (i != 0) for i in range(7)}
    mask_lookup.update({f"B_{i}": (i != 0) for i in range(3)})
    return frame, mask_lookup


def _run(frame, mask_lookup, predict_fn=_increment_predict_fn, **kwargs):
    schema = _schema_for(frame)
    params = dict(
        raw_population=frame,
        schema=schema,
        mask_lookup=mask_lookup,
        predict_fn=predict_fn,
        id_column="ID",
        tws_column="TWS_t",
        target_column="Target",
        expected_feature_columns=EXPECTED_COLUMNS,
    )
    params.update(kwargs)
    return recursive_rollout(**params).set_index("ID")


# ---------------------------------------------------------------------------
# 1. Causal ordering / chain propagation
# ---------------------------------------------------------------------------


def test_causal_ordering_propagates_predictions_forward_by_exactly_one_month():
    frame, mask_lookup = _seven_month_two_cell_frame()
    result = _run(frame, mask_lookup)

    expected_a_pred = [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    expected_a_depth = list(range(7))
    for i in range(7):
        assert result.loc[f"A_{i}", "prediction"] == pytest.approx(expected_a_pred[i])
        assert result.loc[f"A_{i}", "chain_depth"] == expected_a_depth[i]
        assert result.loc[f"A_{i}", "tws_source"] == ("visible" if i == 0 else "recursive")

    expected_b_pred = [101.0, 102.0, 103.0]
    for i in range(3):
        assert result.loc[f"B_{i}", "prediction"] == pytest.approx(expected_b_pred[i])
        assert result.loc[f"B_{i}", "chain_depth"] == i


# ---------------------------------------------------------------------------
# 2. Target-perturbation invariance
# ---------------------------------------------------------------------------


def test_target_perturbation_invariance_masked_rows_ignore_their_own_tws_t():
    """A masked row's own (hidden) true TWS_t must never influence its
    prediction -- only the model's own prior-month state does. Two
    populations differing ONLY in what garbage sits in TWS_t on masked rows
    must produce IDENTICAL predictions.
    """

    frame, mask_lookup = _seven_month_two_cell_frame()
    result_a = _run(frame, mask_lookup)

    poisoned = frame.copy()
    is_masked = poisoned["ID"].map(mask_lookup)
    poisoned.loc[is_masked, "TWS_t"] = 999999.0
    result_b = _run(poisoned, mask_lookup)

    pd.testing.assert_series_equal(result_a["prediction"], result_b["prediction"])
    pd.testing.assert_series_equal(result_a["chain_depth"], result_b["chain_depth"])


# ---------------------------------------------------------------------------
# 3. Row-order invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_row_order_invariance(seed):
    frame, mask_lookup = _seven_month_two_cell_frame()
    baseline = _run(frame, mask_lookup)

    shuffled_frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    shuffled_result = _run(shuffled_frame, mask_lookup)

    merged = baseline.join(shuffled_result, lsuffix="_base", rsuffix="_shuffled")
    assert (merged["prediction_base"] == merged["prediction_shuffled"]).all()
    assert (merged["chain_depth_base"] == merged["chain_depth_shuffled"]).all()
    assert (merged["tws_source_base"] == merged["tws_source_shuffled"]).all()


# ---------------------------------------------------------------------------
# 4. Calendar-gap reset (fails loudly, never silently reuses stale state)
# ---------------------------------------------------------------------------


def test_calendar_gap_raises_rollout_state_error():
    months = _months(3)
    frame = pd.DataFrame(
        [
            _row("C_0", months[0].to_timestamp(), 0.0, 0.0, 50.0),
            # month 1 (index 1) has NO row for this cell at all -- a gap.
            _row("C_2", months[2].to_timestamp(), 0.0, 0.0, np.nan),
        ]
    )
    # A caller (or a corrupted mask lookup) incorrectly claims the row after
    # the gap is masked, i.e. claims a predecessor exists one month earlier.
    # It does not -- the module must detect this from its own state
    # bookkeeping (state is labelled valid for month 1, never refreshed,
    # month 2 needs month-2-valid state) and refuse to use the stale value.
    mask_lookup = {"C_0": False, "C_2": True}
    with pytest.raises(RolloutStateError):
        _run(frame, mask_lookup)


def test_masked_row_with_no_state_at_all_raises_rollout_state_error():
    months = _months(1)
    frame = pd.DataFrame([_row("D_0", months[0].to_timestamp(), 5.0, 5.0, np.nan)])
    with pytest.raises(RolloutStateError):
        _run(frame, {"D_0": True})


def test_visible_row_resets_stale_recursive_state():
    """After a visible row, a subsequent masked row must use the NEW state
    the visible row produced -- never state left over from before it.
    """

    months = _months(5)
    frame = pd.DataFrame(
        [
            _row("R_0", months[0].to_timestamp(), 1.0, 1.0, 5.0),
            _row("R_1", months[1].to_timestamp(), 1.0, 1.0, np.nan),
            _row("R_2", months[2].to_timestamp(), 1.0, 1.0, np.nan),
            _row("R_3", months[3].to_timestamp(), 1.0, 1.0, 500.0),  # visible reset
            _row("R_4", months[4].to_timestamp(), 1.0, 1.0, np.nan),
        ]
    )
    mask_lookup = {"R_0": False, "R_1": True, "R_2": True, "R_3": False, "R_4": True}
    result = _run(frame, mask_lookup)

    assert result.loc["R_3", "chain_depth"] == 0
    assert result.loc["R_3", "prediction"] == pytest.approx(501.0)
    assert result.loc["R_4", "chain_depth"] == 1
    assert result.loc["R_4", "prediction"] == pytest.approx(502.0)


# ---------------------------------------------------------------------------
# 5. No future/true-target access
# ---------------------------------------------------------------------------


def test_target_column_in_population_raises_before_any_prediction():
    frame, mask_lookup = _seven_month_two_cell_frame()
    frame = frame.copy()
    frame["Target"] = 0.0
    with pytest.raises(AssertionError, match="target column"):
        _run(frame, mask_lookup)


def test_predict_fn_never_receives_a_target_column():
    """Defense in depth beyond the explicit assertion above: even if the
    target check were absent, the batch feature frame handed to predict_fn
    must never carry a target-like column.
    """

    frame, mask_lookup = _seven_month_two_cell_frame()
    seen_columns = []

    def _capturing_predict_fn(features: pd.DataFrame) -> np.ndarray:
        seen_columns.append(set(features.columns))
        return features["TWS_t"].to_numpy(dtype=float) + 1.0

    _run(frame, mask_lookup, predict_fn=_capturing_predict_fn)
    for columns in seen_columns:
        assert "Target" not in columns
        assert "target" not in columns


# ---------------------------------------------------------------------------
# 6. Correct reconstruction of TWS-dependent derived features
# ---------------------------------------------------------------------------


def test_tws_dependent_features_are_rebuilt_from_causal_state():
    """``tws_x_soil_moisture``/``soil_moisture_minus_tws`` must reflect the
    CAUSAL (recursively substituted) TWS_t on a masked row -- never a value
    memoized before substitution (there is none: build_features is only ever
    called AFTER substitution here, but this test pins that the feature
    VALUE is actually consistent with the causal TWS_t, catching any future
    regression that computed it too early).
    """

    frame, mask_lookup = _seven_month_two_cell_frame()
    captured = {}

    def _capturing_predict_fn(features: pd.DataFrame) -> np.ndarray:
        for row_index in range(len(features)):
            captured.setdefault("tws", []).append(float(features["TWS_t"].iloc[row_index]))
            captured.setdefault("interaction", []).append(
                float(features["tws_x_soil_moisture"].iloc[row_index])
            )
            captured.setdefault("diff", []).append(
                float(features["soil_moisture_minus_tws"].iloc[row_index])
            )
        return features["TWS_t"].to_numpy(dtype=float) + 1.0

    _run(frame, mask_lookup, predict_fn=_capturing_predict_fn)
    soil = 1.0  # constant SOIL_MOISTURE_t used by _row's default
    for tws, interaction, diff in zip(captured["tws"], captured["interaction"], captured["diff"]):
        assert interaction == pytest.approx(tws * soil)
        assert diff == pytest.approx(soil - tws)
    # And at least one masked row's captured TWS_t must be the RECURSIVE
    # value (6.0, cell A depth 1), never NaN/the true hidden value.
    assert 6.0 in captured["tws"]


# ---------------------------------------------------------------------------
# 7. No cross-cell state mixing
# ---------------------------------------------------------------------------


def test_no_cross_cell_state_mixing():
    """Cell A and cell B have different visible roots and must never share
    state -- verified above by exact per-cell values, and reinforced here by
    swapping which cell is processed first (via row order) and confirming
    the DEPTH-1 prediction for each cell depends only on its OWN root.
    """

    frame, mask_lookup = _seven_month_two_cell_frame()
    reordered = pd.concat([frame[frame["ID"].str.startswith("B")], frame[frame["ID"].str.startswith("A")]])
    result = _run(reordered.reset_index(drop=True), mask_lookup)
    assert result.loc["A_1", "prediction"] == pytest.approx(7.0)
    assert result.loc["B_1", "prediction"] == pytest.approx(102.0)


def test_no_cross_call_state_leakage_between_separate_rollout_invocations():
    """Two SEPARATE recursive_rollout calls (e.g. two different validation
    folds) that happen to share a (lat, lon) cell must never influence each
    other -- state is local to one call. A second call using a wildly
    different root value for the same cell must reproduce that call's own
    chain, uninfluenced by the first call ever having run.
    """

    months = _months(2)
    frame_1 = pd.DataFrame([_row("X_0", months[0].to_timestamp(), 9.0, 9.0, 5.0)])
    frame_2 = pd.DataFrame(
        [
            _row("Y_0", months[0].to_timestamp(), 9.0, 9.0, 5000.0),
            _row("Y_1", months[1].to_timestamp(), 9.0, 9.0, np.nan),
        ]
    )
    _run(frame_1, {"X_0": False})
    result_2 = _run(frame_2, {"Y_0": False, "Y_1": True})
    # Y_0 (visible, TWS=5000.0) -> prediction 5001.0, state valid_for month 1.
    # Y_1 (masked) uses that state as input -> prediction 5002.0. If the
    # first call's state for this same (lat, lon) cell (rooted at TWS=5.0)
    # had leaked in, Y_1 would instead reflect a value near 5.0/6.0/7.0.
    assert result_2.loc["Y_0", "prediction"] == pytest.approx(5001.0)
    assert result_2.loc["Y_1", "prediction"] == pytest.approx(5002.0)


def test_duplicate_cell_in_same_month_is_rejected():
    months = _months(1)
    frame = pd.DataFrame(
        [
            _row("Z_0", months[0].to_timestamp(), 3.0, 3.0, 5.0),
            _row("Z_1", months[0].to_timestamp(), 3.0, 3.0, 6.0),
        ]
    )
    with pytest.raises(AssertionError, match="duplicate cell"):
        _run(frame, {"Z_0": False, "Z_1": False})


# ---------------------------------------------------------------------------
# 8. Raw-data immutability
# ---------------------------------------------------------------------------


def test_input_frame_is_never_mutated():
    frame, mask_lookup = _seven_month_two_cell_frame()
    original_tws = frame["TWS_t"].copy()
    original_columns = list(frame.columns)
    _run(frame, mask_lookup)
    pd.testing.assert_series_equal(frame["TWS_t"], original_tws)
    assert list(frame.columns) == original_columns


# ---------------------------------------------------------------------------
# 9. Finite predictions at chain depths 0-6
# ---------------------------------------------------------------------------


def test_finite_predictions_at_every_depth_zero_through_six():
    frame, mask_lookup = _seven_month_two_cell_frame()
    result = _run(frame, mask_lookup)
    assert np.isfinite(result["prediction"].to_numpy()).all()
    depths_seen = set(result.loc[[f"A_{i}" for i in range(7)], "chain_depth"].tolist())
    assert depths_seen == set(range(7))


def test_non_finite_prediction_from_predict_fn_is_rejected():
    frame, mask_lookup = _seven_month_two_cell_frame()

    def _nan_predict_fn(features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), np.nan)

    with pytest.raises(ValueError, match="non-finite"):
        _run(frame, mask_lookup, predict_fn=_nan_predict_fn)


# ---------------------------------------------------------------------------
# mask_lookup / population integrity guards
# ---------------------------------------------------------------------------


def test_unknown_id_missing_from_mask_lookup_raises():
    frame, mask_lookup = _seven_month_two_cell_frame()
    incomplete = dict(mask_lookup)
    del incomplete["A_3"]
    with pytest.raises(KeyError):
        _run(frame, incomplete)


def test_visible_row_with_missing_tws_raises():
    months = _months(1)
    frame = pd.DataFrame([_row("E_0", months[0].to_timestamp(), 1.0, 1.0, np.nan)])
    with pytest.raises(ValueError, match="non-finite"):
        _run(frame, {"E_0": False})


def test_duplicate_id_in_population_raises():
    months = _months(1)
    frame = pd.DataFrame(
        [
            _row("F_0", months[0].to_timestamp(), 1.0, 1.0, 5.0),
            _row("F_0", months[0].to_timestamp(), 2.0, 2.0, 6.0),
        ]
    )
    with pytest.raises(AssertionError, match="Duplicate ID"):
        _run(frame, {"F_0": False})


# ---------------------------------------------------------------------------
# Chain-depth diagnostics + predeclared Test-depth-weighted secondary metric
# ---------------------------------------------------------------------------


def test_compute_chain_depths_matches_rollouts_own_depth_column():
    frame, mask_lookup = _seven_month_two_cell_frame()
    result = _run(frame, mask_lookup)
    schema = _schema_for(frame)
    independent = compute_chain_depths(frame, schema, mask_lookup, id_column="ID")
    independent.index = frame["ID"].to_numpy()
    for row_id in result.index:
        assert int(independent[row_id]) == int(result.loc[row_id, "chain_depth"])


def test_chain_depth_metrics_table_computes_per_depth_rmse_and_bias():
    truth = np.array([1.0, 2.0, 3.0, 4.0])
    prediction = np.array([2.0, 2.0, 5.0, 4.0])  # errors: +1, 0, +2, 0
    depth = pd.Series([0, 0, 1, 1])
    table = chain_depth_metrics_table(truth, prediction, depth)
    assert list(table["chain_depth"]) == [0, 1]
    depth0 = table.loc[table["chain_depth"] == 0].iloc[0]
    assert depth0["n"] == 2
    assert depth0["bias"] == pytest.approx(0.5)
    assert depth0["rmse"] == pytest.approx(np.sqrt((1.0 ** 2 + 0.0 ** 2) / 2))
    depth1 = table.loc[table["chain_depth"] == 1].iloc[0]
    assert depth1["bias"] == pytest.approx(1.0)


def test_chain_depth_metrics_table_pools_depths_at_and_beyond_max_named_depth():
    truth = np.zeros(4)
    prediction = np.array([1.0, 2.0, 3.0, 4.0])
    depth = pd.Series([5, 6, 7, 20])
    table = chain_depth_metrics_table(truth, prediction, depth, max_named_depth=6)
    assert list(table["chain_depth"]) == [5, 6]
    pooled = table.loc[table["chain_depth"] == 6].iloc[0]
    assert pooled["n"] == 3  # depths 6, 7, and 20 all pool into bucket "6"


def test_test_chain_depth_counts_matches_phase1_evidence_and_sums_to_280961():
    assert dict(TEST_CHAIN_DEPTH_COUNTS) == {
        0: 94048,
        1: 62576,
        2: 46777,
        3: 31076,
        4: 15560,
        5: 15479,
        6: 15445,
    }
    assert sum(TEST_CHAIN_DEPTH_COUNTS.values()) == 280961
    assert MAX_NAMED_DEPTH == 6


def test_test_depth_weighted_rmse_matches_hand_computation():
    counts = {0: 2, 1: 2}
    table = pd.DataFrame(
        {"chain_depth": [0, 1], "n": [10, 10], "rmse": [1.0, 2.0], "bias": [0.0, 0.0]}
    )
    result = compute_test_depth_weighted_rmse(table, test_depth_counts=counts)
    expected = np.sqrt(0.5 * 1.0 ** 2 + 0.5 * 2.0 ** 2)
    assert result == pytest.approx(expected)


def test_test_depth_weighted_rmse_returns_none_when_a_needed_depth_is_absent():
    counts = {0: 1, 1: 1}
    table = pd.DataFrame({"chain_depth": [0], "n": [10], "rmse": [1.0], "bias": [0.0]})
    assert compute_test_depth_weighted_rmse(table, test_depth_counts=counts) is None


def test_real_test_population_chain_depths_match_phase1_histogram():
    """Decisive real-data cross-check (skipped when the official file is
    absent from this sandbox): compute_chain_depths against the real
    Test.csv, using the real official TWS_t_masked column, must reproduce
    BASE-005 Phase 1's independently-derived depth histogram exactly.
    """

    import os

    test_path = os.path.join("data", "raw", "Test.csv")
    if not os.path.isfile(test_path):
        pytest.skip("data/raw/Test.csv is not present in this environment")
    test = pd.read_csv(
        test_path, usecols=["ID", "time", "lat", "lon", "TWS_t", "TWS_t_masked"], low_memory=False
    )
    schema = infer_schema(test, id_column="ID")
    mask_lookup = dict(zip(test["ID"].astype(str), test["TWS_t_masked"].astype(bool)))
    depths = compute_chain_depths(test, schema, mask_lookup, id_column="ID")
    counts = {int(k): int(v) for k, v in depths.value_counts().sort_index().items()}
    assert counts == dict(TEST_CHAIN_DEPTH_COUNTS)
