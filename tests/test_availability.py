from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drought_forecast.availability import (
    apply_recursive_mask,
    apply_tws_t_availability_mask,
    recursive_chain_depth,
    simulate_tws_t_availability_mask,
    simulate_tws_t_masking,
)
from drought_forecast.features import build_features
from drought_forecast.schema import infer_schema


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = REPO_ROOT / "data" / "raw" / "Train.csv"
TEST_PATH = REPO_ROOT / "data" / "raw" / "Test.csv"


@lru_cache(maxsize=1)
def _load_train() -> pd.DataFrame:
    return pd.read_csv(
        TRAIN_PATH,
        usecols=["sample_id", "time", "lat", "lon", "TWS_t", "target"],
    )


@lru_cache(maxsize=1)
def _load_test() -> pd.DataFrame:
    return pd.read_csv(
        TEST_PATH,
        usecols=["ID", "time", "lat", "lon", "TWS_t", "TWS_t_masked"],
    )


@pytest.mark.skipif(
    not TRAIN_PATH.is_file(), reason="real data/raw/Train.csv is not present in this environment"
)
def test_train_target_matches_next_month_tws_for_same_cell() -> None:
    train = _load_train().copy()
    train["time"] = pd.to_datetime(train["time"], errors="raise")

    current = train[["sample_id", "time", "lat", "lon", "target"]].rename(
        columns={"target": "target_t"}
    )
    next_month = train[["time", "lat", "lon", "TWS_t"]].rename(columns={"TWS_t": "next_tws_t"})
    next_month["time"] = next_month["time"] - pd.DateOffset(months=1)

    matched = current.merge(next_month, on=["time", "lat", "lon"], how="inner")
    residual = matched["target_t"].to_numpy(dtype=float) - matched["next_tws_t"].to_numpy(
        dtype=float
    )

    assert len(matched) == 1_977_398
    assert float(np.sqrt(np.mean(np.square(residual), dtype=np.float64))) == 0.0
    assert float(np.max(np.abs(residual))) == 0.0


@pytest.mark.skipif(
    not TEST_PATH.is_file(), reason="real data/raw/Test.csv is not present in this environment"
)
def test_official_test_mask_matches_held_out_month_rule_exactly() -> None:
    test = _load_test().copy()
    mask = simulate_tws_t_masking(test, id_column="ID")
    expected = test["TWS_t_masked"].astype(bool)

    assert int(mask.sum()) == 186_913
    assert int((mask != expected).sum()) == 0


@pytest.mark.skipif(
    not TEST_PATH.is_file(), reason="real data/raw/Test.csv is not present in this environment"
)
def test_official_test_chain_depth_counts_match_the_locked_reference() -> None:
    test = _load_test().copy()
    mask = simulate_tws_t_masking(test, id_column="ID")
    depths = recursive_chain_depth(test, mask, id_column="ID")

    counts = depths.value_counts().sort_index().to_dict()
    assert counts == {
        0: 94_048,
        1: 62_576,
        2: 46_777,
        3: 31_076,
        4: 15_560,
        5: 15_479,
        6: 15_445,
    }
    assert int(depths.max()) == 6


def test_apply_recursive_mask_returns_a_copy() -> None:
    frame = pd.DataFrame({"TWS_t": [1.0, 2.0, 3.0], "other": [4.0, 5.0, 6.0]})
    masked = apply_recursive_mask(frame, [False, True, False])

    assert masked is not frame
    assert np.isnan(masked.loc[1, "TWS_t"])
    assert frame.loc[1, "TWS_t"] == 2.0


# ---------------------------------------------------------------------------
# BASE-005 reconciliation (Phase 2): the following tests are ported from the
# superseded cloud-sandbox availability.py's own test suite (which used the
# now-aliased simulate_tws_t_availability_mask/apply_tws_t_availability_mask
# names and a set-membership algorithm) after confirming, empirically, that
# this module's groupby+shift algorithm agrees with it on every one of the
# 280,961 real Test.csv rows and every one of the 2,154,021 real Train.csv
# rows (0 disagreements; see availability.py's own alias docstring). These
# invariants -- especially per-fold scoping never leaking globally, the most
# important correctness property VAL-001 depends on -- had no equivalent
# anywhere in this file before this port and are not specific to either
# algorithm, so they are exercised directly against the canonical
# simulate_tws_t_masking, with one exception (the alias error-handling test)
# that deliberately exercises apply_tws_t_availability_mask itself, since
# that alias's stricter (index-checked) error behavior is otherwise
# completely untested.
# ---------------------------------------------------------------------------


def _grid_frame(months: int = 4, cells=((-10.0, 20.0), (-10.0, 40.0), (30.0, 20.0), (30.0, 40.0))):
    """One row per (cell, month), months consecutive starting 2020-01."""

    rows = []
    for month_offset in range(months):
        timestamp = pd.Timestamp("2020-01-01") + pd.DateOffset(months=month_offset)
        for latitude, longitude in cells:
            rows.append(
                {
                    "sample_id": f"{timestamp.strftime('%Y%m%d')}_{latitude:g}_{longitude:g}",
                    "time": timestamp.strftime("%Y-%m-%d"),
                    "lat": latitude,
                    "lon": longitude,
                    "TWS_t": float(month_offset) + latitude / 1000.0,
                    "target": float(month_offset) + 1.0,
                }
            )
    return pd.DataFrame(rows)


def test_synthetic_mask_is_false_when_no_row_exists_one_month_earlier() -> None:
    # A single month: nothing can precede it, so every row must be visible.
    # Runs on hand-built synthetic data -- unlike this file's real-data
    # tests above, meaningful even in an environment with no data/raw.
    frame = _grid_frame(months=1)
    mask = simulate_tws_t_masking(frame, id_column="sample_id")
    assert not mask.any()


def test_synthetic_mask_is_true_exactly_when_the_same_cell_has_a_row_one_month_earlier() -> None:
    frame = _grid_frame(months=4)
    mask = simulate_tws_t_masking(frame, id_column="sample_id")
    # Month index 0 (first calendar month present) can never be masked --
    # nothing in this frame precedes it. Months 1-3 always have a same-cell
    # predecessor one month earlier, so they must all be masked.
    month_index = pd.to_datetime(frame["time"]).dt.month - 1
    expected = month_index > 0
    np.testing.assert_array_equal(mask.to_numpy(), expected.to_numpy())
    assert int(mask.sum()) == 4 * 3  # 4 cells x 3 later months


def test_synthetic_mask_is_target_independent() -> None:
    """Changing TWS_t/target values must never change the mask."""

    frame = _grid_frame(months=4)
    baseline = simulate_tws_t_masking(frame, id_column="sample_id")

    mutated = frame.copy()
    mutated["TWS_t"] = np.random.default_rng(0).normal(size=len(mutated))
    mutated["target"] = np.random.default_rng(1).normal(size=len(mutated))
    mutated_mask = simulate_tws_t_masking(mutated, id_column="sample_id")

    pd.testing.assert_series_equal(baseline, mutated_mask)

    # The rule must not even require TWS_t/target columns to exist.
    without_tws = frame.drop(columns=["TWS_t", "target"])
    no_tws_mask = simulate_tws_t_masking(without_tws, id_column="sample_id")
    pd.testing.assert_series_equal(baseline, no_tws_mask)


def test_synthetic_mask_is_scoped_to_the_given_frame_never_global() -> None:
    """Two adjacent folds must not leak into each other's masking.

    Fold A's validation window is months [0, 4); fold B's is months [4, 8) --
    immediately adjacent. Simulating each fold SEPARATELY (the required
    usage) must leave fold B's first month unmasked, exactly like fold A's
    own first month, even though a matching cell exists one month earlier
    globally (in fold A). Simulating across the concatenation of both folds
    at once (the forbidden global usage) would incorrectly mask it. This is
    the single most important correctness property VAL-001/split_freeze.py
    depends on (per-fold, never global, masking) -- it had no test anywhere
    in this file before this port.
    """

    full = _grid_frame(months=8)
    full_time = pd.to_datetime(full["time"])
    fold_a = full.loc[full_time < pd.Timestamp("2020-05-01")].reset_index(drop=True)
    fold_b = full.loc[full_time >= pd.Timestamp("2020-05-01")].reset_index(drop=True)

    mask_a = simulate_tws_t_masking(fold_a, id_column="sample_id")
    mask_b = simulate_tws_t_masking(fold_b, id_column="sample_id")

    fold_b_time = pd.to_datetime(fold_b["time"])
    first_month_of_b = fold_b_time == fold_b_time.min()
    assert not mask_b.loc[first_month_of_b].any(), (
        "fold B's first month must be unmasked when scoped to fold B alone"
    )

    # The forbidden global computation WOULD mask it -- demonstrating the two
    # are genuinely different, not just a style preference.
    global_mask = simulate_tws_t_masking(full, id_column="sample_id")
    global_first_month_of_b = global_mask.loc[full_time.isin(fold_b_time.loc[first_month_of_b])]
    assert global_first_month_of_b.all(), (
        "sanity check: global scoping WOULD (incorrectly) mask fold B's first month"
    )

    # And fold-scoped results, laid end to end, must equal masking each fold
    # separately -- proving the per-fold call sites in split_freeze.py behave
    # as intended.
    assert int(mask_a.sum()) + int(mask_b.sum()) < int(global_mask.sum())


def test_apply_tws_t_availability_mask_alias_never_mutates_the_input_frame() -> None:
    frame = _grid_frame(months=4)
    original = frame.copy(deep=True)
    mask = simulate_tws_t_availability_mask(frame, id_column="sample_id")

    masked = apply_tws_t_availability_mask(frame, mask, tws_column="TWS_t")

    pd.testing.assert_frame_equal(frame, original)
    assert masked is not frame
    assert int(masked["TWS_t"].isna().sum()) == int(mask.sum())
    np.testing.assert_array_equal(masked.loc[mask, "TWS_t"].isna().to_numpy(), True)
    np.testing.assert_array_equal(masked.loc[~mask, "TWS_t"].isna().to_numpy(), False)


def test_apply_tws_t_availability_mask_alias_rejects_missing_column_and_mismatched_index() -> None:
    frame = _grid_frame(months=2)
    mask = simulate_tws_t_availability_mask(frame, id_column="sample_id")

    with pytest.raises(KeyError):
        apply_tws_t_availability_mask(frame, mask, tws_column="NOT_A_COLUMN")

    with pytest.raises(ValueError):
        apply_tws_t_availability_mask(frame, mask.iloc[1:], tws_column="TWS_t")


def test_masked_tws_t_cannot_leak_into_derived_features() -> None:
    """Once TWS_t is hidden, every TWS-derived feature must become NaN too --
    never silently retain the pre-masked numeric value."""

    frame = _grid_frame(months=4)
    frame["SOIL_MOISTURE_t"] = np.linspace(0.1, 0.9, len(frame))
    frame["SPEI_01_t"] = np.linspace(-1.0, 1.0, len(frame))
    frame["SPEI_12_t"] = np.linspace(-0.5, 0.5, len(frame))

    mask = simulate_tws_t_masking(frame, id_column="sample_id")
    assert mask.any() and not mask.all(), "fixture must contain both masked and visible rows"

    masked_frame = apply_recursive_mask(frame, mask.to_numpy(), column="TWS_t")
    schema = infer_schema(masked_frame, id_column="sample_id", target_column="target")
    features = build_features(masked_frame, schema=schema, target_column="target")

    assert "TWS_t" in features.columns
    assert "tws_x_soil_moisture" in features.columns
    assert "soil_moisture_minus_tws" in features.columns

    for column in ("TWS_t", "tws_x_soil_moisture", "soil_moisture_minus_tws"):
        is_nan = features[column].isna().to_numpy()
        np.testing.assert_array_equal(is_nan, mask.to_numpy())

    # Visible rows must still carry a real, finite, non-leaked value.
    visible = ~mask.to_numpy()
    assert np.isfinite(features.loc[visible, "TWS_t"].to_numpy()).all()
