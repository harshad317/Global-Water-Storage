import numpy as np
import pandas as pd

from drought_forecast.splits import (
    ExpandingWindowSplitter,
    SpatialBlockSplitter,
    assert_chronological_splits,
    assert_spatial_isolation,
    freeze_split_assignments,
    make_expanding_window_splits,
    make_spatial_block_splits,
    make_spatiotemporal_splits,
    split_signature,
    splitter_from_config,
)


def _grid_frame() -> pd.DataFrame:
    rows = []
    coordinates = [(-60.0, -120.0), (-20.0, -40.0), (20.0, 40.0), (60.0, 120.0)]
    for period in range(1, 7):
        for latitude, longitude in coordinates:
            rows.append(
                {
                    "ID": f"2023{period:02d}01_{latitude:g}_{longitude:g}",
                    "TWS_t": float(period),
                }
            )
    # Deliberately unsorted input proves the split is based on time, not row order.
    return pd.DataFrame(rows).sample(frac=1.0, random_state=7).reset_index(drop=True)


def test_expanding_splits_are_strictly_chronological_and_deterministic() -> None:
    frame = _grid_frame()
    first = make_expanding_window_splits(frame, n_splits=2)
    second = make_expanding_window_splits(frame, n_splits=2)

    assert_chronological_splits(frame, first)
    assert len(first) == 2
    for (train_a, valid_a), (train_b, valid_b) in zip(first, second):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(valid_a, valid_b)


def test_spatial_folds_never_share_a_block() -> None:
    frame = _grid_frame()
    splits = make_spatial_block_splits(frame, n_splits=2, block_degrees=30.0)

    assert_spatial_isolation(frame, splits, block_degrees=30.0)
    validation_rows = np.concatenate([validation for _, validation in splits])
    assert sorted(validation_rows.tolist()) == list(range(len(frame)))


def test_combined_splits_enforce_time_and_space() -> None:
    frame = _grid_frame()
    splits = make_spatiotemporal_splits(
        frame, n_splits=2, block_degrees=30.0
    )

    assert_chronological_splits(frame, splits)
    assert_spatial_isolation(frame, splits, block_degrees=30.0)


def test_frozen_assignments_have_stable_signature() -> None:
    frame = _grid_frame()
    splits = make_expanding_window_splits(frame, n_splits=2)
    assignments = freeze_split_assignments(frame, splits)

    assert list(assignments.columns) == ["fold", "role", "row_position", "ID"]
    assert split_signature(assignments) == split_signature(assignments.copy())


def test_checked_in_strategy_names_are_accepted() -> None:
    expanding = splitter_from_config(
        {"split": {"strategy": "expanding_time", "n_splits": 2, "time_column": "auto"}}
    )
    spatial = splitter_from_config(
        {
            "split": {
                "strategy": "spatial_group",
                "n_splits": 2,
                "latitude_block_degrees": 30,
                "longitude_block_degrees": 30,
            }
        }
    )

    assert isinstance(expanding, ExpandingWindowSplitter)
    assert isinstance(spatial, SpatialBlockSplitter)
