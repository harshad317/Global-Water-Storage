"""Deterministic chronology-aware and geography-aware validation splits."""

from __future__ import annotations

import hashlib
from typing import Any, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

from .schema import ID_COLUMN, DatasetSchema, extract_spatiotemporal, infer_schema


IndexSplit = Tuple[np.ndarray, np.ndarray]


def _time_values(
    frame: pd.DataFrame,
    date_column: Optional[str] = None,
    id_column: str = ID_COLUMN,
) -> pd.Series:
    if date_column is not None:
        schema = infer_schema(frame, id_column=id_column)
        schema = DatasetSchema(
            id_column=schema.id_column,
            target_column=schema.target_column,
            date_column=date_column,
            year_column=schema.year_column,
            month_column=schema.month_column,
            latitude_column=schema.latitude_column,
            longitude_column=schema.longitude_column,
            tws_column=schema.tws_column,
            soil_moisture_column=schema.soil_moisture_column,
            spei_columns=schema.spei_columns,
            feature_columns=schema.feature_columns,
        )
        values = extract_spatiotemporal(frame, schema=schema)["timestamp"]
    else:
        values = extract_spatiotemporal(frame, strict=True)["timestamp"]
    if values.isna().any():
        raise ValueError("Time values cannot be missing when constructing validation splits")
    return values


def make_expanding_window_splits(
    frame: pd.DataFrame,
    n_splits: int = 5,
    date_column: Optional[str] = None,
    id_column: str = ID_COLUMN,
    min_train_periods: Optional[int] = None,
    validation_periods: Optional[int] = None,
    gap: int = 0,
) -> List[IndexSplit]:
    """Split sorted unique time steps into expanding-train, future-validation folds."""

    if n_splits < 1:
        raise ValueError("n_splits must be at least 1")
    if gap < 0:
        raise ValueError("gap cannot be negative")
    if min_train_periods is not None and min_train_periods < 1:
        raise ValueError("min_train_periods must be positive")
    if validation_periods is not None and validation_periods < 1:
        raise ValueError("validation_periods must be positive")

    times = _time_values(frame, date_column=date_column, id_column=id_column)
    unique_times = np.sort(times.unique())
    n_periods = len(unique_times)

    if validation_periods is not None:
        validation_total = n_splits * validation_periods
        default_train = n_periods - validation_total
        first_validation = min_train_periods if min_train_periods is not None else default_train
        if first_validation + validation_total > n_periods:
            raise ValueError("Not enough unique time periods for the requested split geometry")
        validation_chunks = [
            unique_times[
                first_validation + fold * validation_periods :
                first_validation + (fold + 1) * validation_periods
            ]
            for fold in range(n_splits)
        ]
    else:
        first_validation = (
            min_train_periods
            if min_train_periods is not None
            else max(1, n_periods // (n_splits + 1))
        )
        remaining = unique_times[first_validation:]
        validation_chunks = list(np.array_split(remaining, n_splits))

    if first_validation < 1 or any(len(chunk) == 0 for chunk in validation_chunks):
        raise ValueError(
            f"Need more than {n_splits} usable unique time periods; found {n_periods}"
        )

    time_array = times.to_numpy()
    splits: List[IndexSplit] = []
    for validation_times in validation_chunks:
        validation_start = int(np.searchsorted(unique_times, validation_times[0]))
        train_stop = validation_start - gap
        if train_stop < 1:
            raise ValueError("The requested gap leaves a fold without training periods")
        training_times = unique_times[:train_stop]
        train_index = np.flatnonzero(np.isin(time_array, training_times))
        validation_index = np.flatnonzero(np.isin(time_array, validation_times))
        if len(train_index) == 0 or len(validation_index) == 0:
            raise ValueError("Every fold must have non-empty training and validation rows")
        if times.iloc[train_index].max() >= times.iloc[validation_index].min():
            raise AssertionError("Chronological split invariant was violated")
        splits.append((train_index, validation_index))
    return splits


class ExpandingWindowSplitter(BaseCrossValidator):
    """Scikit-learn splitter whose validation observations are strictly later."""

    def __init__(
        self,
        n_splits: int = 5,
        date_column: Optional[str] = None,
        id_column: str = ID_COLUMN,
        min_train_periods: Optional[int] = None,
        validation_periods: Optional[int] = None,
        gap: int = 0,
    ) -> None:
        self.n_splits = n_splits
        self.date_column = date_column
        self.id_column = id_column
        self.min_train_periods = min_train_periods
        self.validation_periods = validation_periods
        self.gap = gap

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[Sequence[float]] = None,
        groups: Optional[Sequence[object]] = None,
    ) -> Iterator[IndexSplit]:
        del y, groups
        yield from make_expanding_window_splits(
            X,
            n_splits=self.n_splits,
            date_column=self.date_column,
            id_column=self.id_column,
            min_train_periods=self.min_train_periods,
            validation_periods=self.validation_periods,
            gap=self.gap,
        )

    def get_n_splits(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[Sequence[float]] = None,
        groups: Optional[Sequence[object]] = None,
    ) -> int:
        del X, y, groups
        return self.n_splits


def spatial_block_labels(
    frame: pd.DataFrame,
    block_degrees: float = 10.0,
    id_column: str = ID_COLUMN,
) -> pd.Series:
    """Return stable coarse-grid labels derived only from coordinates."""

    if block_degrees <= 0.0 or block_degrees > 180.0:
        raise ValueError("block_degrees must be in (0, 180]")
    coordinates = extract_spatiotemporal(
        frame, schema=infer_schema(frame, id_column=id_column), strict=True
    )
    latitude = np.minimum(
        coordinates["latitude"].to_numpy(dtype=float), np.nextafter(90.0, -np.inf)
    )
    longitude = np.minimum(
        coordinates["longitude"].to_numpy(dtype=float), np.nextafter(180.0, -np.inf)
    )
    lat_bin = np.floor((latitude + 90.0) / block_degrees).astype(int)
    lon_bin = np.floor((longitude + 180.0) / block_degrees).astype(int)
    labels = [f"{lat_value}:{lon_value}" for lat_value, lon_value in zip(lat_bin, lon_bin)]
    return pd.Series(labels, index=frame.index, name="spatial_block", dtype="string")


def _balanced_group_folds(groups: Sequence[object], n_splits: int) -> List[set]:
    group_series = pd.Series(list(groups), dtype="string")
    if group_series.isna().any():
        raise ValueError("Spatial groups cannot be missing")
    counts = group_series.value_counts(sort=False)
    if len(counts) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct spatial blocks; found {len(counts)}"
        )
    ordered = sorted(counts.items(), key=lambda item: (-int(item[1]), str(item[0])))
    fold_groups = [set() for _ in range(n_splits)]
    loads = [0 for _ in range(n_splits)]
    for group, count in ordered:
        fold = min(range(n_splits), key=lambda index: (loads[index], index))
        fold_groups[fold].add(str(group))
        loads[fold] += int(count)
    return fold_groups


def make_spatial_block_splits(
    frame: pd.DataFrame,
    n_splits: int = 5,
    block_degrees: float = 10.0,
    id_column: str = ID_COLUMN,
    groups: Optional[Sequence[object]] = None,
) -> List[IndexSplit]:
    """Create deterministic folds with no coarse spatial block in both sides."""

    if n_splits < 2:
        raise ValueError("Spatial validation requires at least two folds")
    labels = (
        pd.Series(list(groups), index=frame.index, dtype="string")
        if groups is not None
        else spatial_block_labels(frame, block_degrees=block_degrees, id_column=id_column)
    )
    if len(labels) != len(frame):
        raise ValueError("groups must have one value per row")
    fold_groups = _balanced_group_folds(labels.tolist(), n_splits)
    label_array = labels.astype(str).to_numpy()
    splits: List[IndexSplit] = []
    for held_out in fold_groups:
        validation_index = np.flatnonzero(np.isin(label_array, list(held_out)))
        train_index = np.flatnonzero(~np.isin(label_array, list(held_out)))
        if len(train_index) == 0 or len(validation_index) == 0:
            raise ValueError("Every spatial fold must have non-empty train and validation rows")
        if set(label_array[train_index]) & set(label_array[validation_index]):
            raise AssertionError("Spatial block isolation invariant was violated")
        splits.append((train_index, validation_index))
    return splits


class SpatialBlockSplitter(BaseCrossValidator):
    """Scikit-learn compatible deterministic spatial stress splitter."""

    def __init__(
        self,
        n_splits: int = 5,
        block_degrees: float = 10.0,
        id_column: str = ID_COLUMN,
    ) -> None:
        self.n_splits = n_splits
        self.block_degrees = block_degrees
        self.id_column = id_column

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[Sequence[float]] = None,
        groups: Optional[Sequence[object]] = None,
    ) -> Iterator[IndexSplit]:
        del y
        yield from make_spatial_block_splits(
            X,
            n_splits=self.n_splits,
            block_degrees=self.block_degrees,
            id_column=self.id_column,
            groups=groups,
        )

    def get_n_splits(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[Sequence[float]] = None,
        groups: Optional[Sequence[object]] = None,
    ) -> int:
        del X, y, groups
        return self.n_splits


def make_spatiotemporal_splits(
    frame: pd.DataFrame,
    n_splits: int = 5,
    date_column: Optional[str] = None,
    id_column: str = ID_COLUMN,
    min_train_periods: Optional[int] = None,
    validation_periods: Optional[int] = None,
    gap: int = 0,
    block_degrees: float = 10.0,
) -> List[IndexSplit]:
    """Pair future windows with held-out spatial blocks for a severe stress test."""

    chronological = make_expanding_window_splits(
        frame,
        n_splits=n_splits,
        date_column=date_column,
        id_column=id_column,
        min_train_periods=min_train_periods,
        validation_periods=validation_periods,
        gap=gap,
    )
    labels = spatial_block_labels(frame, block_degrees=block_degrees, id_column=id_column)
    held_out_folds = _balanced_group_folds(labels.tolist(), n_splits)
    label_array = labels.astype(str).to_numpy()
    combined: List[IndexSplit] = []
    for (time_train, time_validation), held_out in zip(chronological, held_out_folds):
        is_held_out = np.isin(label_array, list(held_out))
        train_index = time_train[~is_held_out[time_train]]
        validation_index = time_validation[is_held_out[time_validation]]
        if len(train_index) == 0 or len(validation_index) == 0:
            raise ValueError(
                "Spatiotemporal fold is empty; use fewer/larger spatial blocks or time folds"
            )
        if set(label_array[train_index]) & set(label_array[validation_index]):
            raise AssertionError("Spatiotemporal spatial isolation invariant was violated")
        combined.append((train_index, validation_index))
    assert_chronological_splits(
        frame, combined, date_column=date_column, id_column=id_column
    )
    return combined


class SpatiotemporalSplitter(BaseCrossValidator):
    """Combined future-time and unseen-block stress-test splitter."""

    def __init__(
        self,
        n_splits: int = 5,
        date_column: Optional[str] = None,
        id_column: str = ID_COLUMN,
        min_train_periods: Optional[int] = None,
        validation_periods: Optional[int] = None,
        gap: int = 0,
        block_degrees: float = 10.0,
    ) -> None:
        self.n_splits = n_splits
        self.date_column = date_column
        self.id_column = id_column
        self.min_train_periods = min_train_periods
        self.validation_periods = validation_periods
        self.gap = gap
        self.block_degrees = block_degrees

    def split(
        self,
        X: pd.DataFrame,
        y: Optional[Sequence[float]] = None,
        groups: Optional[Sequence[object]] = None,
    ) -> Iterator[IndexSplit]:
        del y, groups
        yield from make_spatiotemporal_splits(
            X,
            n_splits=self.n_splits,
            date_column=self.date_column,
            id_column=self.id_column,
            min_train_periods=self.min_train_periods,
            validation_periods=self.validation_periods,
            gap=self.gap,
            block_degrees=self.block_degrees,
        )

    def get_n_splits(
        self,
        X: Optional[pd.DataFrame] = None,
        y: Optional[Sequence[float]] = None,
        groups: Optional[Sequence[object]] = None,
    ) -> int:
        del X, y, groups
        return self.n_splits


def assert_chronological_splits(
    frame: pd.DataFrame,
    splits: Sequence[IndexSplit],
    date_column: Optional[str] = None,
    id_column: str = ID_COLUMN,
) -> None:
    """Raise if any validation timestamp is not strictly after its training data."""

    times = _time_values(frame, date_column=date_column, id_column=id_column)
    for fold, (train_index, validation_index) in enumerate(splits):
        if len(train_index) == 0 or len(validation_index) == 0:
            raise AssertionError(f"Fold {fold} is empty")
        if times.iloc[train_index].max() >= times.iloc[validation_index].min():
            raise AssertionError(f"Fold {fold} is not strictly chronological")


def assert_spatial_isolation(
    frame: pd.DataFrame,
    splits: Sequence[IndexSplit],
    block_degrees: float = 10.0,
    id_column: str = ID_COLUMN,
) -> None:
    """Raise if a coarse spatial block occurs on both sides of any fold."""

    labels = spatial_block_labels(frame, block_degrees=block_degrees, id_column=id_column)
    for fold, (train_index, validation_index) in enumerate(splits):
        overlap = set(labels.iloc[train_index]) & set(labels.iloc[validation_index])
        if overlap:
            raise AssertionError(f"Fold {fold} shares {len(overlap)} spatial blocks")


def freeze_split_assignments(
    frame: pd.DataFrame,
    splits: Sequence[IndexSplit],
    id_column: str = ID_COLUMN,
) -> pd.DataFrame:
    """Represent reusable folds in an explicit long table keyed by ID."""

    schema = infer_schema(frame, id_column=id_column)
    records = []
    for fold, (train_index, validation_index) in enumerate(splits):
        for role, positions in (("train", train_index), ("validation", validation_index)):
            for position in positions:
                records.append(
                    {
                        "fold": fold,
                        "role": role,
                        "row_position": int(position),
                        "ID": str(frame.iloc[int(position)][schema.id_column]),
                    }
                )
    return pd.DataFrame.from_records(
        records, columns=["fold", "role", "row_position", "ID"]
    )


def split_signature(assignments: pd.DataFrame) -> str:
    """Hash frozen assignments so experiment records can prove split identity."""

    required = ["fold", "role", "row_position", "ID"]
    if list(assignments.columns) != required:
        raise ValueError(f"Assignments must have ordered columns {required}")
    payload = assignments.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _auto_as_none(value: object) -> Optional[Any]:
    if value is None or (isinstance(value, str) and value.strip().lower() == "auto"):
        return None
    return value


def splitter_from_config(config: Mapping[str, Any]) -> BaseCrossValidator:
    """Create a supported splitter from the repository's YAML mapping.

    Accepted strategy names intentionally match the checked-in configs:
    ``expanding_time`` and ``spatial_group``.  ``spatiotemporal`` is available
    for a later human-approved mixed-geometry configuration.
    """

    section_value = config.get("split", config)
    if not isinstance(section_value, Mapping):
        raise TypeError("split configuration must be a mapping")
    section = dict(section_value)
    strategy = str(section.get("strategy", "expanding_time")).strip().lower()
    n_splits = int(section.get("n_splits", 5))
    id_column = str(section.get("id_column", ID_COLUMN))

    if strategy in {"expanding_time", "expanding_window", "time"}:
        time_column = _auto_as_none(section.get("time_column"))
        minimum = _auto_as_none(section.get("minimum_train_steps"))
        validation = _auto_as_none(section.get("validation_steps"))
        return ExpandingWindowSplitter(
            n_splits=n_splits,
            date_column=None if time_column is None else str(time_column),
            id_column=id_column,
            min_train_periods=None if minimum is None else int(minimum),
            validation_periods=None if validation is None else int(validation),
            gap=int(section.get("gap_steps", 0)),
        )

    latitude_block = float(section.get("latitude_block_degrees", 10.0))
    longitude_block = float(section.get("longitude_block_degrees", latitude_block))
    if not np.isclose(latitude_block, longitude_block):
        raise ValueError(
            "This deterministic splitter currently requires equal latitude and longitude blocks"
        )
    if strategy in {"spatial_group", "spatial_block", "spatial"}:
        return SpatialBlockSplitter(
            n_splits=n_splits,
            block_degrees=latitude_block,
            id_column=id_column,
        )
    if strategy in {"spatiotemporal", "space_time", "spatial_time"}:
        time_column = _auto_as_none(section.get("time_column"))
        minimum = _auto_as_none(section.get("minimum_train_steps"))
        validation = _auto_as_none(section.get("validation_steps"))
        return SpatiotemporalSplitter(
            n_splits=n_splits,
            date_column=None if time_column is None else str(time_column),
            id_column=id_column,
            min_train_periods=None if minimum is None else int(minimum),
            validation_periods=None if validation is None else int(validation),
            gap=int(section.get("gap_steps", 0)),
            block_degrees=latitude_block,
        )
    raise ValueError(
        f"Unknown split strategy {strategy!r}; expected expanding_time or spatial_group"
    )


def make_splits(frame: pd.DataFrame, config: Mapping[str, Any]) -> List[IndexSplit]:
    """Construct all folds from a YAML-compatible split configuration."""

    return list(splitter_from_config(config).split(frame))


build_splits = make_splits
