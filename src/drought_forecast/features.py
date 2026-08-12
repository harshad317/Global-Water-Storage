"""Deterministic, target-independent features available at prediction time."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .schema import (
    ID_COLUMN,
    TARGET_COLUMN,
    DatasetSchema,
    extract_spatiotemporal,
    infer_schema,
    is_target_column,
)


def _safe_name(value: object) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(value)).strip("_").lower()
    return cleaned or "feature"


def _spei_horizon(name: str) -> Tuple[int, str]:
    numbers = re.findall(r"\d+", name)
    horizon = int(numbers[-1]) if numbers else 10**9
    return horizon, name.lower()


def _numeric_source_columns(
    frame: pd.DataFrame,
    schema: DatasetSchema,
    target_column: str,
    excluded_targets: Sequence[str],
) -> List[str]:
    excluded = {schema.id_column}
    excluded.update(
        column
        for column in frame.columns
        if is_target_column(column, target_column)
        or any(str(column).lower() == value.lower() for value in excluded_targets)
    )
    # Calendar components are regenerated from the canonical timestamp.  This
    # prevents disagreement between an explicit column and a composite ID.
    for column in (schema.date_column, schema.year_column, schema.month_column):
        if column is not None:
            excluded.add(column)

    return [
        str(column)
        for column in frame.columns
        if str(column) not in excluded
        and (
            pd.api.types.is_numeric_dtype(frame[column].dtype)
            or pd.api.types.is_bool_dtype(frame[column].dtype)
        )
    ]


def build_features(
    frame: pd.DataFrame,
    schema: Optional[DatasetSchema] = None,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    spatial_block_degrees: float = 10.0,
    excluded_target_columns: Sequence[str] = (),
) -> pd.DataFrame:
    """Build a numeric feature matrix without reading target values.

    The builder deliberately does *not* create target encodings,
    climatologies, neighbour labels, lag joins, rolling statistics, or fitted
    imputations.  Such operations require fold-local fitting and a separate
    leakage review.
    """

    if spatial_block_degrees <= 0.0 or spatial_block_degrees > 180.0:
        raise ValueError("spatial_block_degrees must be in (0, 180]")
    resolved = schema or infer_schema(
        frame, id_column=id_column, target_column=target_column
    )
    space_time = extract_spatiotemporal(frame, resolved, strict=True)

    source_columns = _numeric_source_columns(
        frame, resolved, target_column, excluded_target_columns
    )
    features = frame[source_columns].copy()
    for column in features.columns:
        if pd.api.types.is_bool_dtype(features[column].dtype):
            features[column] = features[column].astype(np.int8)

    timestamp = space_time["timestamp"]
    latitude = space_time["latitude"].astype(float)
    longitude = space_time["longitude"].astype(float)
    month = timestamp.dt.month.astype(np.int16)
    year = timestamp.dt.year.astype(np.int32)

    # Stable names and order are part of the feature contract.
    generated = pd.DataFrame(index=frame.index)
    generated["year"] = year
    generated["month"] = month
    generated["month_index"] = (year * 12 + month - 1).astype(np.int32)
    phase = 2.0 * np.pi * (month.astype(float) - 1.0) / 12.0
    generated["month_sin"] = np.sin(phase)
    generated["month_cos"] = np.cos(phase)
    generated["latitude"] = latitude
    generated["longitude"] = longitude

    latitude_radians = np.deg2rad(latitude)
    longitude_radians = np.deg2rad(longitude)
    generated["latitude_sin"] = np.sin(latitude_radians)
    generated["latitude_cos"] = np.cos(latitude_radians)
    generated["longitude_sin"] = np.sin(longitude_radians)
    generated["longitude_cos"] = np.cos(longitude_radians)

    # Clip the closed upper boundary into the final valid bin.
    latitude_for_bin = np.minimum(latitude.to_numpy(), np.nextafter(90.0, -np.inf))
    longitude_for_bin = np.minimum(longitude.to_numpy(), np.nextafter(180.0, -np.inf))
    generated["spatial_lat_bin"] = np.floor(
        (latitude_for_bin + 90.0) / spatial_block_degrees
    ).astype(np.int32)
    generated["spatial_lon_bin"] = np.floor(
        (longitude_for_bin + 180.0) / spatial_block_degrees
    ).astype(np.int32)

    # Generated canonical values replace same-named raw columns rather than
    # creating duplicates.  Other original numeric inputs retain file order.
    for column in generated.columns:
        features[column] = generated[column]

    if resolved.tws_column is not None and resolved.soil_moisture_column is not None:
        tws = pd.to_numeric(frame[resolved.tws_column], errors="coerce")
        soil = pd.to_numeric(frame[resolved.soil_moisture_column], errors="coerce")
        features["tws_x_soil_moisture"] = tws * soil
        features["soil_moisture_minus_tws"] = soil - tws

    available_spei = [
        column
        for column in resolved.spei_columns
        if pd.api.types.is_numeric_dtype(frame[column].dtype)
    ]
    ordered_spei = sorted(available_spei, key=_spei_horizon)
    if len(ordered_spei) >= 2:
        shortest = ordered_spei[0]
        longest = ordered_spei[-1]
        name = f"spei_contrast_{_safe_name(shortest)}_minus_{_safe_name(longest)}"
        features[name] = pd.to_numeric(frame[shortest], errors="coerce") - pd.to_numeric(
            frame[longest], errors="coerce"
        )

    leaked = [column for column in features.columns if is_target_column(column, target_column)]
    leaked.extend(
        column
        for column in features.columns
        if any(column.lower() == target.lower() for target in excluded_target_columns)
    )
    if leaked:
        raise AssertionError(f"Target columns reached the feature matrix: {sorted(set(leaked))}")
    if features.columns.duplicated().any():
        raise ValueError("Feature construction produced duplicate column names")
    return features


class DeterministicFeatureBuilder(BaseEstimator, TransformerMixin):
    """Scikit-learn-compatible wrapper around :func:`build_features`."""

    def __init__(
        self,
        id_column: str = ID_COLUMN,
        target_column: str = TARGET_COLUMN,
        spatial_block_degrees: float = 10.0,
        excluded_target_columns: Sequence[str] = (),
    ) -> None:
        self.id_column = id_column
        self.target_column = target_column
        self.spatial_block_degrees = spatial_block_degrees
        self.excluded_target_columns = excluded_target_columns

    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[Iterable[float]] = None,
    ) -> "DeterministicFeatureBuilder":
        del y
        matrix = build_features(
            X,
            id_column=self.id_column,
            target_column=self.target_column,
            spatial_block_degrees=self.spatial_block_degrees,
            excluded_target_columns=self.excluded_target_columns,
        )
        self.feature_names_in_ = np.asarray(matrix.columns, dtype=object)
        self.n_features_in_ = len(matrix.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("DeterministicFeatureBuilder must be fitted before transform")
        matrix = build_features(
            X,
            id_column=self.id_column,
            target_column=self.target_column,
            spatial_block_degrees=self.spatial_block_degrees,
            excluded_target_columns=self.excluded_target_columns,
        )
        expected = list(self.feature_names_in_)
        missing = [column for column in expected if column not in matrix.columns]
        if missing:
            raise ValueError(f"Transform data is missing fitted features: {missing}")
        return matrix.loc[:, expected]

    def get_feature_names_out(
        self, input_features: Optional[Sequence[str]] = None
    ) -> np.ndarray:
        del input_features
        if not hasattr(self, "feature_names_in_"):
            raise RuntimeError("DeterministicFeatureBuilder must be fitted first")
        return self.feature_names_in_.copy()


build_feature_matrix = build_features

