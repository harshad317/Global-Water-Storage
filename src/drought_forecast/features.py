"""Deterministic, target-independent features available at prediction time."""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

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
    """Return the raw, numeric columns eligible to enter the feature matrix.

    ``DatasetSchema.feature_columns`` (from ``infer_schema``) is the single
    authoritative allowlist: it already excludes the ID column, every
    target-name alias, and anything declared via configs/data.yaml's
    ``schema.expected_test_only_columns`` (e.g. ``TWS_t_masked``) -- so a raw
    column outside it can never reach the model, regardless of dtype. The
    id/target checks below are kept as a second, independent layer in case a
    caller ever builds a ``DatasetSchema`` by hand instead of via
    ``infer_schema``.
    """

    allowed = set(schema.feature_columns)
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
        if str(column) in allowed
        and str(column) not in excluded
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

    # A calendar/spatial derived value may only become an output feature when
    # its underlying named raw source column is itself an allowed feature.
    # extract_spatiotemporal resolves date/year/month/latitude/longitude
    # independently of exclude_columns (same class of gap as the TWS/soil and
    # SPEI-contrast gates below), so without this check an excluded column
    # could still shape year/month/.../latitude/longitude/... values even
    # while correctly absent as a raw passthrough column. A value produced
    # via composite-ID decomposition (no explicit source column at all,
    # mirroring extract_spatiotemporal's own fallback branching exactly) is
    # never gated: the ID column's absence from feature_columns means "do
    # not use the literal ID string as a feature", not "information encoded
    # in the ID is forbidden" -- parse_composite_ids exists specifically to
    # make that information usable when no explicit column is present. For
    # the real official schema (explicit time/lat/lon, none excluded today)
    # every branch below evaluates True, so behavior is unchanged.
    if resolved.date_column is not None:
        time_source_allowed = resolved.date_column in resolved.feature_columns
    elif resolved.year_column is not None and resolved.month_column is not None:
        time_source_allowed = (
            resolved.year_column in resolved.feature_columns
            and resolved.month_column in resolved.feature_columns
        )
    else:
        time_source_allowed = True
    latitude_source_allowed = (
        resolved.latitude_column is None
        or resolved.latitude_column in resolved.feature_columns
    )
    longitude_source_allowed = (
        resolved.longitude_column is None
        or resolved.longitude_column in resolved.feature_columns
    )

    # Stable names and order are part of the feature contract.
    generated = pd.DataFrame(index=frame.index)
    if time_source_allowed:
        generated["year"] = year
        generated["month"] = month
        generated["month_index"] = (year * 12 + month - 1).astype(np.int32)
        phase = 2.0 * np.pi * (month.astype(float) - 1.0) / 12.0
        generated["month_sin"] = np.sin(phase)
        generated["month_cos"] = np.cos(phase)
    if latitude_source_allowed:
        generated["latitude"] = latitude
    if longitude_source_allowed:
        generated["longitude"] = longitude

    latitude_radians = np.deg2rad(latitude)
    longitude_radians = np.deg2rad(longitude)
    if latitude_source_allowed:
        generated["latitude_sin"] = np.sin(latitude_radians)
        generated["latitude_cos"] = np.cos(latitude_radians)
    if longitude_source_allowed:
        generated["longitude_sin"] = np.sin(longitude_radians)
        generated["longitude_cos"] = np.cos(longitude_radians)

    # Clip the closed upper boundary into the final valid bin.
    latitude_for_bin = np.minimum(latitude.to_numpy(), np.nextafter(90.0, -np.inf))
    longitude_for_bin = np.minimum(longitude.to_numpy(), np.nextafter(180.0, -np.inf))
    if latitude_source_allowed:
        generated["spatial_lat_bin"] = np.floor(
            (latitude_for_bin + 90.0) / spatial_block_degrees
        ).astype(np.int32)
    if longitude_source_allowed:
        generated["spatial_lon_bin"] = np.floor(
            (longitude_for_bin + 180.0) / spatial_block_degrees
        ).astype(np.int32)

    # Generated canonical values replace same-named raw columns rather than
    # creating duplicates.  Other original numeric inputs retain file order.
    for column in generated.columns:
        features[column] = generated[column]

    # Both interaction inputs and every SPEI-contrast input must themselves be
    # allowed features (DatasetSchema.feature_columns).  infer_schema resolves
    # tws_column/soil_moisture_column/spei_columns independently of
    # exclude_columns -- they are structural role lookups, not allowlist
    # membership tests -- so without this gate a column declared unsafe (e.g.
    # a masked/leaky variant) could still shape a derived feature's *value*
    # even while correctly absent as a raw passthrough column.
    if (
        resolved.tws_column is not None
        and resolved.soil_moisture_column is not None
        and resolved.tws_column in resolved.feature_columns
        and resolved.soil_moisture_column in resolved.feature_columns
    ):
        tws = pd.to_numeric(frame[resolved.tws_column], errors="coerce")
        soil = pd.to_numeric(frame[resolved.soil_moisture_column], errors="coerce")
        features["tws_x_soil_moisture"] = tws * soil
        features["soil_moisture_minus_tws"] = soil - tws

    available_spei = [
        column
        for column in resolved.spei_columns
        if column in resolved.feature_columns
        and pd.api.types.is_numeric_dtype(frame[column].dtype)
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

    # Defense in depth: independently confirm that no raw input column
    # outside DatasetSchema.feature_columns reached the output, even if a
    # future change to this function stops routing everything through
    # source_columns above.  Columns generated below (calendar, spherical,
    # spatial-block, interaction, and SPEI-contrast columns) hold freshly
    # computed values, not raw pass-through, even on the rare occasion their
    # name coincides with a raw column (e.g. a raw "latitude" column is
    # legitimately replaced by the regenerated canonical value) -- so those
    # names are exempt from this check.
    computed_columns = (
        set(generated.columns)
        | {"tws_x_soil_moisture", "soil_moisture_minus_tws"}
        | {column for column in features.columns if str(column).startswith("spei_contrast_")}
    )
    disallowed_raw = [
        column
        for column in features.columns
        if column in frame.columns
        and column not in resolved.feature_columns
        and column not in computed_columns
    ]
    if disallowed_raw:
        raise AssertionError(
            "Raw column(s) outside DatasetSchema.feature_columns reached the feature "
            f"matrix: {sorted(set(disallowed_raw))}"
        )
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


_GENERATED_FEATURE_FAMILIES: Mapping[str, List[str]] = {
    "add_calendar": ["year", "month", "month_index"],
    "add_cyclical_month": ["month_sin", "month_cos"],
    "add_spherical_coordinates": [
        "latitude_sin",
        "latitude_cos",
        "longitude_sin",
        "longitude_cos",
    ],
    "add_spatial_blocks": ["spatial_lat_bin", "spatial_lon_bin"],
    "add_soil_tws_interactions": [
        "tws_x_soil_moisture",
        "soil_moisture_minus_tws",
    ],
}


def select_configured_feature_columns(
    features: pd.DataFrame, feature_config: Mapping[str, Any]
) -> pd.DataFrame:
    """Apply ``features.add_*``/``numeric_columns`` config filters to one
    already-built (:func:`build_features`) matrix.

    Single-frame, side-effect-free selection logic shared by two callers that
    must never silently drift apart on which columns a model actually sees:
    ``experiment._build_feature_frames`` (the bulk Train/Test builder, called
    once per experiment) and ``drought_forecast.recursive``'s
    per-timestamp-batch builder (Phase 2/BASE-005, called once per rollout
    batch after causal ``TWS_t`` substitution). Both must resolve a config's
    family flags (``add_calendar``, ``add_soil_tws_interactions``, ...) and
    ``numeric_columns`` allowlist identically, or a recursively-built batch
    frame could carry different columns than the estimator was fit on. Lives
    here (not in ``experiment.py``) so both ``experiment.py`` and
    ``recursive.py`` can import it without either module depending on the
    other.
    """

    drop_columns: List[str] = []
    for flag, columns in _GENERATED_FEATURE_FAMILIES.items():
        if feature_config.get(flag, True) is False:
            drop_columns.extend(columns)
    if feature_config.get("add_spei_contrasts", True) is False:
        drop_columns.extend(
            column for column in features.columns if column.startswith("spei_contrast_")
        )
    features = features.drop(columns=drop_columns, errors="ignore")

    numeric_columns = feature_config.get("numeric_columns", "auto")
    if isinstance(numeric_columns, (list, tuple)):
        generated = {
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
        }
        generated.update(
            column for column in features.columns if column.startswith("spei_contrast_")
        )
        requested = {str(column) for column in numeric_columns}
        keep = [
            column for column in features.columns if column in requested or column in generated
        ]
        features = features.loc[:, keep]
    return features


build_feature_matrix = build_features

