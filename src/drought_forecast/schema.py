"""Schema discovery and validation for competition data.

The competition data is gated and its public description has changed over
time.  This module therefore avoids baking in a long list of exact feature
columns.  It only assumes that observations have a stable identifier and that
training labels, when present, are named ``Target`` (case-insensitively).
Spatiotemporal fields may be explicit or encoded in IDs such as
``20240115_-12.5_130.25``.

That eight-digit ``YYYYMMDD`` composite-ID form was an unverified assumption
during earlier development. A real-data audit (2026-08-12) confirmed every
Train/Test ID uses ``YYYYMMDD_latitude_longitude`` and that the encoded
date/lat/lon agree with the explicit ``time``/``lat``/``lon`` columns present
in the real files (see ``drought_forecast.data``'s ID-geometry cross-check,
run automatically by the inspector, and ``docs/data_contract.md``'s Example
ID values / Notes sections for the generated, per-run evidence). Do not
further widen or change ``_COMPOSITE_ID`` without the same kind of confirmed,
cited evidence -- guessing at ID semantics is exactly what ``AGENTS.md``
forbids.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


ID_COLUMN = "ID"
TARGET_COLUMN = "Target"


class SchemaError(ValueError):
    """Raised when an input table cannot satisfy the data contract."""


_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_COMPOSITE_ID = re.compile(
    rf"^(?P<period>\d{{8}})_(?P<latitude>{_NUMBER})_(?P<longitude>{_NUMBER})$"
)


def _normalize_name(name: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).strip().lower())


_ALIASES = {
    "id": ("id", "row_id", "sample_id", "observation_id"),
    "target": ("target", "label", "tws_t_plus_1", "tws_next", "next_tws"),
    "date": ("date", "timestamp", "time", "year_month", "yyyymm"),
    "year": ("year",),
    "month": ("month",),
    "latitude": ("latitude", "lat", "y_coord", "y_coordinate"),
    "longitude": ("longitude", "lon", "lng", "long", "x_coord", "x_coordinate"),
    "tws": ("tws_t", "tws", "total_water_storage_t", "total_water_storage"),
    "soil": ("soil_moisture_t", "soil_moisture", "soilmoisture_t", "soilmoisture"),
}


def _find_column(
    columns: Sequence[object],
    role: str,
    preferred: Optional[str] = None,
) -> Optional[str]:
    """Find a column by an explicit name and then a conservative alias list."""

    names = [str(column) for column in columns]
    normalized: Mapping[str, List[str]] = {}
    mutable = {}
    for name in names:
        mutable.setdefault(_normalize_name(name), []).append(name)
    normalized = mutable

    if preferred is not None:
        exact = [name for name in names if name == preferred]
        if exact:
            return exact[0]
        matches = normalized.get(_normalize_name(preferred), [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise SchemaError(
                f"Ambiguous {role} column {preferred!r}: matching columns are {matches}"
            )

    for alias in _ALIASES[role]:
        matches = normalized.get(_normalize_name(alias), [])
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise SchemaError(f"Ambiguous {role} columns for alias {alias!r}: {matches}")
    return None


@dataclass(frozen=True)
class CompositeId:
    """The time and grid cell encoded in one competition identifier."""

    raw_id: str
    timestamp: pd.Timestamp
    latitude: float
    longitude: float

    @property
    def year(self) -> int:
        return int(self.timestamp.year)

    @property
    def month(self) -> int:
        return int(self.timestamp.month)

    @property
    def day(self) -> int:
        return int(self.timestamp.day)


def parse_composite_id(value: object) -> CompositeId:
    """Parse ``YYYYMMDD_latitude_longitude`` and validate calendar/coordinate bounds."""

    if pd.isna(value):
        raise SchemaError("Composite ID cannot be missing")
    raw = str(value).strip()
    match = _COMPOSITE_ID.fullmatch(raw)
    if match is None:
        raise SchemaError(
            f"Invalid composite ID {raw!r}; expected YYYYMMDD_latitude_longitude"
        )

    period = match.group("period")
    try:
        timestamp = pd.Timestamp(
            year=int(period[:4]), month=int(period[4:6]), day=int(period[6:8])
        )
    except ValueError as exc:
        raise SchemaError(f"Invalid calendar date in composite ID {raw!r}") from exc

    latitude = float(match.group("latitude"))
    longitude = float(match.group("longitude"))
    if not np.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
        raise SchemaError(f"Latitude outside [-90, 90] in composite ID {raw!r}")
    if not np.isfinite(longitude) or not -180.0 <= longitude <= 180.0:
        raise SchemaError(f"Longitude outside [-180, 180] in composite ID {raw!r}")
    return CompositeId(raw, timestamp, latitude, longitude)


def parse_composite_ids(values: Iterable[object]) -> pd.DataFrame:
    """Vector-friendly composite-ID parser with useful row-level errors."""

    if isinstance(values, pd.Series):
        index = values.index
        items = values.tolist()
    else:
        items = list(values)
        index = pd.RangeIndex(len(items))

    parsed: List[CompositeId] = []
    for position, value in enumerate(items):
        try:
            parsed.append(parse_composite_id(value))
        except SchemaError as exc:
            raise SchemaError(f"Could not parse ID at position {position}: {exc}") from exc

    return pd.DataFrame(
        {
            "ID": [item.raw_id for item in parsed],
            "timestamp": pd.DatetimeIndex([item.timestamp for item in parsed]),
            "year": [item.year for item in parsed],
            "month": [item.month for item in parsed],
            "day": [item.day for item in parsed],
            "latitude": [item.latitude for item in parsed],
            "longitude": [item.longitude for item in parsed],
        },
        index=index,
    )


@dataclass(frozen=True)
class DatasetSchema:
    """Resolved semantic roles for one DataFrame."""

    id_column: str
    target_column: Optional[str]
    date_column: Optional[str]
    year_column: Optional[str]
    month_column: Optional[str]
    latitude_column: Optional[str]
    longitude_column: Optional[str]
    tws_column: Optional[str]
    soil_moisture_column: Optional[str]
    spei_columns: Tuple[str, ...]
    feature_columns: Tuple[str, ...]


def is_target_column(name: object, target_column: str = TARGET_COLUMN) -> bool:
    """Return whether a name denotes a one-step label rather than an input."""

    normalized = _normalize_name(name)
    known = {_normalize_name(target_column)}
    known.update(_normalize_name(alias) for alias in _ALIASES["target"])
    return normalized in known


def infer_schema(
    frame: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    require_target: bool = False,
    exclude_columns: Sequence[str] = (),
) -> DatasetSchema:
    """Infer column roles without assuming a fixed downloaded schema.

    ``exclude_columns`` names columns that must never appear in
    ``feature_columns`` even though they are present in ``frame`` -- e.g. a
    test-only masking indicator declared safe via ``configs/data.yaml``'s
    ``schema.expected_test_only_columns`` (see ``docs/leakage_policy.md``'s
    "Confirmed official semantics" section). Matching is case-insensitive.
    A name with no matching column in this particular frame is silently
    ignored, so the same list can be passed for both Train and Test even
    though the column may only exist in one of them.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
        raise SchemaError(f"Duplicate column names are not allowed: {duplicates}")

    resolved_id = _find_column(frame.columns, "id", preferred=id_column)
    if resolved_id is None:
        raise SchemaError(f"No identifier column found (expected {id_column!r})")

    resolved_target = _find_column(frame.columns, "target", preferred=target_column)
    if require_target and resolved_target is None:
        raise SchemaError(f"No target column found (expected {target_column!r})")

    date_column_found = _find_column(frame.columns, "date")
    year_column = _find_column(frame.columns, "year")
    month_column = _find_column(frame.columns, "month")
    latitude_column = _find_column(frame.columns, "latitude")
    longitude_column = _find_column(frame.columns, "longitude")
    tws_column = _find_column(frame.columns, "tws")
    soil_column = _find_column(frame.columns, "soil")
    spei_columns = tuple(
        str(column)
        for column in frame.columns
        if _normalize_name(column).startswith("spei")
    )

    excluded = {resolved_id}
    excluded.update(str(column) for column in frame.columns if is_target_column(column, target_column))
    if exclude_columns:
        declared = {str(name).lower() for name in exclude_columns}
        excluded.update(str(column) for column in frame.columns if str(column).lower() in declared)
    feature_columns = tuple(str(column) for column in frame.columns if str(column) not in excluded)

    return DatasetSchema(
        id_column=resolved_id,
        target_column=resolved_target,
        date_column=date_column_found,
        year_column=year_column,
        month_column=month_column,
        latitude_column=latitude_column,
        longitude_column=longitude_column,
        tws_column=tws_column,
        soil_moisture_column=soil_column,
        spei_columns=spei_columns,
        feature_columns=feature_columns,
    )


def _parse_time_values(values: pd.Series) -> pd.Series:
    """Parse datetimes while treating six-digit numbers as YYYYMM, not nanoseconds."""

    strings = values.astype("string").str.strip()
    six_digit = strings.str.fullmatch(r"\d{6}", na=False)
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    if six_digit.any():
        parsed.loc[six_digit] = pd.to_datetime(
            strings.loc[six_digit], format="%Y%m", errors="coerce"
        )
    if (~six_digit).any():
        parsed.loc[~six_digit] = pd.to_datetime(values.loc[~six_digit], errors="coerce")
    return parsed


def extract_spatiotemporal(
    frame: pd.DataFrame,
    schema: Optional[DatasetSchema] = None,
    strict: bool = True,
) -> pd.DataFrame:
    """Return canonical timestamp/latitude/longitude columns.

    Explicit columns take precedence.  Missing roles are filled from composite
    IDs.  No target values are read, so this function is safe before splitting.
    """

    resolved = schema or infer_schema(frame)
    result = pd.DataFrame(index=frame.index)

    parsed_ids: Optional[pd.DataFrame] = None

    def ids() -> pd.DataFrame:
        nonlocal parsed_ids
        if parsed_ids is None:
            parsed_ids = parse_composite_ids(frame[resolved.id_column])
        return parsed_ids

    if resolved.date_column is not None:
        result["timestamp"] = _parse_time_values(frame[resolved.date_column])
    elif resolved.year_column is not None and resolved.month_column is not None:
        year = pd.to_numeric(frame[resolved.year_column], errors="coerce")
        month = pd.to_numeric(frame[resolved.month_column], errors="coerce")
        result["timestamp"] = pd.to_datetime(
            {"year": year, "month": month, "day": np.ones(len(frame), dtype=int)},
            errors="coerce",
        )
        result.index = frame.index
    else:
        result["timestamp"] = ids()["timestamp"]

    if resolved.latitude_column is not None:
        result["latitude"] = pd.to_numeric(
            frame[resolved.latitude_column], errors="coerce"
        )
    else:
        result["latitude"] = ids()["latitude"]

    if resolved.longitude_column is not None:
        result["longitude"] = pd.to_numeric(
            frame[resolved.longitude_column], errors="coerce"
        )
    else:
        result["longitude"] = ids()["longitude"]

    if strict:
        missing = result.isna().sum()
        if int(missing.sum()) > 0:
            details = {column: int(value) for column, value in missing.items() if value}
            raise SchemaError(f"Missing or unparseable spatiotemporal values: {details}")
        if not result["latitude"].between(-90.0, 90.0).all():
            raise SchemaError("Latitude values must be within [-90, 90]")
        if not result["longitude"].between(-180.0, 180.0).all():
            raise SchemaError("Longitude values must be within [-180, 180]")
    return result


def id_problems(frame: pd.DataFrame, resolved_id_column: str) -> List[str]:
    """Return every problem with an already-resolved ID column, without raising.

    ``validate_ids`` raises on the first item to keep the strict, fail-fast
    training-time gate unchanged. The tolerant inspector calls this directly
    (via ``train_test_schema_problems``) so independent issues in different
    files are never masked by one another.
    """

    if frame[resolved_id_column].isna().any():
        return [f"{resolved_id_column!r} contains missing identifiers"]
    canonical = frame[resolved_id_column].astype(str)
    if canonical.duplicated().any():
        examples = canonical[canonical.duplicated(keep=False)].head(5).tolist()
        return [f"{resolved_id_column!r} contains duplicate identifiers, e.g. {examples}"]
    return []


def validate_ids(frame: pd.DataFrame, id_column: str = ID_COLUMN) -> str:
    """Validate and return the resolved unique, non-null ID column name."""

    resolved = infer_schema(frame, id_column=id_column).id_column
    problems = id_problems(frame, resolved)
    if problems:
        raise SchemaError(problems[0])
    return resolved


def target_problems(frame: pd.DataFrame, resolved_target_column: str) -> List[str]:
    """Return every problem with an already-resolved, required target column."""

    numeric = pd.to_numeric(frame[resolved_target_column], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        return [f"{resolved_target_column!r} must contain only finite numbers"]
    return []


def validate_target(
    frame: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> str:
    """Require a complete, finite, numeric training target and return its name."""

    resolved = infer_schema(frame, target_column=target_column, require_target=True)
    assert resolved.target_column is not None
    problems = target_problems(frame, resolved.target_column)
    if problems:
        raise SchemaError(problems[0])
    return resolved.target_column


def train_test_schema_problems(
    train: pd.DataFrame,
    test: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    expected_test_only_columns: Sequence[str] = (),
) -> List[str]:
    """Return every train/test structural problem, without stopping at the first.

    ``validate_train_test_schema`` raises ``SchemaError(problems[0])`` to keep
    the strict, fail-fast training-time gate unchanged -- see that function.
    The tolerant inspector (``drought_forecast.data.inspect_competition_data``)
    calls this directly so that independent problems -- e.g. a duplicate ID
    *and* an unexpected extra column -- are reported together instead of the
    first one masking the rest.

    ``expected_test_only_columns`` names columns (e.g. a confirmed-safe
    masking indicator such as ``TWS_t_masked``) that a human has already
    declared intentional. They are excluded from both frames'
    ``feature_columns`` before the missing/extra comparison below, so a
    declared column never raises a schema-drift problem. Any OTHER,
    undeclared extra-in-test column is still reported exactly as before.
    """

    problems: List[str] = []

    try:
        train_id = infer_schema(train, id_column=id_column).id_column
    except SchemaError as exc:
        problems.append(f"Train identifier column could not be resolved: {exc}")
        train_id = None
    if train_id is not None:
        problems.extend(id_problems(train, train_id))

    try:
        test_id = infer_schema(test, id_column=id_column).id_column
    except SchemaError as exc:
        problems.append(f"Test identifier column could not be resolved: {exc}")
        test_id = None
    if test_id is not None:
        problems.extend(id_problems(test, test_id))

    try:
        train_schema: Optional[DatasetSchema] = infer_schema(
            train,
            id_column=id_column,
            target_column=target_column,
            require_target=True,
            exclude_columns=expected_test_only_columns,
        )
    except SchemaError as exc:
        problems.append(str(exc))
        train_schema = None
    if train_schema is not None:
        assert train_schema.target_column is not None
        problems.extend(target_problems(train, train_schema.target_column))

    try:
        test_schema: Optional[DatasetSchema] = infer_schema(
            test,
            id_column=id_column,
            target_column=target_column,
            exclude_columns=expected_test_only_columns,
        )
    except SchemaError as exc:
        problems.append(str(exc))
        test_schema = None
    if test_schema is not None and test_schema.target_column is not None:
        problems.append("Test data must not contain the training target")

    if train_schema is not None and test_schema is not None:
        train_features = set(train_schema.feature_columns)
        test_features = set(test_schema.feature_columns)
        missing = sorted(train_features - test_features)
        extra = sorted(test_features - train_features)
        if missing:
            problems.append(
                "Train has feature column(s) not present in Test: "
                f"{missing}. Confirm whether they were intentionally excluded "
                "(e.g. not available at prediction time) or a schema-drift bug "
                "before modelling."
            )
        if extra:
            problems.append(
                "Test has feature column(s) not present in Train: "
                f"{extra}. If intentional (e.g. a release-time flag or masking "
                "indicator such as a companion '*_masked' column), document its "
                "semantics explicitly and get a human decision before using it "
                "as a feature; do not assume it is safe or unsafe by default."
            )

    return problems


def validate_train_test_schema(
    train: pd.DataFrame,
    test: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    expected_test_only_columns: Sequence[str] = (),
) -> None:
    """Check IDs, labels, and feature-column compatibility for downloaded files."""

    problems = train_test_schema_problems(
        train,
        test,
        id_column=id_column,
        target_column=target_column,
        expected_test_only_columns=expected_test_only_columns,
    )
    if problems:
        raise SchemaError(problems[0])

