"""Competition-file loading and auditable data-contract generation."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .schema import (
    ID_COLUMN,
    TARGET_COLUMN,
    DatasetSchema,
    SchemaError,
    extract_spatiotemporal,
    infer_schema,
    parse_composite_ids,
    train_test_schema_problems,
)


PathLike = Union[str, Path]


def sha256_file(path: PathLike, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a file hash without loading the whole file into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: PathLike, **kwargs: object) -> pd.DataFrame:
    """Read a required CSV with consistent error messages."""

    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Required CSV does not exist: {csv_path}")
    options = {"low_memory": False}
    options.update(kwargs)
    return pd.read_csv(csv_path, **options)


def read_csv_with_hash(path: PathLike, **kwargs: object) -> Tuple[pd.DataFrame, str]:
    """Read a required CSV's bytes exactly once and both hash and parse
    THOSE SAME bytes (GATE-001 correction round 3, item 4).

    Hashing a file via ``sha256_file(path)`` and then separately parsing it
    via ``pd.read_csv(path)`` are two independent ``open()``/``read()``
    operations on the same path. That leaves a window in which a file can be
    swapped to different content between the two reads and swapped back to
    the approved content before anything later re-checks -- a
    swap-and-restore attack defeats even a later, separate hash re-check,
    because the restore always happens before that later read runs. Reading
    the bytes into memory exactly once and deriving both the hash and the
    parsed frame from that single in-memory copy closes the window
    entirely: there is no second disk read left for a restore to be timed
    against.

    Returns ``(frame, sha256_hex)``. Raises ``FileNotFoundError`` exactly
    like ``read_csv`` when the path is not a file.
    """

    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Required CSV does not exist: {csv_path}")
    raw = csv_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    options = {"low_memory": False}
    options.update(kwargs)
    frame = pd.read_csv(io.BytesIO(raw), **options)
    return frame, digest


def read_text_with_hash(path: PathLike, encoding: str = "utf-8") -> Tuple[str, str]:
    """Read a required text file's bytes exactly once and both hash and
    decode THOSE SAME bytes (GATE-001 correction round 5, item 4).

    Mirrors ``read_csv_with_hash``'s rationale exactly, for text files
    instead of CSVs: hashing a file via ``sha256_file(path)`` and then
    separately reading its text via ``path.read_text()`` are two independent
    ``open()``/``read()`` operations on the same path, leaving the same
    swap-and-restore window described there. Reading the bytes into memory
    exactly once and deriving both the hash and the decoded text from that
    single in-memory copy closes it. Used by ``audit.py::audit_run`` to read
    the signed ``docs/data_contract.md`` once for both its own hash (the
    ``data/verification.yaml`` cross-check) and its parsed Source files table
    (via ``parse_contract_source_hashes_from_text``).

    Returns ``(text, sha256_hex)``. Raises ``FileNotFoundError`` exactly like
    ``read_csv_with_hash`` when the path is not a file.
    """

    text_path = Path(path)
    if not text_path.is_file():
        raise FileNotFoundError(f"Required file does not exist: {text_path}")
    raw = text_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return raw.decode(encoding), digest


@dataclass(frozen=True)
class CompetitionData:
    """Validated in-memory competition tables."""

    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    train_schema: DatasetSchema
    test_schema: DatasetSchema


def _canonical_ids(values: pd.Series) -> pd.Series:
    if values.isna().any():
        raise SchemaError("Identifiers cannot be missing")
    return values.astype(str)


def competition_data_problems(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    expected_test_only_columns: Sequence[str] = (),
) -> List[str]:
    """Return every structural problem across all three tables, in one pass.

    ``validate_competition_data`` raises ``SchemaError(problems[0])`` to keep
    the strict, fail-fast training-time gate unchanged. ``inspect_competition_data``
    calls this directly so independent problems -- e.g. an unexpected extra
    test column *and* a duplicate sample-submission ID -- are collected
    together instead of the first one hiding the rest.

    ``expected_test_only_columns`` is forwarded to
    ``train_test_schema_problems`` -- see that function for what it does.
    """

    problems = list(
        train_test_schema_problems(
            train,
            test,
            id_column=id_column,
            target_column=target_column,
            expected_test_only_columns=expected_test_only_columns,
        )
    )

    try:
        sample_schema = infer_schema(
            sample_submission,
            id_column=id_column,
            target_column=target_column,
            require_target=True,
        )
    except SchemaError as exc:
        problems.append(f"Sample submission schema could not be resolved: {exc}")
        return problems

    assert sample_schema.target_column is not None
    if list(sample_submission.columns) != [sample_schema.id_column, sample_schema.target_column]:
        problems.append(
            "Sample submission must contain exactly two ordered columns: ID and Target"
        )

    sample_id_raw = sample_submission[sample_schema.id_column]
    if sample_id_raw.isna().any():
        problems.append("Sample submission identifiers cannot be missing")
        return problems

    sample_ids = sample_id_raw.astype(str)
    if sample_ids.duplicated().any():
        examples = sample_ids[sample_ids.duplicated(keep=False)].head(5).tolist()
        problems.append(f"Sample submission contains duplicate IDs, e.g. {examples}")

    try:
        test_id_column = infer_schema(test, id_column=id_column).id_column
    except SchemaError:
        return problems
    if test[test_id_column].isna().any():
        return problems

    test_ids = test[test_id_column].astype(str)
    if set(test_ids) != set(sample_ids):
        missing = len(set(test_ids) - set(sample_ids))
        extra = len(set(sample_ids) - set(test_ids))
        problems.append(
            f"Sample/test ID sets differ: {missing} missing sample IDs and {extra} extra IDs"
        )

    return problems


def validate_competition_data(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    expected_test_only_columns: Sequence[str] = (),
) -> None:
    """Apply the strict modelling gate to already loaded tables."""

    problems = competition_data_problems(
        train,
        test,
        sample_submission,
        id_column=id_column,
        target_column=target_column,
        expected_test_only_columns=expected_test_only_columns,
    )
    if problems:
        raise SchemaError(problems[0])


def load_competition_data(
    train_path: PathLike,
    test_path: PathLike,
    sample_submission_path: PathLike,
    labels_path: Optional[PathLike] = None,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    expected_test_only_columns: Sequence[str] = (),
    preloaded_frames: Optional[Mapping[str, pd.DataFrame]] = None,
) -> CompetitionData:
    """Load competition CSVs, optionally joining a separately supplied label file.

    Labels are joined one-to-one by ID; row-order joins are deliberately not
    supported.  This accommodates either version of the ambiguous public data
    description without silently guessing where labels live.

    ``expected_test_only_columns`` names columns (e.g. ``TWS_t_masked``) that
    a human has already confirmed are intentional test-only metadata rather
    than schema drift (see ``docs/leakage_policy.md``). They are excluded
    from ``train_schema.feature_columns``/``test_schema.feature_columns`` on
    the returned :class:`CompetitionData`, and from the strict gate's
    missing/extra column check. Any other, undeclared extra-in-test column
    still causes this function to refuse to load.

    ``preloaded_frames`` optionally supplies already-read ``{"train":
    DataFrame, "test": DataFrame, "sample_submission": DataFrame}`` entries
    to use instead of re-reading the corresponding path. GATE-001 uses this
    so an official run's hash check and its actual parse come from the exact
    same in-memory bytes (see ``read_csv_with_hash``) rather than two
    separate disk reads of the same path, which a swap-and-restore attack
    could defeat (GATE-001 correction round 3, item 4). Any key absent from
    ``preloaded_frames`` is read from its path exactly as before, so every
    existing caller that omits this parameter is unaffected.
    """

    preloaded = dict(preloaded_frames or {})
    train = preloaded.get("train")
    if train is None:
        train = read_csv(train_path)
    test = preloaded.get("test")
    if test is None:
        test = read_csv(test_path)
    sample = preloaded.get("sample_submission")
    if sample is None:
        sample = read_csv(sample_submission_path)

    if labels_path is not None:
        labels = read_csv(labels_path)
        train_schema_before = infer_schema(train, id_column=id_column, target_column=target_column)
        if train_schema_before.target_column is not None:
            raise SchemaError("Training data already has a target; refusing a second label source")
        label_schema = infer_schema(
            labels,
            id_column=id_column,
            target_column=target_column,
            require_target=True,
        )
        assert label_schema.target_column is not None
        label_subset = labels[[label_schema.id_column, label_schema.target_column]].copy()
        if label_subset[label_schema.id_column].astype(str).duplicated().any():
            raise SchemaError("Labels contain duplicate IDs")
        rename = {
            label_schema.id_column: train_schema_before.id_column,
            label_schema.target_column: target_column,
        }
        label_subset = label_subset.rename(columns=rename)
        train = train.merge(
            label_subset,
            on=train_schema_before.id_column,
            how="left",
            validate="one_to_one",
            sort=False,
        )

    validate_competition_data(
        train,
        test,
        sample,
        id_column=id_column,
        target_column=target_column,
        expected_test_only_columns=expected_test_only_columns,
    )
    return CompetitionData(
        train=train,
        test=test,
        sample_submission=sample,
        train_schema=infer_schema(
            train,
            id_column=id_column,
            target_column=target_column,
            require_target=True,
            exclude_columns=expected_test_only_columns,
        ),
        test_schema=infer_schema(
            test,
            id_column=id_column,
            target_column=target_column,
            exclude_columns=expected_test_only_columns,
        ),
    )


@dataclass(frozen=True)
class FileInspection:
    """Stable summary of one source CSV."""

    label: str
    path: Path
    sha256: str
    size_bytes: int
    row_count: int
    columns: Tuple[str, ...]
    dtypes: Mapping[str, str]
    missing_counts: Mapping[str, int]
    infinite_counts: Mapping[str, int]
    duplicate_id_count: Optional[int]


@dataclass(frozen=True)
class SupplementaryFileInspection:
    """Hash/size/existence record for a non-tabular official file.

    Covers files that are part of the five official downloads (e.g. the
    starter notebook and the trustworthiness PDF) but are not CSVs to load as
    a DataFrame -- they only need provenance: hash, size, and existence.
    """

    label: str
    path: Path
    exists: bool
    sha256: Optional[str]
    size_bytes: Optional[int]


@dataclass(frozen=True)
class DataContract:
    """Inspection result and its ready-to-write Markdown representation.

    ``files`` covers the loaded, schema-checked CSVs (Train/Test/Sample
    submission/Labels). ``supplementary_files`` covers the remaining official
    downloads that are hashed for provenance but never loaded as a DataFrame
    (e.g. the starter notebook, the trustworthiness PDF). A caller reporting
    "how many official files were inspected" must sum both -- see
    ``scripts/inspect_data.py``.
    """

    files: Tuple[FileInspection, ...]
    warnings: Tuple[str, ...]
    markdown: str
    supplementary_files: Tuple[SupplementaryFileInspection, ...] = ()


def inspect_frame(
    frame: pd.DataFrame,
    label: str,
    path: PathLike,
    digest: str,
    id_column: str = ID_COLUMN,
) -> FileInspection:
    """Summarize a loaded frame without imposing the modelling gate."""

    numeric = frame.select_dtypes(include=[np.number])
    infinite = {
        str(column): int(np.isinf(numeric[column].to_numpy(dtype=float, copy=False)).sum())
        for column in numeric.columns
    }
    for column in frame.columns:
        infinite.setdefault(str(column), 0)

    try:
        resolved_id = infer_schema(frame, id_column=id_column).id_column
        canonical = frame[resolved_id].astype("string")
        duplicate_count: Optional[int] = int(canonical.duplicated(keep=False).sum())
    except SchemaError:
        duplicate_count = None

    csv_path = Path(path)
    return FileInspection(
        label=label,
        path=csv_path,
        sha256=digest,
        size_bytes=csv_path.stat().st_size,
        row_count=len(frame),
        columns=tuple(str(column) for column in frame.columns),
        dtypes={str(column): str(frame[column].dtype) for column in frame.columns},
        missing_counts={str(column): int(frame[column].isna().sum()) for column in frame.columns},
        infinite_counts=infinite,
        duplicate_id_count=duplicate_count,
    )


def _escape_markdown(value: object) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _coverage(frame: pd.DataFrame) -> Tuple[Optional[Dict[str, object]], Optional[str]]:
    try:
        space_time = extract_spatiotemporal(frame)
    except (SchemaError, ValueError, TypeError) as exc:
        return None, str(exc)
    coordinates = space_time[["latitude", "longitude"]].drop_duplicates()
    return (
        {
            "time_min": space_time["timestamp"].min(),
            "time_max": space_time["timestamp"].max(),
            "latitude_min": float(space_time["latitude"].min()),
            "latitude_max": float(space_time["latitude"].max()),
            "longitude_min": float(space_time["longitude"].min()),
            "longitude_max": float(space_time["longitude"].max()),
            "unique_cells": len(coordinates),
            "cells": set(map(tuple, coordinates.to_numpy())),
        },
        None,
    )


def _masking_flag_pairs(frame: pd.DataFrame) -> List[Tuple[str, str]]:
    """Return ``(base_column, flag_column)`` pairs where ``flag_column`` looks,
    purely by naming convention, like a boolean masking indicator for
    ``base_column`` (e.g. ``TWS_t`` / ``TWS_t_masked``).

    No column names are hardcoded, so this applies to any competition schema
    that follows the ``<base>_masked`` (or ``_mask`` / ``_is_masked``)
    convention, not just this one.
    """

    columns = [str(column) for column in frame.columns]
    lookup = {column.lower(): column for column in columns}
    pairs: List[Tuple[str, str]] = []
    suffixes = ("_is_masked", "_masked", "_mask")
    for column in columns:
        lowered = column.lower()
        for suffix in suffixes:
            if lowered.endswith(suffix) and lowered != suffix.lstrip("_"):
                base = lookup.get(lowered[: -len(suffix)])
                if base is not None and base != column:
                    pairs.append((base, column))
                break
    return pairs


def _masking_flag_reports(frame: pd.DataFrame, label: str) -> Tuple[List[str], List[str]]:
    """Describe how well any ``*_masked``-style flag columns line up with
    missingness in their base column.

    Returns ``(notes, warnings)``. An exact match is informational only (it
    does not by itself decide whether the column is safe to use as a
    feature -- that stays a human decision per ``docs/leakage_policy.md``). A
    mismatch is a REVIEW warning, because it means the flag is not a reliable
    masking indicator and needs explicit human review.
    """

    notes: List[str] = []
    warnings: List[str] = []
    for base, flag in _masking_flag_pairs(frame):
        try:
            flag_bool = frame[flag].astype("boolean")
        except (TypeError, ValueError):
            continue
        if flag_bool.isna().any():
            warnings.append(
                f"{label}: `{flag}` contains missing values and could not be "
                f"checked against `{base}` missingness; needs human review."
            )
            continue
        missing = frame[base].isna()
        mismatched = int((missing != flag_bool).sum())
        if mismatched == 0:
            notes.append(
                f"{label}: `{flag}` exactly matches `{base}` missingness for all "
                f"{len(frame)} row(s) -- informational only; this does not by "
                "itself decide whether the column is safe to use as a feature."
            )
        else:
            agreement = 1.0 - (mismatched / max(len(frame), 1))
            warnings.append(
                f"{label}: `{flag}` does NOT exactly match `{base}` missingness -- "
                f"{mismatched} row(s) disagree ({agreement:.4%} agreement). The "
                "flag may not be a reliable masking indicator; needs human review "
                "before relying on it."
            )
    return notes, warnings


def _id_geometry_reports(
    frame: pd.DataFrame, label: str, schema: DatasetSchema
) -> Tuple[List[str], List[str]]:
    """Cross-check ID-encoded date/lat/lon against this frame's own explicit
    date/lat/lon columns, when both are present.

    Returns ``(notes, warnings)``. Silently returns nothing when this frame
    has no explicit date *and* latitude *and* longitude columns to compare
    against, or when its ID column does not follow the
    ``YYYYMMDD_latitude_longitude`` composite convention -- this is a
    redundant-encoding sanity check, not a requirement that every
    competition encode geometry in its IDs.
    """

    notes: List[str] = []
    warnings: List[str] = []
    has_explicit_date = schema.date_column is not None or (
        schema.year_column is not None and schema.month_column is not None
    )
    if not has_explicit_date or schema.latitude_column is None or schema.longitude_column is None:
        return notes, warnings

    try:
        parsed = parse_composite_ids(frame[schema.id_column])
    except SchemaError:
        return notes, warnings

    explicit = extract_spatiotemporal(frame, schema, strict=False)
    tolerance = 1e-6
    mismatched_date = int((parsed["timestamp"] != explicit["timestamp"]).sum())
    lat_diff = (parsed["latitude"] - explicit["latitude"]).abs()
    lon_diff = (parsed["longitude"] - explicit["longitude"]).abs()
    mismatched_lat = int(((lat_diff > tolerance) | explicit["latitude"].isna()).sum())
    mismatched_lon = int(((lon_diff > tolerance) | explicit["longitude"].isna()).sum())

    if mismatched_date == 0 and mismatched_lat == 0 and mismatched_lon == 0:
        notes.append(
            f"{label}: ID-encoded date/lat/lon exactly agree with the explicit "
            f"columns for all {len(frame)} row(s) -- informational only."
        )
    else:
        warnings.append(
            f"{label}: ID-encoded date/lat/lon disagree with the explicit columns "
            f"for date={mismatched_date}, latitude={mismatched_lat}, "
            f"longitude={mismatched_lon} row(s) of {len(frame)}; needs human "
            "review before trusting either source."
        )
    return notes, warnings


def _declared_test_only_note(
    frame: pd.DataFrame, label: str, expected_test_only_columns: Sequence[str]
) -> Optional[str]:
    """Record which of ``expected_test_only_columns`` are actually present in
    this frame, so the generated contract states the declaration explicitly
    instead of leaving it implicit in ``configs/data.yaml``."""

    if not expected_test_only_columns:
        return None
    lookup = {str(column).lower(): str(column) for column in frame.columns}
    present = [
        lookup[str(name).lower()] for name in expected_test_only_columns if str(name).lower() in lookup
    ]
    if not present:
        return None
    quoted = ", ".join(f"`{name}`" for name in present)
    return (
        f"{label}: {quoted} declared test-only metadata per configs/data.yaml "
        "(schema.expected_test_only_columns); excluded from every inferred "
        "feature matrix regardless of the missingness check above."
    )


def _example_ids(frame: pd.DataFrame, id_column: str, count: int = 5) -> List[str]:
    """Literal example ID values so a human can visually confirm the real
    naming/format convention instead of code guessing at it."""

    return frame[id_column].dropna().astype(str).head(count).tolist()


def _role_resolution_note(label: str, resolved_id: str, resolved_target: Optional[str]) -> str:
    target_part = f", target role -> `{resolved_target}`" if resolved_target else ""
    return f"{label}: id role -> `{resolved_id}`{target_part}"


def _id_order_note(test_ids: pd.Series, sample_ids: pd.Series) -> Optional[str]:
    """Purely informational: does Test.csv's row order already match
    SampleSubmission.csv's row order?

    Row order is contractually irrelevant (``docs/competition_spec.md``:
    "Row order does not matter, so alignment must use ID"), so a mismatch is
    never a warning here -- just a fact worth stating for human awareness.
    Returns ``None`` when the ID sets do not already match (that is reported
    separately as a real problem).
    """

    if len(test_ids) != len(sample_ids) or set(test_ids) != set(sample_ids):
        return None
    if test_ids.tolist() == sample_ids.tolist():
        return (
            "Test.csv and SampleSubmission.csv rows are already in the same ID "
            "order (not required, but noted)."
        )
    return (
        "Test.csv and SampleSubmission.csv rows are in different ID order "
        "(this is fine -- the contract requires ID-based alignment, never row "
        "position; noted for human awareness only)."
    )


def _render_contract(
    frames: Sequence[Tuple[str, pd.DataFrame]],
    inspections: Sequence[FileInspection],
    warnings: Sequence[str],
    target_column: str,
    supplementary_files: Sequence[SupplementaryFileInspection] = (),
    notes: Sequence[str] = (),
    example_ids: Optional[Mapping[str, Sequence[str]]] = None,
    expected_test_only_columns: Sequence[str] = (),
) -> str:
    example_ids = example_ids or {}
    declared_safe = {str(name).lower() for name in expected_test_only_columns}
    lines: List[str] = [
        "# Data contract",
        "",
        "**STATUS: UNVERIFIED — MODELLING GATE CLOSED**",
        "",
        "> Generated from the immutable source CSVs. Review all warnings before modelling.",
        "",
        "## Source files",
        "",
        "| File | Rows | Bytes | SHA-256 | Duplicate ID rows |",
        "|---|---:|---:|---|---:|",
    ]
    for inspection in inspections:
        duplicate = (
            "unresolved"
            if inspection.duplicate_id_count is None
            else str(inspection.duplicate_id_count)
        )
        lines.append(
            f"| {_escape_markdown(inspection.path.name)} | {inspection.row_count} | "
            f"{inspection.size_bytes} | `{inspection.sha256}` | {duplicate} |"
        )
    for supplementary in supplementary_files:
        if supplementary.exists and supplementary.sha256 is not None:
            lines.append(
                f"| {_escape_markdown(supplementary.path.name)} | — | "
                f"{supplementary.size_bytes} | `{supplementary.sha256}` | — |"
            )
        else:
            lines.append(
                f"| {_escape_markdown(supplementary.path.name)} | — | — | "
                "`MISSING` | — |"
            )

    if example_ids:
        lines.extend(["", "## Example ID values", "", "For human format confirmation only -- not an assertion of any convention.", ""])
        for label, _frame in frames:
            values = example_ids.get(label)
            if not values:
                continue
            shown = ", ".join(f"`{_escape_markdown(value)}`" for value in values)
            lines.append(f"- **{label}:** {shown}")

    by_label = {inspection.label: inspection for inspection in inspections}
    frame_by_label = dict(frames)
    for label, _frame in frames:
        inspection = by_label[label]
        flag_columns = {flag for _, flag in _masking_flag_pairs(frame_by_label[label])}
        lines.extend(
            [
                "",
                f"## {label} schema",
                "",
                "| Column | dtype | Missing | Missing % | Infinite | Role |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for column in inspection.columns:
            missing = inspection.missing_counts[column]
            missing_pct = 100.0 * missing / max(inspection.row_count, 1)
            if column.lower() == target_column.lower():
                if label == "Sample submission":
                    role = "Target placeholder (output format only, not a real label)"
                else:
                    role = "Target (training only)"
            elif column.lower() in declared_safe:
                role = "Test-only metadata (declared safe, excluded from features)"
            elif column in flag_columns:
                role = "Test-only flag (needs availability review)"
            else:
                role = "Input/ID"
            lines.append(
                f"| {_escape_markdown(column)} | `{inspection.dtypes[column]}` | "
                f"{missing} | {missing_pct:.4f}% | {inspection.infinite_counts[column]} | {role} |"
            )

    lines.extend(["", "## Spatiotemporal coverage", ""])
    lines.append(
        "| Dataset | First time | Last time | Latitude | Longitude | Unique cells |"
    )
    lines.append("|---|---|---|---|---|---:|")
    for label, frame in frames[:2]:
        coverage, error = _coverage(frame)
        if coverage is None:
            lines.append(f"| {label} | unresolved | unresolved | unresolved | unresolved | unresolved |")
            continue
        lines.append(
            f"| {label} | {coverage['time_min']:%Y-%m-%d} | {coverage['time_max']:%Y-%m-%d} | "
            f"{coverage['latitude_min']:g} to {coverage['latitude_max']:g} | "
            f"{coverage['longitude_min']:g} to {coverage['longitude_max']:g} | "
            f"{coverage['unique_cells']} |"
        )

    lines.extend(["", "## Notes", ""])
    if notes:
        for note in notes:
            lines.append(f"- {_escape_markdown(note)}")
    else:
        lines.append("- (none)")

    lines.extend(["", "## Modelling gate", ""])
    if warnings:
        for warning in warnings:
            lines.append(f"- **REVIEW:** {_escape_markdown(warning)}")
    else:
        lines.append("- No structural warnings detected. Human leakage review is still required.")
    lines.extend(
        [
            "",
            "The target and all target-derived values are training-only. Preprocessing must be fitted "
            "inside each fold, and predictions must be joined to the sample submission by ID.",
            "",
            "## Human verification gate",
            "",
            "Generation of this file does not verify the data contract. A human must inspect the "
            "downloaded files and explicitly record the decision below before modelling.",
            "",
            "- [ ] Confirm the exact target source and one-step-ahead meaning.",
            "- [ ] Confirm every feature was available at prediction time.",
            "- [ ] Confirm train/test temporal and spatial geometry.",
            "- [ ] Confirm ID column naming and literal string format are consistent across "
            "files (see Example ID values above).",
            "- [ ] Confirm any `*_masked`-style flag column's semantics and its base column's "
            "availability at prediction time.",
            "- [ ] Resolve every **REVIEW** warning above.",
            "- [ ] Update `docs/leakage_policy.md` with the verified column contract.",
            "",
            "**Human reviewer:** _not signed_  ",
            "**Review date:** _not signed_  ",
            "**Decision:** UNVERIFIED — MODELLING GATE CLOSED",
            "",
        ]
    )
    return "\n".join(lines)


# GATE-001 (signed-source immutability): the five official downloads a human
# approves by signing docs/data_contract.md. Keys match configs/data.yaml's
# ``paths`` entries; both experiment.py's preflight gate and audit.py's
# independent post-hoc check import this same mapping so the two can never
# silently drift apart about which files immutability covers.
#
# Values are the exact REQUIRED filename for each key, not merely a lookup
# label. ``enforce_source_immutability``/``audit_run`` require a configured
# path's ``.name`` to equal the mapped filename exactly, so a config cannot
# point one key at a different, validly-approved file (e.g. configuring
# ``paths.train`` to resolve to ``SampleSubmission.csv`` would otherwise pass
# a lookup keyed only by whatever basename happens to be configured -- the
# file genuinely is approved, just under the wrong key). Because the five
# required filenames are pairwise distinct strings, this also structurally
# guarantees five distinct resolved files: no single path can satisfy two
# keys' exact-name requirements at once, so a duplicated or swapped
# configuration is rejected by the same per-key check, not a separate rule.
IMMUTABLE_SOURCE_FILENAMES: Mapping[str, str] = {
    "train": "Train.csv",
    "test": "Test.csv",
    "sample_submission": "SampleSubmission.csv",
    "starter_notebook": "StarterNotebook.ipynb",
    "trustworthiness_document": "Trustworthiness_Evaluation.pdf",
}

# GATE-001 correction round 5: an explicit, human-declared top-level
# data_config.data_mode -- "official" or "synthetic" -- is now the ONLY
# signal that decides which of the two enforcement paths applies. Earlier
# corrections (rounds 3-4) inferred official-ness from
# human_gate.require_verified_contract plus a fail-closed "does this
# structurally look official" heuristic over a subset of paths
# (OFFICIAL_ONLY_PATH_KEYS/classify_data_gate, now retired); that whole
# inference question is closed off by this explicit declaration. A missing or
# invalid data_mode must never be silently treated as either mode -- both
# experiment.py::enforce_source_immutability and audit.py::audit_run treat it
# as a hard failure.
DATA_MODE_OFFICIAL = "official"
DATA_MODE_SYNTHETIC = "synthetic"
VALID_DATA_MODES: Tuple[str, ...] = (DATA_MODE_OFFICIAL, DATA_MODE_SYNTHETIC)

# The six paths an official-mode config must configure: the five
# IMMUTABLE_SOURCE_FILENAMES keys (train, test, sample_submission,
# starter_notebook, trustworthiness_document) plus data_contract itself --
# every path enforce_source_immutability/audit_run need before they can even
# begin hash-verifying an official run. Derived from
# IMMUTABLE_SOURCE_FILENAMES rather than retyped, so the two can never
# silently drift apart (the same reasoning test_gate001_immutability.py's own
# ``FIVE_KEYS = tuple(IMMUTABLE_SOURCE_FILENAMES)`` uses).
REQUIRED_OFFICIAL_PATH_KEYS: Tuple[str, ...] = tuple(IMMUTABLE_SOURCE_FILENAMES) + ("data_contract",)


def resolve_data_mode(data_config: object) -> Optional[str]:
    """Read ``data_config.data_mode`` -- the ONE explicit, human-declared
    signal for whether a config is "official" or "synthetic" (GATE-001
    correction round 5, item 1).

    Returns ``"official"``, ``"synthetic"``, or ``None`` if ``data_config``
    is not a mapping, the field is missing/not a string, or its
    stripped/lowercased value is anything other than exactly those two
    values. Deliberately never looks at ``human_gate``, any ``paths`` entry,
    or anything else: earlier corrections' "does this look official"
    heuristics are retired by this explicit field, precisely so
    official/synthetic can no longer be inferred from what is or is not
    configured elsewhere. Callers must treat ``None`` as a hard failure,
    never as a silent default to either mode.
    """

    if not isinstance(data_config, Mapping):
        return None
    raw = data_config.get("data_mode")
    if not isinstance(raw, str):
        return None
    normalized = raw.strip().lower()
    return normalized if normalized in VALID_DATA_MODES else None


def official_mode_problems(
    human_gate: object, official_paths: Mapping[str, Optional[Path]]
) -> List[str]:
    """Return every reason an explicitly-declared ``data_mode: official``
    config is NOT internally consistent (GATE-001 correction round 5, item
    2) -- empty when it is.

    An explicit official declaration is not enough by itself: it must also
    carry ``human_gate.require_verified_contract: true`` AND every one of
    ``REQUIRED_OFFICIAL_PATH_KEYS`` resolved (by the caller, into
    ``official_paths``) to a configured, non-``None`` path. Both conditions
    are checked here, as ONE shared consistency rule, so the runner
    (``experiment.py::enforce_source_immutability``) and the audit
    (``audit.py::audit_run``) can never silently disagree about what counts
    as a consistent official config. This only checks that each path is
    CONFIGURED -- not that the file it names exists or hash-matches; file
    existence and hash verification remain the existing, unchanged per-key
    checks that run afterward, only once a config has passed this
    consistency gate.
    """

    gate = human_gate if isinstance(human_gate, Mapping) else {}
    problems: List[str] = []
    if not bool(dict(gate).get("require_verified_contract", False)):
        problems.append(
            "data_mode is 'official' but human_gate.require_verified_contract is not true"
        )
    missing_paths = sorted(
        key for key in REQUIRED_OFFICIAL_PATH_KEYS if official_paths.get(key) is None
    )
    if missing_paths:
        problems.append(
            "data_mode is 'official' but the following required path(s) are not configured: %s"
            % ", ".join(missing_paths)
        )
    return problems

_SOURCE_FILES_HEADING = "## Source files"
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


def parse_contract_source_hashes_from_text(text: str, path_for_errors: PathLike) -> Dict[str, str]:
    """Strictly parse an already-read signed contract's Source files table.

    GATE-001 correction round 5, item 4: split out of
    ``parse_contract_source_hashes`` so a caller that has already read the
    contract's bytes once -- e.g. ``audit.py::audit_run``, which needs both
    the contract's own hash (to cross-check ``data/verification.yaml``'s
    ``contract_sha256``) and its parsed Source files table -- can derive both
    from that SAME in-memory copy (via ``read_text_with_hash``) instead of
    triggering a second, independent disk read of the same path.
    ``path_for_errors`` is used only to name the file in error messages;
    parsing itself operates entirely on ``text``.

    Returns ``{filename: sha256_hex}`` for every row, keyed by the literal
    filename in the ``File`` column (e.g. ``"Train.csv"``) -- exactly what
    ``_render_contract`` writes from ``inspection.path.name`` /
    ``supplementary.path.name`` above. This is GATE-001's read side: it never
    regenerates or edits the contract, only extracts what a human already
    signed off on.

    Fails closed with ``SchemaError`` on any of:

    - no ``## Source files`` section is present;
    - the section has no parseable table rows;
    - a row does not have a SHA-256 cell shaped like a backtick-quoted,
      64-character hex digest -- this includes the literal ``` `MISSING` ```
      placeholder ``_render_contract`` writes for an absent supplementary
      file, which must fail exactly like any other malformed hash;
    - the same filename appears in more than one row (ambiguous approval).
    """

    path = Path(path_for_errors)
    if _SOURCE_FILES_HEADING not in text:
        raise SchemaError(f"Data contract {path} has no {_SOURCE_FILES_HEADING!r} section")
    section = text.split(_SOURCE_FILES_HEADING, 1)[1].split("\n## ", 1)[0]

    hashes: Dict[str, str] = {}
    duplicates: List[str] = []
    rows_seen = 0
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if not cells or cells[0].lower() == "file":
            continue  # header row
        if all(set(cell) <= {"-", ":"} and cell for cell in cells):
            continue  # separator row, e.g. |---|---:|---|---:|
        if len(cells) < 4:
            raise SchemaError(f"Malformed Source files row in {path}: {line!r}")
        rows_seen += 1
        filename = cells[0]
        hash_cell = cells[3]
        if len(hash_cell) < 3 or not (hash_cell.startswith("`") and hash_cell.endswith("`")):
            raise SchemaError(
                f"Source files row for {filename!r} in {path} has a malformed SHA-256 cell: "
                f"{hash_cell!r}"
            )
        digest = hash_cell[1:-1].strip().lower()
        if not _SHA256_HEX.match(digest):
            raise SchemaError(
                f"Source files row for {filename!r} in {path} does not have a valid 64-character "
                f"hex SHA-256 (found {digest!r}); the file may be missing (the `MISSING` "
                "placeholder) or the contract is malformed"
            )
        if filename in hashes:
            duplicates.append(filename)
        hashes[filename] = digest

    if duplicates:
        raise SchemaError(
            f"Data contract {path} has duplicate Source files entries for: {sorted(set(duplicates))}"
        )
    if rows_seen == 0:
        raise SchemaError(f"Data contract {path} has no rows under {_SOURCE_FILES_HEADING!r}")
    return hashes


def parse_contract_source_hashes(contract_path: PathLike) -> Dict[str, str]:
    """Strictly parse a signed ``docs/data_contract.md``'s Source files table.

    Thin, backward-compatible wrapper: reads the file once and delegates the
    actual parsing to ``parse_contract_source_hashes_from_text`` (same
    behavior, same messages, same exceptions as before GATE-001 correction
    round 5). Callers that have already read the contract's bytes themselves
    -- e.g. via ``read_text_with_hash``, to also get the contract's own hash
    from that SAME read -- should call
    ``parse_contract_source_hashes_from_text`` directly instead, to avoid a
    second, independent disk read of the same path.
    """

    path = Path(contract_path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SchemaError(f"Could not read data contract {path}: {exc}") from exc
    return parse_contract_source_hashes_from_text(text, path)


def inspect_competition_data(
    train_path: PathLike,
    test_path: PathLike,
    sample_submission_path: PathLike,
    output_path: Optional[PathLike] = None,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    labels_path: Optional[PathLike] = None,
    starter_notebook_path: Optional[PathLike] = None,
    trustworthiness_document_path: Optional[PathLike] = None,
    expected_test_only_columns: Sequence[str] = (),
) -> DataContract:
    """Inspect source files and optionally write a deterministic Markdown contract.

    Inspection is intentionally tolerant: inconsistencies become prominent
    warnings so the gated files can be understood.  ``load_competition_data``
    is the strict gate that must pass before an experiment.

    ``starter_notebook_path``/``trustworthiness_document_path`` cover the
    remaining two of the competition's five official downloads. They are not
    tabular, so they are only hashed/sized for provenance, not loaded or
    schema-checked. They are surfaced both in the rendered "Source files"
    table and in the returned ``DataContract.supplementary_files``.

    ``expected_test_only_columns`` names columns (e.g. ``TWS_t_masked``)
    already confirmed as intentional test-only metadata (see
    ``docs/leakage_policy.md``). They are rendered with a distinct "declared
    safe" Role instead of the default "needs availability review" wording,
    excluded from every resolved ``feature_columns``, and no longer raise the
    generic extra-in-test warning. Any other, undeclared extra-in-test column
    is still treated exactly as before.
    """

    paths = {
        "Train": Path(train_path),
        "Test": Path(test_path),
        "Sample submission": Path(sample_submission_path),
    }
    if labels_path is not None:
        paths["Labels"] = Path(labels_path)
    frames: List[Tuple[str, pd.DataFrame]] = []
    inspections: List[FileInspection] = []
    for label, path in paths.items():
        frame = read_csv(path)
        digest = sha256_file(path)
        frames.append((label, frame))
        inspections.append(inspect_frame(frame, label, path, digest, id_column=id_column))

    frame_map = dict(frames)
    train = frame_map["Train"]
    test = frame_map["Test"]
    sample = frame_map["Sample submission"]
    warnings: List[str] = []

    supplementary_files: List[SupplementaryFileInspection] = []
    for label, raw_path in (
        ("Starter notebook", starter_notebook_path),
        ("Trustworthiness document", trustworthiness_document_path),
    ):
        if raw_path is None:
            continue
        path = Path(raw_path)
        if path.is_file():
            supplementary_files.append(
                SupplementaryFileInspection(
                    label=label,
                    path=path,
                    exists=True,
                    sha256=sha256_file(path),
                    size_bytes=path.stat().st_size,
                )
            )
        else:
            supplementary_files.append(
                SupplementaryFileInspection(
                    label=label, path=path, exists=False, sha256=None, size_bytes=None
                )
            )
            warnings.append(
                f"{label} ({path.name}) is one of the five official files but was not "
                "found at the configured path; its hash/provenance is incomplete."
            )

    effective_train = train
    try:
        train_schema: Optional[DatasetSchema] = infer_schema(
            train, id_column=id_column, target_column=target_column
        )
    except SchemaError as exc:
        train_schema = None
        warnings.append(f"Train schema cannot be resolved: {exc}")
    if (
        train_schema is not None
        and train_schema.target_column is None
        and "Labels" in frame_map
    ):
        labels = frame_map["Labels"]
        try:
            label_schema = infer_schema(
                labels,
                id_column=id_column,
                target_column=target_column,
                require_target=True,
            )
            assert label_schema.target_column is not None
            label_ids = labels[label_schema.id_column].astype(str)
            train_ids = train[train_schema.id_column].astype(str)
            if label_ids.duplicated().any():
                raise SchemaError("Separate labels file contains duplicate IDs")
            if set(label_ids) != set(train_ids):
                raise SchemaError("Separate labels and Train.csv have different ID coverage")
            label_values = dict(zip(label_ids, labels[label_schema.target_column]))
            effective_train = train.copy()
            effective_train[target_column] = [label_values[value] for value in train_ids]
            warnings.append(
                "Target appears in a separate labels file; human must confirm its semantics and join key"
            )
        except (SchemaError, ValueError, TypeError) as exc:
            warnings.append(f"Separate labels could not satisfy the target contract: {exc}")
    elif train_schema is not None and train_schema.target_column is None:
        warnings.append(
            "Training target is absent and no separate labels file was supplied; modelling cannot begin"
        )

    try:
        warnings.extend(
            competition_data_problems(
                effective_train,
                test,
                sample,
                id_column=id_column,
                target_column=target_column,
                expected_test_only_columns=expected_test_only_columns,
            )
        )
    except (SchemaError, ValueError, TypeError) as exc:
        # Defensive fallback only: competition_data_problems() is designed to
        # collect every expected problem without raising. An unexpected error
        # here still becomes a visible warning instead of crashing inspection.
        warnings.append(str(exc))

    train_coverage, train_error = _coverage(train)
    test_coverage, test_error = _coverage(test)
    if train_error:
        warnings.append(f"Train time/coordinates unresolved: {train_error}")
    if test_error:
        warnings.append(f"Test time/coordinates unresolved: {test_error}")
    if train_coverage is not None and test_coverage is not None:
        train_cells = train_coverage["cells"]
        test_cells = test_coverage["cells"]
        unseen = len(test_cells - train_cells)
        if unseen:
            warnings.append(f"Test contains {unseen} spatial cells not seen in training")
        if test_coverage["time_min"] <= train_coverage["time_max"]:
            warnings.append("Train and test time ranges overlap; choose validation from row geometry")

    notes: List[str] = []
    example_ids: Dict[str, List[str]] = {}
    for label, frame in frames:
        try:
            resolved = infer_schema(frame, id_column=id_column, target_column=target_column)
        except SchemaError:
            continue
        example_ids[label] = _example_ids(frame, resolved.id_column)
        notes.append(_role_resolution_note(label, resolved.id_column, resolved.target_column))
        mask_notes, mask_warnings = _masking_flag_reports(frame, label)
        notes.extend(mask_notes)
        warnings.extend(mask_warnings)
        geometry_notes, geometry_warnings = _id_geometry_reports(frame, label, resolved)
        notes.extend(geometry_notes)
        warnings.extend(geometry_warnings)
        declared_note = _declared_test_only_note(frame, label, expected_test_only_columns)
        if declared_note is not None:
            notes.append(declared_note)

    if "Test" in frame_map and "Sample submission" in frame_map:
        try:
            test_id_col = infer_schema(frame_map["Test"], id_column=id_column).id_column
            sample_id_col = infer_schema(frame_map["Sample submission"], id_column=id_column).id_column
            order_note = _id_order_note(
                frame_map["Test"][test_id_col].astype(str),
                frame_map["Sample submission"][sample_id_col].astype(str),
            )
        except SchemaError:
            order_note = None
        if order_note is not None:
            notes.append(order_note)

    markdown = _render_contract(
        frames,
        inspections,
        warnings,
        target_column,
        supplementary_files=supplementary_files,
        notes=notes,
        example_ids=example_ids,
        expected_test_only_columns=expected_test_only_columns,
    )
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown, encoding="utf-8")
    return DataContract(
        tuple(inspections), tuple(warnings), markdown, tuple(supplementary_files)
    )


def generate_data_contract(
    train_path: PathLike,
    test_path: PathLike,
    sample_submission_path: PathLike,
    output_path: PathLike,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    labels_path: Optional[PathLike] = None,
    starter_notebook_path: Optional[PathLike] = None,
    trustworthiness_document_path: Optional[PathLike] = None,
    expected_test_only_columns: Sequence[str] = (),
) -> DataContract:
    """Named convenience wrapper used by the inspection CLI."""

    return inspect_competition_data(
        train_path,
        test_path,
        sample_submission_path,
        output_path=output_path,
        id_column=id_column,
        target_column=target_column,
        labels_path=labels_path,
        starter_notebook_path=starter_notebook_path,
        trustworthiness_document_path=trustworthiness_document_path,
        expected_test_only_columns=expected_test_only_columns,
    )


inspect_csvs = inspect_competition_data
