"""Competition-file loading and auditable data-contract generation."""

from __future__ import annotations

import hashlib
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
    validate_train_test_schema,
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


def validate_competition_data(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample_submission: pd.DataFrame,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> None:
    """Apply the strict modelling gate to already loaded tables."""

    validate_train_test_schema(train, test, id_column=id_column, target_column=target_column)
    test_schema = infer_schema(test, id_column=id_column, target_column=target_column)
    sample_schema = infer_schema(
        sample_submission,
        id_column=id_column,
        target_column=target_column,
        require_target=True,
    )
    assert sample_schema.target_column is not None
    if list(sample_submission.columns) != [sample_schema.id_column, sample_schema.target_column]:
        raise SchemaError(
            "Sample submission must contain exactly two ordered columns: ID and Target"
        )

    test_ids = _canonical_ids(test[test_schema.id_column])
    sample_ids = _canonical_ids(sample_submission[sample_schema.id_column])
    if sample_ids.duplicated().any():
        raise SchemaError("Sample submission contains duplicate IDs")
    if set(test_ids) != set(sample_ids):
        missing = len(set(test_ids) - set(sample_ids))
        extra = len(set(sample_ids) - set(test_ids))
        raise SchemaError(
            f"Sample/test ID sets differ: {missing} missing sample IDs and {extra} extra IDs"
        )


def load_competition_data(
    train_path: PathLike,
    test_path: PathLike,
    sample_submission_path: PathLike,
    labels_path: Optional[PathLike] = None,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
) -> CompetitionData:
    """Load competition CSVs, optionally joining a separately supplied label file.

    Labels are joined one-to-one by ID; row-order joins are deliberately not
    supported.  This accommodates either version of the ambiguous public data
    description without silently guessing where labels live.
    """

    train = read_csv(train_path)
    test = read_csv(test_path)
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
    )
    return CompetitionData(
        train=train,
        test=test,
        sample_submission=sample,
        train_schema=infer_schema(
            train, id_column=id_column, target_column=target_column, require_target=True
        ),
        test_schema=infer_schema(test, id_column=id_column, target_column=target_column),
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
class DataContract:
    """Inspection result and its ready-to-write Markdown representation."""

    files: Tuple[FileInspection, ...]
    warnings: Tuple[str, ...]
    markdown: str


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


def _render_contract(
    frames: Sequence[Tuple[str, pd.DataFrame]],
    inspections: Sequence[FileInspection],
    warnings: Sequence[str],
    target_column: str,
) -> str:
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

    by_label = {inspection.label: inspection for inspection in inspections}
    for label, _frame in frames:
        inspection = by_label[label]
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
            role = "Target (training only)" if column.lower() == target_column.lower() else "Input/ID"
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


def inspect_competition_data(
    train_path: PathLike,
    test_path: PathLike,
    sample_submission_path: PathLike,
    output_path: Optional[PathLike] = None,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    labels_path: Optional[PathLike] = None,
) -> DataContract:
    """Inspect source files and optionally write a deterministic Markdown contract.

    Inspection is intentionally tolerant: inconsistencies become prominent
    warnings so the gated files can be understood.  ``load_competition_data``
    is the strict gate that must pass before an experiment.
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
        validate_competition_data(
            effective_train, test, sample, id_column=id_column, target_column=target_column
        )
    except (SchemaError, ValueError, TypeError) as exc:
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

    markdown = _render_contract(frames, inspections, warnings, target_column)
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(markdown, encoding="utf-8")
    return DataContract(tuple(inspections), tuple(warnings), markdown)


def generate_data_contract(
    train_path: PathLike,
    test_path: PathLike,
    sample_submission_path: PathLike,
    output_path: PathLike,
    id_column: str = ID_COLUMN,
    target_column: str = TARGET_COLUMN,
    labels_path: Optional[PathLike] = None,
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
    )


inspect_csvs = inspect_competition_data
