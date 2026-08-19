"""Freeze and verify the primary validation split as a durable artifact.

``drought_forecast.splits`` already computes deterministic, chronology-safe
expanding-window folds; this module adds what VAL-001 needs on top of that:
a durable, tamper-evident artifact that an official run can be required to
use, instead of silently recomputing a split on the fly every time.

The frozen artifact is intentionally *compact*: only validation rows are
persisted (``ID``, ``fold``, ``validation_time``, ``simulated_tws_t_masked``),
never train-row assignments. Expanding-window training membership for a fold
is fully determined by "every row strictly before that fold's validation
window", so it never needs to be separately stored -- and re-deriving it
fresh from the (hash-verified) current Train file on every official run,
then asserting it exactly reproduces this artifact's validation ID/fold/mask
mapping, is a strictly stronger guarantee than trusting a large persisted
table would be.

Two independent problems are guarded against everywhere below, matching the
mission's stop conditions:

- a **stale** artifact (Train.csv changed since freezing);
- a **tampered** artifact (the persisted CSV no longer matches its own
  manifest hash);
- a **provisional** artifact (frozen but not yet promoted to ``"frozen"``
  status);
- a **semantically different** artifact (the manifest's split geometry does
  not match what the caller's split config actually asks for); and
- a **missing** artifact, or one that genuinely **cannot be reproduced**
  from the current Train file and the current split code.
"""

from __future__ import annotations

import hashlib
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from .availability import DEFAULT_TWS_COLUMN, simulate_tws_t_availability_mask
from .config import load_yaml
from .data import read_csv_with_hash, sha256_file
from .schema import ID_COLUMN, extract_spatiotemporal, infer_schema
from .splits import assert_chronological_splits, make_expanding_window_splits


PathLike = Union[str, Path]

MANIFEST_FILENAME = "manifest.yaml"
ASSIGNMENTS_FILENAME = "validation_assignments.csv"
STATUS_FROZEN = "frozen"
ASSIGNMENT_COLUMNS = ["fold", "ID", "validation_time", "simulated_tws_t_masked"]


class SplitFreezeError(ValueError):
    """Raised when a frozen split artifact cannot be trusted for an official run."""


@dataclass(frozen=True)
class SplitGeometry:
    """One split configuration's semantic, freezable parameters.

    Two :class:`SplitGeometry` values compare equal (via the generated
    dataclass ``__eq__``) exactly when every field matches -- used to detect
    a "semantically different" frozen artifact.
    """

    split_id: str
    strategy: str
    n_splits: int
    time_column: str
    id_column: str
    validation_steps: int
    minimum_train_steps: int
    gap_steps: int

    def as_dict(self) -> Dict[str, Any]:
        return {
            "split_id": self.split_id,
            "strategy": self.strategy,
            "n_splits": self.n_splits,
            "time_column": self.time_column,
            "id_column": self.id_column,
            "validation_steps": self.validation_steps,
            "minimum_train_steps": self.minimum_train_steps,
            "gap_steps": self.gap_steps,
        }


def geometry_from_split_config(split_config: Mapping[str, Any]) -> SplitGeometry:
    """Extract explicit, freezable parameters from a split YAML mapping.

    Every geometry field must be an explicit value. ``"auto"`` is fine for an
    ad hoc, unfrozen experiment split, but a frozen PRIMARY split must pin
    exact numbers -- otherwise a later run could silently derive a different
    fold geometry from the same nominal config (e.g. if Train's observed
    timestamp count ever changed).
    """

    section = dict(split_config.get("split", split_config))
    split_id = str(section.get("id", "")).strip()
    if not split_id:
        raise SplitFreezeError("split.id is required to freeze a primary split")

    strategy = str(section.get("strategy", "expanding_time")).strip().lower()
    if strategy not in ("expanding_time", "expanding_window", "time"):
        raise SplitFreezeError(
            "Only an expanding-time strategy can be frozen by this mechanism today; "
            f"found {strategy!r}"
        )

    time_column = section.get("time_column")
    if time_column in (None, "", "auto"):
        raise SplitFreezeError(
            "split.time_column must be an explicit column name (not 'auto') to freeze "
            "a primary split"
        )

    def required_int(key: str) -> int:
        value = section.get(key)
        if value in (None, "", "auto"):
            raise SplitFreezeError(
                f"split.{key} must be an explicit integer (not 'auto') to freeze a "
                "primary split"
            )
        return int(value)

    return SplitGeometry(
        split_id=split_id,
        strategy=strategy,
        n_splits=required_int("n_splits"),
        time_column=str(time_column),
        id_column=str(section.get("id_column", ID_COLUMN)),
        validation_steps=required_int("validation_steps"),
        minimum_train_steps=required_int("minimum_train_steps"),
        gap_steps=int(section.get("gap_steps", 0)),
    )


@dataclass(frozen=True)
class SplitManifest:
    """Everything an official run (or a human) needs to trust a frozen split."""

    geometry: SplitGeometry
    status: str
    train_path: str
    train_hash: str
    assignment_hash: str
    generated_at: str
    git_revision: str
    folds: List[Dict[str, Any]]
    totals: Dict[str, Any]
    config_provenance: Dict[str, Any]
    code_provenance: Dict[str, str]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "split": self.geometry.as_dict(),
            "status": self.status,
            "train_path": self.train_path,
            "train_hash": self.train_hash,
            "assignment_hash": self.assignment_hash,
            "generated_at": self.generated_at,
            "git_revision": self.git_revision,
            "folds": self.folds,
            "totals": self.totals,
            "config_provenance": self.config_provenance,
            "code_provenance": self.code_provenance,
        }

    @staticmethod
    def from_dict(payload: Mapping[str, Any]) -> "SplitManifest":
        section = dict(payload.get("split", {}))
        geometry = SplitGeometry(
            split_id=str(section.get("split_id", "")),
            strategy=str(section.get("strategy", "")),
            n_splits=int(section.get("n_splits", -1)),
            time_column=str(section.get("time_column", "")),
            id_column=str(section.get("id_column", "")),
            validation_steps=int(section.get("validation_steps", -1)),
            minimum_train_steps=int(section.get("minimum_train_steps", -1)),
            gap_steps=int(section.get("gap_steps", -1)),
        )
        return SplitManifest(
            geometry=geometry,
            status=str(payload.get("status", "")),
            train_path=str(payload.get("train_path", "")),
            train_hash=str(payload.get("train_hash", "")),
            assignment_hash=str(payload.get("assignment_hash", "")),
            generated_at=str(payload.get("generated_at", "")),
            git_revision=str(payload.get("git_revision", "")),
            folds=list(payload.get("folds", [])),
            totals=dict(payload.get("totals", {})),
            config_provenance=dict(payload.get("config_provenance", {})),
            code_provenance=dict(payload.get("code_provenance", {})),
        )


def assignments_signature(assignments: pd.DataFrame) -> str:
    """Hash the compact validation table so tampering is independently detectable.

    Mirrors ``drought_forecast.splits.split_signature``'s technique. The
    caller is responsible for sorting deterministically (by ``fold``, ``ID``)
    before calling this -- :func:`build_validation_assignments` always does
    -- so the resulting hash is a pure function of the semantic ID -> fold ->
    mask mapping, never of incidental input row order.
    """

    if list(assignments.columns) != ASSIGNMENT_COLUMNS:
        raise SplitFreezeError(f"Assignments must have ordered columns {ASSIGNMENT_COLUMNS}")
    payload = assignments.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _resolve_needed_columns(
    csv_path: Path, id_column: str, extra: Sequence[str] = ()
) -> List[str]:
    """Read only a CSV's header to determine the minimal column set needed.

    ``infer_schema`` only inspects column NAMES, never data, so running it
    against a zero-row frame built from just the header is safe and lets a
    large Train.csv be re-read with ``usecols`` restricted to only the
    columns the split actually needs (id, time, latitude, longitude, plus
    any ``extra`` columns present) instead of all thirteen.
    """

    header = pd.read_csv(csv_path, nrows=0)
    schema = infer_schema(header, id_column=id_column)
    needed = {schema.id_column}
    for column in (schema.date_column, schema.latitude_column, schema.longitude_column):
        if column is not None:
            needed.add(column)
    needed.update(column for column in extra if column in header.columns)
    return [column for column in header.columns if column in needed]


def _describe_positions(times: pd.Series, positions: np.ndarray) -> Dict[str, Any]:
    subset = times.iloc[positions]
    return {
        "min_time": subset.min().strftime("%Y-%m-%d"),
        "max_time": subset.max().strftime("%Y-%m-%d"),
        "rows": int(len(positions)),
        "unique_months": int(subset.nunique()),
    }


def build_validation_assignments(
    train: pd.DataFrame,
    geometry: SplitGeometry,
    tws_column: str = DEFAULT_TWS_COLUMN,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Compute the frozen split's folds and the compact validation-only table.

    Returns ``(assignments, fold_summaries)``. ``assignments`` has exactly
    ``ASSIGNMENT_COLUMNS`` and one row per validation observation, sorted by
    ``(fold, ID)`` -- so its serialized form, and therefore
    :func:`assignments_signature`, depends only on the semantic ID -> fold ->
    mask mapping, never on ``train``'s incoming row order (proven by
    ``tests/test_split_freeze.py::test_freeze_is_invariant_to_input_row_order``).

    The masking simulation is applied separately PER FOLD, using only that
    fold's own validation rows as the reference population -- never Train,
    never another fold's validation rows -- per
    ``drought_forecast.availability``'s module docstring.
    """

    id_column = geometry.id_column
    schema = infer_schema(train, id_column=id_column)
    splits = make_expanding_window_splits(
        train,
        n_splits=geometry.n_splits,
        date_column=geometry.time_column,
        id_column=id_column,
        min_train_periods=geometry.minimum_train_steps,
        validation_periods=geometry.validation_steps,
        gap=geometry.gap_steps,
    )
    assert_chronological_splits(
        train, splits, date_column=geometry.time_column, id_column=id_column
    )

    space_time = extract_spatiotemporal(train, schema=schema, strict=True)
    times = space_time["timestamp"]
    ids = train[schema.id_column].astype(str)

    records: List[pd.DataFrame] = []
    fold_summaries: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for fold, (train_index, validation_index) in enumerate(splits):
        train_positions = np.asarray(train_index, dtype=int)
        validation_positions = np.asarray(validation_index, dtype=int)

        fold_ids = ids.iloc[validation_positions]
        duplicate_within_fold = fold_ids[fold_ids.duplicated()].tolist()
        if duplicate_within_fold:
            raise SplitFreezeError(
                f"Fold {fold} assigns the same ID to validation more than once: "
                f"{duplicate_within_fold[:5]}"
            )
        overlap = seen_ids & set(fold_ids)
        if overlap:
            raise SplitFreezeError(
                f"Fold {fold} re-assigns {len(overlap)} ID(s) already used by an earlier "
                "fold's validation set; every validation ID must occur exactly once"
            )
        seen_ids.update(fold_ids)

        if tws_column in train.columns:
            really_missing = int(train[tws_column].iloc[validation_positions].isna().sum())
            if really_missing:
                raise SplitFreezeError(
                    f"Fold {fold}: {really_missing} validation row(s) have a genuinely "
                    f"missing {tws_column!r} in Train.csv itself -- the frozen "
                    "simulated_tws_t_masked column assumes Train's TWS_t is always "
                    "naturally present, so it only ever encodes the simulated rule, never "
                    "real missingness; investigate before freezing"
                )

        validation_frame = train.iloc[validation_positions]
        validation_schema = infer_schema(validation_frame, id_column=id_column)
        fold_mask = simulate_tws_t_availability_mask(
            validation_frame, schema=validation_schema, id_column=id_column
        )
        fold_table = pd.DataFrame(
            {
                "fold": fold,
                "ID": fold_ids.to_numpy(),
                "validation_time": times.iloc[validation_positions]
                .dt.strftime("%Y-%m-%d")
                .to_numpy(),
                "simulated_tws_t_masked": fold_mask.to_numpy(dtype=bool),
            }
        )
        records.append(fold_table)

        train_stats = _describe_positions(times, train_positions)
        validation_stats = _describe_positions(times, validation_positions)
        fold_summaries.append(
            {
                "fold": fold,
                "train_through": train_stats["max_time"],
                "train_rows": train_stats["rows"],
                "train_unique_months": train_stats["unique_months"],
                "validation_start": validation_stats["min_time"],
                "validation_end": validation_stats["max_time"],
                "validation_rows": validation_stats["rows"],
                "validation_unique_months": validation_stats["unique_months"],
                "masked_rows": int(fold_mask.sum()),
                "visible_rows": int((~fold_mask).sum()),
            }
        )

    assignments = pd.concat(records, ignore_index=True)
    assignments = assignments.sort_values(["fold", "ID"], kind="mergesort").reset_index(drop=True)
    assignments = assignments.loc[:, ASSIGNMENT_COLUMNS]

    duplicated_ids = assignments["ID"][assignments["ID"].duplicated()]
    if not duplicated_ids.empty:
        raise SplitFreezeError(
            "Every validation ID must occur exactly once across the whole frozen split; "
            f"found repeats: {sorted(set(duplicated_ids))[:5]}"
        )

    return assignments, fold_summaries


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def _git_revision(project_root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return completed.stdout.strip()


_CODE_DEPENDENCIES = ("split_freeze.py", "splits.py", "availability.py", "schema.py")


def _code_provenance() -> Dict[str, str]:
    package_dir = Path(__file__).resolve().parent
    hashes: Dict[str, str] = {}
    for name in _CODE_DEPENDENCIES:
        path = package_dir / name
        if path.is_file():
            hashes[name] = sha256_file(path)
    return hashes


def freeze_primary_split(
    train_path: PathLike,
    split_config_path: PathLike,
    output_dir: PathLike,
    *,
    tws_column: str = DEFAULT_TWS_COLUMN,
    force: bool = False,
    project_root: Optional[PathLike] = None,
) -> SplitManifest:
    """Freeze the primary validation split into a durable, tamper-evident artifact.

    Refuses to silently overwrite an existing frozen artifact at
    ``output_dir`` unless ``force=True`` -- callers must explicitly opt into
    replacing a previously frozen split, exactly like ``run_experiment``
    refuses to silently overwrite an existing run directory.
    """

    train_file = Path(train_path)
    split_config_file = Path(split_config_path)
    destination = Path(output_dir)
    manifest_path = destination / MANIFEST_FILENAME
    assignments_path = destination / ASSIGNMENTS_FILENAME

    if not force and (manifest_path.exists() or assignments_path.exists()):
        raise FileExistsError(
            f"Refusing to silently overwrite an existing frozen split at {destination}; "
            "pass force=True (CLI: --force) only after deliberately reviewing what would "
            "change -- freezing a new split geometry should normally use a new split ID "
            "and a new output directory instead"
        )

    split_config = load_yaml(split_config_file)
    geometry = geometry_from_split_config(split_config)

    needed_columns = _resolve_needed_columns(
        train_file, geometry.id_column, extra=(tws_column,)
    )
    train, train_hash = read_csv_with_hash(train_file, usecols=needed_columns, low_memory=False)
    assignments, fold_summaries = build_validation_assignments(
        train, geometry, tws_column=tws_column
    )
    assignment_hash = assignments_signature(assignments)
    split_config_hash = sha256_file(split_config_file)

    totals = {
        "validation_rows": int(len(assignments)),
        "masked_rows": int(assignments["simulated_tws_t_masked"].sum()),
        "visible_rows": int((~assignments["simulated_tws_t_masked"]).sum()),
        "train_rows": int(len(train)),
    }

    root = Path(project_root) if project_root is not None else Path.cwd()
    manifest = SplitManifest(
        geometry=geometry,
        status=STATUS_FROZEN,
        train_path=_relative_or_absolute(train_file, root),
        train_hash=train_hash,
        assignment_hash=assignment_hash,
        generated_at=datetime.now(timezone.utc).isoformat(),
        git_revision=_git_revision(root),
        folds=fold_summaries,
        totals=totals,
        config_provenance={
            "split_config_path": _relative_or_absolute(split_config_file, root),
            "split_config_hash": split_config_hash,
        },
        code_provenance=_code_provenance(),
    )

    destination.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(assignments_path, index=False, lineterminator="\n")
    manifest_path.write_text(yaml.safe_dump(manifest.as_dict(), sort_keys=False), encoding="utf-8")
    return manifest


def frozen_split_problems(
    frozen_dir: PathLike,
    *,
    train_path: PathLike,
    split_config: Mapping[str, Any],
    tws_column: str = DEFAULT_TWS_COLUMN,
) -> List[str]:
    """Return every reason a frozen split artifact cannot be trusted -- empty when it can.

    Never raises for an ordinary missing/stale/tampered/provisional/
    mismatched artifact; callers that need a hard gate should call
    :func:`verify_frozen_split` instead. Collects every independent problem
    rather than stopping at the first, matching this repository's other
    tolerant ``*_problems`` helpers (``data.official_mode_problems`` etc).
    """

    problems: List[str] = []
    destination = Path(frozen_dir)
    manifest_path = destination / MANIFEST_FILENAME
    assignments_path = destination / ASSIGNMENTS_FILENAME

    if not manifest_path.is_file():
        problems.append(f"Frozen split manifest is missing: {manifest_path}")
    if not assignments_path.is_file():
        problems.append(f"Frozen split assignments file is missing: {assignments_path}")
    if problems:
        return problems  # nothing else is checkable without these two files

    try:
        manifest = SplitManifest.from_dict(load_yaml(manifest_path))
    except Exception as exc:  # noqa: BLE001 - any parse failure is itself a hard problem
        return [f"Frozen split manifest at {manifest_path} could not be parsed: {exc}"]

    if manifest.status != STATUS_FROZEN:
        problems.append(
            f"Frozen split status is {manifest.status!r}, expected {STATUS_FROZEN!r} "
            "(a provisional or draft split artifact cannot be used for an official run)"
        )

    try:
        requested = geometry_from_split_config(split_config)
    except SplitFreezeError as exc:
        problems.append(f"Configured split cannot be compared to the frozen artifact: {exc}")
        requested = None
    if requested is not None and manifest.geometry != requested:
        problems.append(
            "Frozen split artifact is semantically different from the configured split: "
            f"frozen={manifest.geometry.as_dict()} configured={requested.as_dict()}"
        )

    train_file = Path(train_path)
    if not train_file.is_file():
        problems.append(f"Train file to verify against does not exist: {train_file}")
    else:
        current_train_hash = sha256_file(train_file)
        if current_train_hash != manifest.train_hash:
            problems.append(
                "Train.csv has changed since the split was frozen (stale artifact): "
                f"frozen_hash={manifest.train_hash} current_hash={current_train_hash}"
            )

    try:
        assignments = pd.read_csv(assignments_path, low_memory=False)
    except Exception as exc:  # noqa: BLE001
        return problems + [
            f"Frozen split assignments at {assignments_path} could not be read: {exc}"
        ]

    if list(assignments.columns) != ASSIGNMENT_COLUMNS:
        problems.append(
            f"Frozen split assignments must have columns {ASSIGNMENT_COLUMNS}; "
            f"found {list(assignments.columns)}"
        )
        return problems  # hashing/reproduction checks below assume the right shape

    current_assignment_hash = assignments_signature(assignments)
    if current_assignment_hash != manifest.assignment_hash:
        problems.append(
            "Frozen split assignments file does not match its manifest hash (tampered "
            f"artifact): manifest_hash={manifest.assignment_hash} "
            f"file_hash={current_assignment_hash}"
        )
    duplicated = assignments["ID"][assignments["ID"].duplicated()]
    if not duplicated.empty:
        problems.append(
            f"Frozen split assignments contain repeated validation ID(s): "
            f"{sorted(set(duplicated))[:5]}"
        )

    # Defense in depth: never trust the recorded artifact alone. Recompute
    # the split fresh from the CURRENT train file -- only reached once the
    # hash check above has already confirmed it is byte-identical to what
    # was frozen -- and confirm the semantic ID -> fold -> mask mapping this
    # run would actually produce today still matches the frozen mapping
    # exactly. A code change to make_expanding_window_splits or
    # simulate_tws_t_availability_mask after freezing (not merely a changed
    # Train.csv, which the hash check above already catches) is exactly what
    # this catches ("frozen assignments cannot be reproduced").
    if not problems and train_file.is_file():
        try:
            needed_columns = _resolve_needed_columns(
                train_file, manifest.geometry.id_column, extra=(tws_column,)
            )
            fresh_train = pd.read_csv(train_file, usecols=needed_columns, low_memory=False)
            fresh_assignments, _ = build_validation_assignments(
                fresh_train, manifest.geometry, tws_column=tws_column
            )
        except Exception as exc:  # noqa: BLE001
            problems.append(
                f"Frozen split could not be reproduced from the current Train file: {exc}"
            )
        else:
            if not fresh_assignments.reset_index(drop=True).equals(
                assignments.loc[:, ASSIGNMENT_COLUMNS].reset_index(drop=True)
            ):
                problems.append(
                    "Frozen split assignments cannot be reproduced from the current Train "
                    "file and split code -- the recomputed ID/fold/mask mapping differs "
                    "from the frozen artifact even though Train.csv's hash matches"
                )

    return problems


def verify_frozen_split(
    frozen_dir: PathLike,
    *,
    train_path: PathLike,
    split_config: Mapping[str, Any],
    tws_column: str = DEFAULT_TWS_COLUMN,
) -> SplitManifest:
    """Raise ``SplitFreezeError`` unless the frozen split is fully trustworthy.

    Returns the parsed :class:`SplitManifest` when every check passes.
    """

    problems = frozen_split_problems(
        frozen_dir, train_path=train_path, split_config=split_config, tws_column=tws_column
    )
    if problems:
        raise SplitFreezeError(
            f"Frozen split artifact at {frozen_dir} is not usable for an official run: "
            + "; ".join(problems)
        )
    return SplitManifest.from_dict(load_yaml(Path(frozen_dir) / MANIFEST_FILENAME))


def load_frozen_assignments(frozen_dir: PathLike) -> pd.DataFrame:
    """Read a frozen split's compact validation table without any trust checks.

    Callers that need to USE the frozen ``simulated_tws_t_masked`` column
    (e.g. Phase 3's mask-aware training) should call :func:`verify_frozen_split`
    first and only read the assignments after it succeeds -- this helper is
    a thin, unchecked convenience for callers (tests, notebooks) that have
    already verified the artifact themselves, or are deliberately inspecting
    an unverified one.
    """

    path = Path(frozen_dir) / ASSIGNMENTS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"Frozen split assignments file is missing: {path}")
    return pd.read_csv(path, low_memory=False)
