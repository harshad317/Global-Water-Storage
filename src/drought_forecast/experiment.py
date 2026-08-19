"""Configuration-driven, auditable cross-validation experiment runner."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import yaml

from .config import load_yaml, resolve_from
from .data import (
    DATA_MODE_OFFICIAL,
    DATA_MODE_SYNTHETIC,
    IMMUTABLE_SOURCE_FILENAMES,
    REQUIRED_OFFICIAL_PATH_KEYS,
    CompetitionData,
    load_competition_data,
    official_mode_problems,
    parse_contract_source_hashes_from_text,
    read_csv_with_hash,
    read_text_with_hash,
    resolve_data_mode,
    sha256_file,
)
from .features import build_features, select_configured_feature_columns
from .metrics import evaluate_forecast, grouped_metrics, rmse
from .models import (
    create_estimator,
    feature_importance,
    fit_estimator,
    persistence_values,
    split_model_config,
    target_transform_from_config,
)
from .recursive import RecursiveCVResult, run_recursive_cv
from .reporting import write_run_report
from .schema import ID_COLUMN, TARGET_COLUMN, SchemaError, extract_spatiotemporal, infer_schema
from .split_freeze import SplitFreezeError, load_frozen_assignments, verify_frozen_split
from .splits import (
    freeze_split_assignments,
    make_expanding_window_splits,
    make_spatial_block_splits,
    make_spatiotemporal_splits,
    spatial_block_labels,
    split_signature,
)


PathLike = Union[str, Path]
IndexSplit = Tuple[np.ndarray, np.ndarray]

EXPERIMENT_REGISTRY_COLUMNS = [
    "run_id",
    "git_sha",
    "data_hash",
    "split_id",
    "seed",
    "features",
    "model",
    "oof_rmse",
    "spatial_rmse",
    "extreme_rmse",
    "runtime_seconds",
    "model_size_mb",
    "status",
    "notes",
]

SUBMISSION_REGISTRY_COLUMNS = [
    "submission_id",
    "run_ids",
    "local_rmse",
    "public_rmse",
    "submitted_at",
    "file_hash",
    "selected_for_private",
    "human_approved_at",
    "human_approved_by",
    "notes",
]


@dataclass(frozen=True)
class ResolvedExperimentConfig:
    experiment_path: Path
    experiment: Dict[str, Any]
    data_path: Path
    data: Dict[str, Any]
    split_path: Path
    split: Dict[str, Any]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "experiment_config_path": str(self.experiment_path),
            "data_config_path": str(self.data_path),
            "split_config_path": str(self.split_path),
            "experiment_config": self.experiment,
            "data_config": self.data,
            "split_config": self.split,
        }


@dataclass(frozen=True)
class ExperimentResult:
    run_id: str
    run_dir: Path
    metrics: Dict[str, Any]
    metadata: Dict[str, Any]
    oof_predictions_path: Path
    test_predictions_path: Path
    report_path: Path
    resolved_config_path: Path


@dataclass
class _CVResult:
    oof_frame: pd.DataFrame
    test_frame: Optional[pd.DataFrame]
    fold_metrics: pd.DataFrame
    feature_importance: Optional[pd.DataFrame]
    assignments: pd.DataFrame
    split_hash: str
    model_paths: List[Path]


def resolve_experiment_config(config_path: PathLike) -> ResolvedExperimentConfig:
    """Load the experiment plus its referenced data and split configurations."""

    experiment_path = Path(config_path).resolve()
    experiment = load_yaml(experiment_path)
    if "data_config" not in experiment or "split_config" not in experiment:
        raise ValueError("Experiment config requires data_config and split_config")
    data_path = resolve_from(experiment_path, experiment["data_config"])
    split_path = resolve_from(experiment_path, experiment["split_config"])
    return ResolvedExperimentConfig(
        experiment_path=experiment_path,
        experiment=experiment,
        data_path=data_path,
        data=load_yaml(data_path),
        split_path=split_path,
        split=load_yaml(split_path),
    )


load_experiment_config = resolve_experiment_config


def _resolve_data_path(resolved: ResolvedExperimentConfig, key: str) -> Optional[Path]:
    paths = dict(resolved.data.get("paths", {}))
    value = paths.get(key)
    if value in (None, "", "null"):
        return None
    return resolve_from(resolved.data_path, str(value))


def _check_verification_yaml(gate: Mapping[str, Any], resolved: ResolvedExperimentConfig) -> Any:
    """Validate ``data/verification.yaml``'s human sign-off (status, reviewer,
    reviewed_at) and return its recorded ``contract_sha256`` UNCHANGED (not
    normalized) -- the one remaining step, comparing that hash against the
    actual contract's current bytes, is left to the caller, since
    ``enforce_data_verification`` and ``_verify_and_parse_contract`` obtain
    those bytes differently (a plain ``sha256_file`` re-hash for
    ``enforce_data_verification``'s existing standalone callers; a single
    atomic ``read_text_with_hash`` for ``_verify_and_parse_contract``,
    GATE-001 correction round 6, item 2). Shared so the two can never drift
    apart on what a "verified" ``verification.yaml`` requires or how they
    describe a problem with it.

    Raises ``PermissionError`` with the exact messages
    ``enforce_data_verification`` has always raised for these checks, so no
    caller's exception-message assertions change.
    """

    verification_value = gate.get("verification_file")
    if not verification_value:
        raise PermissionError("Data verification is required but verification_file is missing")
    verification_path = resolve_from(resolved.data_path, str(verification_value))
    if not verification_path.is_file():
        raise PermissionError("Data verification file is missing: %s" % verification_path)
    verification = load_yaml(verification_path)
    accepted = str(gate.get("accepted_status", "verified")).strip().lower()
    actual_status = str(verification.get("status", "unverified")).strip().lower()
    if actual_status != accepted:
        raise PermissionError(
            "Data contract is not human-verified (status=%r); run inspection and review it"
            % actual_status
        )
    reviewer = verification.get("reviewer")
    reviewed_at = verification.get("reviewed_at")
    expected_hash = verification.get("contract_sha256")
    if not reviewer or not reviewed_at or not expected_hash:
        raise PermissionError(
            "Verified data state requires reviewer, reviewed_at, and contract_sha256"
        )
    return expected_hash


def enforce_data_verification(resolved: ResolvedExperimentConfig) -> None:
    """Block official experiments until a human-approved contract hash matches.

    Synthetic/test configs can omit ``human_gate``. Checked-in competition
    configs require it, so an unattended loop cannot silently train against an
    unreviewed schema or a contract that changed after approval.
    """

    gate_value = resolved.data.get("human_gate", {})
    if not isinstance(gate_value, Mapping):
        raise TypeError("data human_gate must be a mapping")
    gate = dict(gate_value)
    if not bool(gate.get("require_verified_contract", False)):
        return
    expected_hash = _check_verification_yaml(gate, resolved)
    contract_path = _resolve_data_path(resolved, "data_contract")
    if contract_path is None or not contract_path.is_file():
        raise PermissionError("The reviewed data contract file is missing")
    actual_hash = sha256_file(contract_path)
    if str(expected_hash).strip().lower() != actual_hash:
        raise PermissionError(
            "The data contract changed after approval; expected %s but found %s"
            % (expected_hash, actual_hash)
        )


def _official_paths(resolved: ResolvedExperimentConfig) -> Dict[str, Optional[Path]]:
    """Resolve the six required official paths (``REQUIRED_OFFICIAL_PATH_KEYS``)
    from THIS config's own, freshly loaded ``data_config`` -- the runner's
    equivalent of ``audit.py``'s trusted-root resolution, since for the
    runner (deciding live, at the moment it is about to run) its own
    just-loaded config IS the freshest available source, unlike a completed
    run's persisted artifacts.
    """

    return {key: _resolve_data_path(resolved, key) for key in REQUIRED_OFFICIAL_PATH_KEYS}


def _resolve_and_check_source_path(
    resolved: ResolvedExperimentConfig, key: str, required_filename: str
) -> Path:
    """Resolve one of the five official source paths and enforce
    ``IMMUTABLE_SOURCE_FILENAMES``'s exact required filename for it.

    Shared by ``enforce_source_immutability`` (hash-only preflight) and
    ``_load_data``'s atomic hash-and-parse step, so the two can never
    silently disagree about which file a key resolves to or what counts as
    a validly named path for it.
    """

    path = _resolve_data_path(resolved, key)
    if path is None:
        raise PermissionError(
            "GATE-001: data_config.paths.%s is required for an official run but is not "
            "configured" % key
        )
    if path.name != required_filename:
        raise PermissionError(
            "GATE-001: data_config.paths.%s must resolve to a file named %r, found %r at "
            "%s (duplicated, swapped, aliased, or incorrectly named source paths are "
            "rejected)" % (key, required_filename, path.name, path)
        )
    if not path.is_file():
        raise PermissionError(
            "GATE-001: approved source file for %r does not exist: %s" % (key, path)
        )
    return path


def _approved_hash_for(
    contract_hashes: Mapping[str, str], key: str, required_filename: str, path: Path
) -> str:
    """Look up the signed contract's approved hash for one required filename."""

    if required_filename not in contract_hashes:
        raise PermissionError(
            "GATE-001: signed data contract has no approved Source files entry for %r "
            "(configured %s at %s)" % (key, required_filename, path)
        )
    return contract_hashes[required_filename]


def _verify_and_parse_contract(
    resolved: ResolvedExperimentConfig, contract_path: Path
) -> Dict[str, str]:
    """Read the signed data contract's bytes exactly once, deriving BOTH the
    human/contract verification check (``data/verification.yaml``'s sign-off
    and its ``contract_sha256`` against THIS read's hash) AND the parsed
    Source files table from that SAME in-memory copy (GATE-001 correction
    round 6, item 2) -- never ``enforce_data_verification``'s separate
    ``sha256_file(path)`` call followed by a separate
    ``parse_contract_source_hashes(path)`` call, each an independent disk
    read of the same file. Shared by ``enforce_source_immutability`` and
    ``_load_data`` so neither call site separately re-reads the contract for
    the same purpose, and so the two can never silently disagree about what
    "verified" means.

    Callers must only invoke this for a config already established as
    official (``data_mode == "official"`` and ``official_mode_problems``
    found no inconsistency, so ``human_gate.require_verified_contract`` is
    known true) -- this function does not itself check whether verification
    is required, unlike ``enforce_data_verification``, which remains the
    standalone, general-purpose gate for callers (e.g. ``test_data_gate.py``)
    that need that upfront ``require_verified_contract`` check too.
    ``contract_path`` must already be confirmed to exist -- callers already
    do this to produce their own "reviewed data contract file is missing"
    message with call-site-specific wording.

    Returns the parsed ``{filename: sha256_hex}`` Source files mapping.
    Raises ``PermissionError`` -- matching ``enforce_data_verification``'s
    existing exceptions and messages exactly for the checks this shares with
    it, so callers keep one exception type and existing error-message
    assertions keep working regardless of which of the two now performs the
    check.
    """

    gate_value = resolved.data.get("human_gate", {})
    if not isinstance(gate_value, Mapping):
        raise TypeError("data human_gate must be a mapping")
    gate = dict(gate_value)
    expected_hash = _check_verification_yaml(gate, resolved)
    contract_text, contract_hash = read_text_with_hash(contract_path)
    if str(expected_hash).strip().lower() != contract_hash:
        raise PermissionError(
            "The data contract changed after approval; expected %s but found %s"
            % (expected_hash, contract_hash)
        )
    try:
        return parse_contract_source_hashes_from_text(contract_text, contract_path)
    except SchemaError as exc:
        raise PermissionError(
            "GATE-001: signed data contract's Source files table is invalid: %s" % exc
        ) from None


def enforce_source_immutability(resolved: ResolvedExperimentConfig) -> Dict[str, str]:
    """GATE-001: block an official run unless all five approved source files
    are still byte-identical to what the signed data contract approved.

    ``docs/data_contract.md`` is a generated evidence snapshot, not approval
    by itself: a stale-but-still-hash-matching contract proves nothing about
    whether the CURRENT raw files were swapped or edited after that snapshot
    was taken. Real approval is ``data/verification.yaml`` (human status,
    reviewer, date, and contract hash -- checked by ``enforce_data_verification``,
    reused verbatim here as step one) *plus* the five official files still
    matching the hashes the signed contract recorded for them at review time.

    This only applies to an "official" config -- decided EXCLUSIVELY by the
    explicit, top-level ``data_config.data_mode`` field (GATE-001 correction
    round 5, item 1), never inferred from ``human_gate``, from any path being
    configured or absent, or from anything else. ``data_mode`` must be
    exactly ``"official"`` or ``"synthetic"``; a missing or invalid value
    raises immediately -- synthetic is never the silent default. A
    ``"synthetic"`` declaration is honored unconditionally: no further checks
    below apply, regardless of what ``human_gate`` or ``paths`` also happen
    to contain. This retires round 3/4's "does this structurally look
    official" heuristic (``classify_data_gate``/``OFFICIAL_ONLY_PATH_KEYS``)
    entirely -- an explicit human declaration replaces inferring official-ness
    from partial signals.

    An explicit ``data_mode: official`` is not, by itself, sufficient to
    proceed: it must also be internally consistent (GATE-001 correction
    round 5, item 2), checked via ``data.official_mode_problems`` -- the SAME
    function ``audit.py`` calls, so the two can never disagree --
    which requires BOTH ``human_gate.require_verified_contract: true`` AND
    every one of ``REQUIRED_OFFICIAL_PATH_KEYS`` (the five
    ``IMMUTABLE_SOURCE_FILENAMES`` keys plus ``data_contract``) to be
    configured. Any missing piece raises before anything else below runs.
    ``immutability.verify_hash_before_each_run`` remains documentation, not a
    trigger, and is never consulted here -- deleting it or setting it
    ``false`` cannot skip this gate.

    Must be called before a run directory is created, any artifact is
    written, any CSV is loaded, or anything is fit -- callers must not do any
    of that first and rely on this to unwind it; it raises before there is
    anything to unwind. This is a fast, hash-only check (it never parses a
    CSV). ``_load_data`` performs a SECOND, atomic hash-and-parse check
    immediately before the CSVs are actually read into memory (GATE-001
    correction round 3, item 4), closing the window between this preflight
    call and the data actually being loaded more strongly than a second,
    separate re-hash could (see ``_load_data``'s docstring).

    Each of the five configured paths must resolve to a file whose exact
    name matches ``IMMUTABLE_SOURCE_FILENAMES``'s mapped filename for that
    key (e.g. ``paths.train`` must name a file literally called
    ``Train.csv``) -- this rejects a duplicated, swapped, aliased, or
    otherwise incorrectly named path even when it happens to point at some
    other validly-approved file, and structurally guarantees the five
    resolved paths are distinct (see ``IMMUTABLE_SOURCE_FILENAMES``'s
    docstring in data.py).

    Returns ``{key: sha256_hex}`` for the five verified files (empty for a
    non-official config). Callers should record this directly into run
    provenance so ``audit_run`` can later re-derive and cross-check the same
    evidence independently, rather than trusting this recording by itself.

    Raises ``PermissionError`` -- the same exception ``enforce_data_verification``
    raises, so callers keep one exception type to guard against -- fail-closed
    on a missing configured path, a wrongly named path, a missing file, a
    missing/malformed/duplicate contract hash entry, or any hash mismatch.
    """

    # GATE-001 correction round 5, item 1: data_mode is the ONE explicit
    # signal for official-vs-synthetic. Missing or invalid must fail --
    # never be silently treated as synthetic -- and this must be the very
    # first thing checked, before any other section of the config is even
    # consulted.
    data_mode = resolve_data_mode(resolved.data)
    if data_mode is None:
        raise PermissionError(
            "GATE-001: data_config.data_mode must be explicitly set to 'official' or "
            "'synthetic'; it is missing or invalid. A config cannot be run without an "
            "explicit, human-declared data_mode -- synthetic is never inferred from a "
            "missing value."
        )
    if data_mode == DATA_MODE_SYNTHETIC:
        return {}

    # data_mode == "official" from here on. GATE-001 correction round 5, item
    # 2: an explicit official declaration must also be internally consistent
    # -- human_gate.require_verified_contract true AND every required
    # official path configured -- checked via the SAME shared function
    # audit.py uses, before creating a run directory or doing anything else.
    gate_value = resolved.data.get("human_gate", {})
    if not isinstance(gate_value, Mapping):
        raise TypeError("data human_gate must be a mapping")
    official_paths = _official_paths(resolved)
    problems = official_mode_problems(gate_value, official_paths)
    if problems:
        raise PermissionError(
            "GATE-001: data_config.data_mode is 'official' but this config is not "
            "internally consistent: %s -- an official config must set "
            "human_gate.require_verified_contract: true AND configure every required "
            "official path before a run directory can be created" % "; ".join(problems)
        )

    # Step 1: the existing, already-approved human-sign-off + contract-hash
    # gate, PLUS the contract's parsed Source files table -- from ONE atomic
    # read of the contract (GATE-001 correction round 6, item 2), shared with
    # _load_data's own official branch via _verify_and_parse_contract,
    # instead of enforce_data_verification's separate sha256_file(path) call
    # followed by a separate parse_contract_source_hashes(path) call.
    contract_path = official_paths["data_contract"]
    if contract_path is None or not contract_path.is_file():
        raise PermissionError("The reviewed data contract file is missing")
    contract_hashes = _verify_and_parse_contract(resolved, contract_path)

    verified: Dict[str, str] = {}
    resolved_source_paths: Dict[str, Path] = {}
    for key, required_filename in IMMUTABLE_SOURCE_FILENAMES.items():
        path = _resolve_and_check_source_path(resolved, key, required_filename)
        approved_hash = _approved_hash_for(contract_hashes, key, required_filename, path)
        current_hash = sha256_file(path)
        if current_hash != approved_hash:
            raise PermissionError(
                "GATE-001: %s changed after contract approval (approved=%s current=%s); "
                "re-inspect and re-approve before running"
                % (required_filename, approved_hash, current_hash)
            )
        verified[key] = current_hash
        resolved_source_paths[key] = path

    # Defense in depth: given the per-key exact-filename check above and
    # IMMUTABLE_SOURCE_FILENAMES's five pairwise-distinct required names,
    # this can never actually fail -- two different required names can never
    # both match the same path's .name. Kept explicit so "five distinct
    # resolved files" is an asserted invariant, not merely an emergent
    # property that a future edit to the mapping could silently break.
    resolved_distinct = {path.resolve() for path in resolved_source_paths.values()}
    if len(resolved_distinct) != len(resolved_source_paths):
        raise PermissionError(
            "GATE-001: the five approved source paths must resolve to five distinct files; "
            "found %d distinct path(s) among %s"
            % (len(resolved_distinct), sorted(str(path) for path in resolved_source_paths.values()))
        )
    return verified


def _frozen_split_dir(resolved: ResolvedExperimentConfig) -> Optional[Path]:
    """Resolve ``split.frozen_dir`` from the split config, or ``None`` if absent.

    Shared by :func:`enforce_frozen_split` and Phase 3's mask-aware validation
    lookup so the two can never resolve a different directory for the same
    split config.
    """

    section = dict(resolved.split.get("split", resolved.split))
    frozen_value = section.get("frozen_dir")
    if not frozen_value:
        return None
    return resolve_from(resolved.split_path, str(frozen_value))


def enforce_frozen_split(resolved: ResolvedExperimentConfig) -> Dict[str, Any]:
    """VAL-001: for a split config that declares a frozen artifact, block an
    official run unless that artifact is a trustworthy, independently
    verified frozen split -- never a stale, tampered, provisional, or
    semantically different one silently accepted.

    Gated on TWO independent, explicit signals, both opt-in:

    1. ``data_config.data_mode == "official"`` -- the same signal
       ``enforce_source_immutability`` uses. A synthetic config is
       unconditionally exempt.
    2. The split YAML (``resolved.split``) declaring an explicit
       ``split.frozen_dir`` -- naming a directory produced by
       ``drought_forecast.split_freeze.freeze_primary_split``
       (``scripts/freeze_split.py freeze``).

    An official config whose split does NOT declare ``frozen_dir`` is left
    untouched by this function (returns ``{}``) -- this gate only ever
    tightens behavior for a split that has actually opted into being frozen
    (``configs/split_primary.yaml``, VAL-001's real primary split, from this
    round onward); every other official config or test fixture that never
    mentions ``frozen_dir`` behaves exactly as it did before this gate
    existed, including GATE-001's own 139-test suite of synthetic official
    fixtures that predate VAL-001 and intentionally exercise unrelated
    source-immutability concerns with a split recomputed on the fly.

    ``drought_forecast.split_freeze.verify_frozen_split`` does the actual
    checking once ``frozen_dir`` is present -- missing/provisional/stale/
    tampered/semantically-different artifacts, and a live re-derivation
    proving the frozen ID/fold/mask mapping is still reproducible from the
    CURRENT Train file and the CURRENT split code, not merely trusted from
    what was recorded when it was frozen.

    Must run before a run directory is created, matching
    ``enforce_source_immutability``'s own timing contract -- called
    immediately after it in ``run_experiment``, still before anything else.

    Returns the frozen split's manifest as a plain dict (``{}`` when no
    ``frozen_dir`` applies) so callers can record it directly into run
    provenance, the same pattern ``enforce_source_immutability`` already
    uses for ``verified_source_hashes``.
    """

    if resolve_data_mode(resolved.data) != DATA_MODE_OFFICIAL:
        return {}

    frozen_dir = _frozen_split_dir(resolved)
    if frozen_dir is None:
        return {}
    train_path = _resolve_data_path(resolved, "train")
    if train_path is None:
        raise PermissionError(
            "VAL-001: data_config.paths.train is required to verify the frozen split"
        )
    try:
        manifest = verify_frozen_split(
            frozen_dir, train_path=train_path, split_config=resolved.split
        )
    except SplitFreezeError as exc:
        raise PermissionError(f"VAL-001: {exc}") from None
    return manifest.as_dict()


def _load_data(resolved: ResolvedExperimentConfig) -> Tuple[CompetitionData, Dict[str, str]]:
    """Load the competition CSVs, returning the loaded tables plus the
    GATE-001 source hashes verified while loading them (``{}`` for a
    non-official config).

    For an official (human-gated) config, this is where GATE-001 correction
    round 3's item 4 is enforced: the three CSVs that are both hash-checked
    AND parsed (``train``, ``test``, ``sample_submission``) are hashed and
    parsed from the EXACT SAME bytes, read from disk exactly once each
    (``read_csv_with_hash``) -- never a separate ``sha256_file`` call
    followed by a separate ``pd.read_csv`` call. Two independent disk reads
    of the same path leave a window in which a file can be swapped to
    different content and swapped back to the approved content before
    anything later re-checks, defeating even a later, separate re-hash,
    since the restore always completes before that later read runs. Reading
    the bytes into memory once and deriving both the hash and the parsed
    frame from that single copy closes the window entirely: there is no
    later disk read left for a restore to be timed against.

    This supersedes ``run_experiment``'s former second
    ``enforce_source_immutability`` call after loading (GATE-001 correction
    round 2, item 5): that mechanism re-hashed from disk a second time, at a
    later moment, and could not detect a swap that was restored before that
    later read ran. This atomic check instead runs exactly when the bytes
    that will actually be fit are read, which closes the same
    preflight-to-load window strictly more thoroughly.

    The two non-CSV official files (``starter_notebook``,
    ``trustworthiness_document``) are never parsed, so there is no
    hash/parse atomicity concern for them; a plain ``sha256_file`` re-check
    is enough, kept here for the same defense-in-depth reason round 2
    re-checked all five at load time rather than only the three CSVs.

    GATE-001 correction round 6, item 1: ``data_mode`` is resolved FIRST,
    before anything else runs, and every subsequent step -- including any
    human/contract verification -- is gated behind an explicit official
    classification. A synthetic config must skip verification completely,
    not merely happen to pass it because its (irrelevant) ``human_gate``/
    contract state is separately valid: previously,
    ``enforce_data_verification(resolved)`` ran here unconditionally, before
    ``data_mode`` was even inspected, so a synthetic config with a malformed
    ``human_gate`` (or one that still set ``require_verified_contract:
    true``) could be rejected -- or made to do real verification work -- for
    a field ``data_mode: synthetic`` says is irrelevant.
    """

    # GATE-001 correction round 6, item 1: resolve data_mode before doing
    # anything else. By the time _load_data runs, enforce_source_immutability
    # has already raised for a missing/invalid mode or an internally
    # inconsistent official declaration, so a plain mode check is enough here
    # -- no need to re-derive or re-validate consistency -- but the check
    # must come first so nothing below can run for a synthetic config.
    is_official = resolve_data_mode(resolved.data) == DATA_MODE_OFFICIAL

    schema = dict(resolved.data.get("schema", {}))
    train_path = _resolve_data_path(resolved, "train")
    test_path = _resolve_data_path(resolved, "test")
    sample_path = _resolve_data_path(resolved, "sample_submission")
    if train_path is None or test_path is None or sample_path is None:
        raise ValueError("Data config must resolve train, test, and sample_submission paths")

    verified: Dict[str, str] = {}
    preloaded_frames: Dict[str, pd.DataFrame] = {}
    if is_official:
        contract_path = _resolve_data_path(resolved, "data_contract")
        if contract_path is None or not contract_path.is_file():
            raise PermissionError("The reviewed data contract file is missing")
        # GATE-001 correction round 6, item 2: ONE atomic contract read --
        # verification.yaml's human sign-off check AND the parsed Source
        # files table, from the exact same in-memory bytes -- shared with
        # enforce_source_immutability via _verify_and_parse_contract,
        # replacing this function's former separate enforce_data_verification
        # call (which read the contract's hash via sha256_file) plus a
        # separate parse_contract_source_hashes call (a second, independent
        # read of the same path).
        contract_hashes = _verify_and_parse_contract(resolved, contract_path)

        resolved_source_paths: Dict[str, Path] = {}
        for key in ("train", "test", "sample_submission"):
            required_filename = IMMUTABLE_SOURCE_FILENAMES[key]
            path = _resolve_and_check_source_path(resolved, key, required_filename)
            approved_hash = _approved_hash_for(contract_hashes, key, required_filename, path)
            frame, current_hash = read_csv_with_hash(path)
            if current_hash != approved_hash:
                raise PermissionError(
                    "GATE-001: %s changed after contract approval (approved=%s current=%s); "
                    "re-inspect and re-approve before running"
                    % (required_filename, approved_hash, current_hash)
                )
            verified[key] = current_hash
            resolved_source_paths[key] = path
            preloaded_frames[key] = frame

        for key in ("starter_notebook", "trustworthiness_document"):
            required_filename = IMMUTABLE_SOURCE_FILENAMES[key]
            path = _resolve_and_check_source_path(resolved, key, required_filename)
            approved_hash = _approved_hash_for(contract_hashes, key, required_filename, path)
            current_hash = sha256_file(path)
            if current_hash != approved_hash:
                raise PermissionError(
                    "GATE-001: %s changed after contract approval (approved=%s current=%s); "
                    "re-inspect and re-approve before running"
                    % (required_filename, approved_hash, current_hash)
                )
            verified[key] = current_hash
            resolved_source_paths[key] = path

        resolved_distinct = {path.resolve() for path in resolved_source_paths.values()}
        if len(resolved_distinct) != len(resolved_source_paths):
            raise PermissionError(
                "GATE-001: the five approved source paths must resolve to five distinct files; "
                "found %d distinct path(s) among %s"
                % (
                    len(resolved_distinct),
                    sorted(str(path) for path in resolved_source_paths.values()),
                )
            )

    data = load_competition_data(
        train_path=train_path,
        test_path=test_path,
        sample_submission_path=sample_path,
        labels_path=_resolve_data_path(resolved, "labels"),
        id_column=str(schema.get("id_column", "ID")),
        target_column=str(schema.get("target_column", "Target")),
        expected_test_only_columns=[
            str(column) for column in schema.get("expected_test_only_columns", [])
        ],
        preloaded_frames=preloaded_frames,
    )
    return data, verified


def _data_hashes(resolved: ResolvedExperimentConfig) -> Tuple[Dict[str, str], str]:
    hashes: Dict[str, str] = {}
    for key in ("train", "test", "labels", "sample_submission"):
        path = _resolve_data_path(resolved, key)
        if path is not None:
            hashes[key] = sha256_file(path)
    combined = hashlib.sha256(
        json.dumps(hashes, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return hashes, combined


def _config_hash(resolved: ResolvedExperimentConfig) -> str:
    payload = json.dumps(resolved.as_dict(), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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


def _peak_memory_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value / (1024.0 * 1024.0)
    return value / 1024.0


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


def _build_feature_frames(
    data: CompetitionData,
    config: Mapping[str, Any],
    target_column: str,
    expected_test_only_columns: Sequence[str] = (),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feature_config = dict(config.get("features", {}))
    deterministic = bool(feature_config.get("deterministic_builder", True))
    include = feature_config.get("include")
    if include is not None:
        columns = [str(column) for column in include]
        missing_train = [column for column in columns if column not in data.train.columns]
        missing_test = [column for column in columns if column not in data.test.columns]
        if missing_train or missing_test:
            raise KeyError(
                "Configured feature columns are absent; train=%s test=%s"
                % (missing_train, missing_test)
            )
        # ``feature_columns`` is the data contract's authoritative allowlist
        # (it already excludes the ID/target columns and anything declared via
        # configs/data.yaml's schema.expected_test_only_columns). A manually
        # specified features.include must not be able to opt a column back in
        # just because it happens to be present in both raw files -- that
        # would be a silent side door around DATA-001/PIPE-001's exclusion.
        excluded_from_train = [
            column for column in columns if column not in data.train_schema.feature_columns
        ]
        excluded_from_test = [
            column for column in columns if column not in data.test_schema.feature_columns
        ]
        if excluded_from_train or excluded_from_test:
            raise ValueError(
                "features.include names column(s) excluded from the data contract's "
                "feature_columns (the ID/target column, or a declared test-only column "
                "such as TWS_t_masked); excluded_from_train=%s excluded_from_test=%s"
                % (excluded_from_train, excluded_from_test)
            )
        train_features = data.train.loc[:, columns].copy()
        test_features = data.test.loc[:, columns].copy()
    elif deterministic:
        excluded = tuple(str(value) for value in feature_config.get("exclude", []))
        block_degrees = float(feature_config.get("spatial_block_degrees", 10.0))
        train_features = build_features(
            data.train,
            schema=data.train_schema,
            target_column=target_column,
            spatial_block_degrees=block_degrees,
            excluded_target_columns=excluded,
        )
        test_features = build_features(
            data.test,
            schema=data.test_schema,
            target_column=target_column,
            spatial_block_degrees=block_degrees,
            excluded_target_columns=excluded,
        )
        train_features = select_configured_feature_columns(train_features, feature_config)
        test_features = select_configured_feature_columns(test_features, feature_config)
    else:
        raise ValueError("features.include is required when deterministic_builder is false")

    missing = [column for column in train_features.columns if column not in test_features.columns]
    extra = [column for column in test_features.columns if column not in train_features.columns]
    if missing or extra:
        raise ValueError("Train/test feature matrices differ: missing=%s extra=%s" % (missing, extra))
    test_features = test_features.loc[:, list(train_features.columns)]
    non_numeric = [
        column
        for column in train_features.columns
        if not pd.api.types.is_numeric_dtype(train_features[column])
    ]
    if non_numeric:
        raise TypeError("Model features must be numeric; offending columns: %s" % non_numeric)

    # Final defense in depth, independent of which branch above built the
    # matrices: a declared test-only column (e.g. TWS_t_masked) must never
    # reach the actual model feature matrices or feature_names.json, no
    # matter how it might have slipped through build_features or
    # features.include.
    if expected_test_only_columns:
        declared = {str(name).lower() for name in expected_test_only_columns}
        leaked_train = [
            column for column in train_features.columns if str(column).lower() in declared
        ]
        leaked_test = [
            column for column in test_features.columns if str(column).lower() in declared
        ]
        if leaked_train or leaked_test:
            raise AssertionError(
                "Declared test-only column(s) reached the model feature matrix "
                "(schema.expected_test_only_columns must never enter train/test features "
                "or feature_names): train=%s test=%s"
                % (sorted(set(leaked_train)), sorted(set(leaked_test)))
            )

    # Opt-in, memory-conscious construction (Phase 3): unset by default, so
    # every existing config keeps its current float64 feature matrices
    # byte-for-byte. A config that declares features.dtype: float32 gets
    # half-sized feature matrices for the entire run -- the largest
    # long-lived allocation a CV run holds -- without touching the raw
    # data.train/data.test frames (loaded once, hash-verified, and reused for
    # slice diagnostics) or any other config's behavior.
    dtype_value = str(feature_config.get("dtype", "")).strip().lower()
    if dtype_value in ("float32", "single"):
        train_features = train_features.astype(np.float32)
        test_features = test_features.astype(np.float32)
    elif dtype_value not in ("", "float64", "double", "auto"):
        raise ValueError("features.dtype must be one of float32/float64/auto, got %r" % dtype_value)

    return train_features.reset_index(drop=True), test_features.reset_index(drop=True)


def _auto_or_none(value: Any) -> Optional[int]:
    if value in (None, "auto", "none"):
        return None
    return int(value)


def make_configured_splits(frame: pd.DataFrame, split_config: Mapping[str, Any]) -> List[IndexSplit]:
    """Translate repository split YAML into the shared deterministic split APIs."""

    section = dict(split_config.get("split", split_config))
    strategy = str(section.get("strategy", "expanding_time")).lower()
    n_splits = int(section.get("n_splits", 5))
    id_column = str(section.get("id_column", "ID"))
    if strategy in ("expanding_time", "expanding_window", "time"):
        date_column = section.get("time_column")
        if date_column in (None, "auto"):
            date_column = None
        return make_expanding_window_splits(
            frame,
            n_splits=n_splits,
            date_column=date_column,
            id_column=id_column,
            min_train_periods=_auto_or_none(section.get("minimum_train_steps")),
            validation_periods=_auto_or_none(section.get("validation_steps")),
            gap=int(section.get("gap_steps", 0)),
        )
    if strategy in ("spatial_group", "spatial_block", "spatial"):
        block_degrees = float(
            section.get(
                "block_degrees",
                section.get("latitude_block_degrees", section.get("longitude_block_degrees", 10.0)),
            )
        )
        return make_spatial_block_splits(
            frame, n_splits=n_splits, block_degrees=block_degrees, id_column=id_column
        )
    if strategy in ("spatiotemporal", "space_time"):
        date_column = section.get("time_column")
        if date_column in (None, "auto"):
            date_column = None
        return make_spatiotemporal_splits(
            frame,
            n_splits=n_splits,
            date_column=date_column,
            id_column=id_column,
            min_train_periods=_auto_or_none(section.get("minimum_train_steps")),
            validation_periods=_auto_or_none(section.get("validation_steps")),
            gap=int(section.get("gap_steps", 0)),
            block_degrees=float(section.get("block_degrees", 10.0)),
        )
    raise ValueError("Unsupported split strategy %r" % strategy)


def _run_cv(
    raw_train: pd.DataFrame,
    train_features: pd.DataFrame,
    test_features: pd.DataFrame,
    y: np.ndarray,
    ids: pd.Series,
    test_ids: pd.Series,
    splits: Sequence[IndexSplit],
    model_config: Mapping[str, Any],
    full_config: Mapping[str, Any],
    seed: int,
    raw_id_column: str,
    run_dir: Path,
    model_prefix: str = "fold",
    predict_test: bool = True,
    save_models: bool = True,
    deadline: Optional[float] = None,
    validation_mask_lookup: Optional[Mapping[str, bool]] = None,
    mask_column: str = "TWS_t",
) -> _CVResult:
    """Run cross-validation and assemble the OOF/test/assignment artifacts.

    ``raw_id_column`` is the RAW training dataframe's actual resolved id
    column (e.g. ``sample_id``) -- used only to read ``raw_train`` correctly
    for ``freeze_split_assignments``. Every persisted artifact this function
    builds (``oof_frame``, ``test_frame``, ``assignments``) is always keyed
    by the fixed canonical ``ID_COLUMN``/``TARGET_COLUMN`` names regardless of
    the raw source column names: ``ids``/``test_ids``/``y`` already carry the
    raw VALUES, so only the column labels below need to be canonical.

    ``validation_mask_lookup`` (Phase 3 / VAL-001, opt-in -- ``None`` by
    default, leaving every existing caller byte-for-byte unaffected): an
    ``{ID: is_masked}`` mapping sourced EXCLUSIVELY from a verified frozen
    split's ``simulated_tws_t_masked`` column, never recomputed here. When
    provided, each fold's ``mask_column`` (default ``TWS_t``) is set to NaN
    on a COPY of that fold's validation features before prediction only --
    never on ``X_train``, and never on the frame used to restore a residual
    prediction or to compute the persistence diagnostic below, both of which
    always see the true, unmasked value. This lets the fold's own
    train-fitted imputer fill the gap at predict time exactly as it will for
    Test's genuinely missing rows, while the persistence reference stays a
    real (never imputed) value that is simply excluded from any "visible
    only" aggregate when it was itself simulated as unavailable.
    """
    transform = target_transform_from_config(full_config)
    _, _, fit_params = split_model_config(model_config)
    oof = np.full(len(raw_train), np.nan, dtype=float)
    persistence_oof = np.full(len(raw_train), np.nan, dtype=float)
    fold_numbers = np.full(len(raw_train), -1, dtype=int)
    extreme_labels = np.full(len(raw_train), "", dtype=object)
    test_fold_predictions: List[np.ndarray] = []
    fold_records: List[Dict[str, Any]] = []
    importance_frames: List[pd.DataFrame] = []
    model_paths: List[Path] = []

    model_dir = run_dir / "models"
    if save_models:
        model_dir.mkdir(parents=True, exist_ok=True)
    for fold, (train_index, valid_index) in enumerate(splits):
        train_index = np.asarray(train_index, dtype=int)
        valid_index = np.asarray(valid_index, dtype=int)
        if len(train_index) == 0 or len(valid_index) == 0:
            raise ValueError("Fold %d is empty" % fold)
        if np.intersect1d(train_index, valid_index).size:
            raise AssertionError("Fold %d has overlapping train/validation rows" % fold)
        if np.any(fold_numbers[valid_index] >= 0):
            raise AssertionError("A row appears in more than one validation fold")

        X_train = train_features.iloc[train_index]
        X_valid = train_features.iloc[valid_index]
        transformed_train = transform.training_target(y[train_index], X_train)
        transformed_valid = transform.training_target(y[valid_index], X_valid)
        estimator = create_estimator(
            model_config,
            seed=seed + fold,
            persistence_column=transform.persistence_column,
            feature_index=(
                list(train_features.columns).index(transform.persistence_column)
                if transform.persistence_column in train_features.columns
                else None
            ),
            preprocessing_config=dict(full_config.get("features", {})),
        )
        fit_estimator(
            estimator,
            X_train,
            transformed_train,
            X_valid=X_valid,
            y_valid=transformed_valid,
            fit_params=fit_params,
        )

        # Phase 3 / VAL-001: simulate ONLY the estimator's own validation
        # input, using ONLY the frozen split's own mask lookup for THIS
        # fold's IDs. A mismatch here (a validation ID the frozen artifact
        # never assigned to this fold) means the live split no longer agrees
        # with the frozen one and must stop the run, not silently default to
        # "visible".
        predict_X_valid = X_valid
        fold_masked: Optional[np.ndarray] = None
        if validation_mask_lookup is not None and mask_column in X_valid.columns:
            valid_ids_this_fold = ids.iloc[valid_index].astype(str)
            unknown_ids = [
                value for value in valid_ids_this_fold if value not in validation_mask_lookup
            ]
            if unknown_ids:
                raise AssertionError(
                    "Fold %d has %d validation ID(s) absent from the frozen split's mask "
                    "lookup -- the live split no longer matches the frozen artifact: %s"
                    % (fold, len(unknown_ids), unknown_ids[:5])
                )
            fold_masked = valid_ids_this_fold.map(validation_mask_lookup).to_numpy(dtype=bool)
            predict_X_valid = X_valid.copy()
            predict_X_valid.loc[fold_masked, mask_column] = np.nan

        raw_valid = estimator.predict(predict_X_valid)
        # Restoration (residual mode) always uses the TRUE, unmasked feature
        # frame: only the estimator's own input is ever simulated as
        # missing, never the arithmetic that turns a predicted residual back
        # into an absolute TWS value.
        valid_prediction = transform.restore_predictions(raw_valid, X_valid)
        if not np.isfinite(valid_prediction).all():
            raise ValueError("Fold %d produced non-finite validation predictions" % fold)
        oof[valid_index] = valid_prediction
        fold_numbers[valid_index] = fold

        reference = persistence_values(X_valid, transform.persistence_column)
        persistence_oof[valid_index] = reference
        lower_threshold, upper_threshold = np.quantile(y[train_index], [0.05, 0.95])
        extreme_labels[valid_index] = np.where(
            y[valid_index] <= lower_threshold,
            "low",
            np.where(y[valid_index] >= upper_threshold, "high", "central"),
        )
        diagnostics = evaluate_forecast(y[valid_index], valid_prediction, reference)
        mask_summary: Dict[str, Any] = {}
        if fold_masked is not None:
            visible = ~fold_masked
            visible_count = int(visible.sum())
            masked_count = int(fold_masked.sum())
            # Mission requirement: persistence is reported only where TWS_t
            # is genuinely visible. ``reference`` above always holds Train's
            # true (never-missing) TWS_t, so a persistence figure computed
            # over ALL rows would silently "peek" at a value a real
            # Test-time persistence baseline could never have for a masked
            # row. The canonical fold persistence figure is therefore
            # REPLACED by the visible-only figure, never reported alongside
            # an all-rows one that could be mistaken for it.
            visible_persistence_rmse = (
                rmse(y[valid_index][visible], reference[visible]) if visible_count else None
            )
            diagnostics["persistence_rmse"] = visible_persistence_rmse
            visible_model_rmse = (
                rmse(y[valid_index][visible], valid_prediction[visible]) if visible_count else None
            )
            if visible_persistence_rmse is not None and visible_model_rmse is not None:
                diagnostics["rmse_improvement"] = visible_persistence_rmse - visible_model_rmse
                diagnostics["rmse_improvement_percent"] = (
                    100.0 * (visible_persistence_rmse - visible_model_rmse) / visible_persistence_rmse
                    if visible_persistence_rmse > 0.0
                    else 0.0
                )
            else:
                diagnostics["rmse_improvement"] = None
                diagnostics["rmse_improvement_percent"] = None
            mask_summary = {
                "masked_rows": masked_count,
                "visible_rows": visible_count,
                "visible_persistence_coverage": (
                    visible_count / (visible_count + masked_count)
                    if (visible_count + masked_count)
                    else None
                ),
                "masked_rmse": (
                    rmse(y[valid_index][fold_masked], valid_prediction[fold_masked])
                    if masked_count
                    else None
                ),
                "visible_rmse": visible_model_rmse,
            }
        fold_records.append(
            {
                "fold": fold,
                "train_rows": len(train_index),
                "validation_rows": len(valid_index),
                "rmse": diagnostics["rmse"],
                "bias": diagnostics["bias"],
                "persistence_rmse": diagnostics["persistence_rmse"],
                "improvement": diagnostics["rmse_improvement"],
                "train_target_q05": lower_threshold,
                "train_target_q95": upper_threshold,
                **mask_summary,
            }
        )
        current_importance = feature_importance(estimator, list(train_features.columns))
        if current_importance is not None:
            current_importance.insert(0, "fold", fold)
            importance_frames.append(current_importance)
        if predict_test:
            raw_test = estimator.predict(test_features)
            current_test = transform.restore_predictions(raw_test, test_features)
            if not np.isfinite(current_test).all():
                raise ValueError("Fold %d produced non-finite test predictions" % fold)
            test_fold_predictions.append(current_test)
        if save_models:
            model_path = model_dir / ("%s_%02d.joblib" % (model_prefix, fold))
            joblib.dump(estimator, model_path, compress=3)
            model_paths.append(model_path)
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("Experiment exceeded its configured runtime budget")

    covered = np.isfinite(oof)
    if not covered.any():
        raise ValueError("No OOF predictions were produced")
    oof_frame = pd.DataFrame(
        {
            ID_COLUMN: ids.iloc[np.flatnonzero(covered)].astype(str).to_numpy(),
            TARGET_COLUMN: y[covered],
            "prediction": oof[covered],
            "persistence_prediction": persistence_oof[covered],
            "fold": fold_numbers[covered],
            "target_extreme": extreme_labels[covered],
        }
    )
    test_frame: Optional[pd.DataFrame] = None
    if predict_test:
        if not test_fold_predictions:
            raise ValueError("No fold produced test predictions")
        test_frame = pd.DataFrame(
            {
                ID_COLUMN: test_ids.astype(str).to_numpy(),
                "prediction": np.mean(np.column_stack(test_fold_predictions), axis=1),
            }
        )
    # freeze_split_assignments reads raw_train (a raw dataframe), so it needs
    # the raw resolved id column, not a canonical-name assumption -- its
    # OUTPUT column is always canonical "ID" regardless of this input hint.
    assignments = freeze_split_assignments(raw_train, splits, id_column=raw_id_column)
    importance: Optional[pd.DataFrame] = None
    if importance_frames:
        all_importance = pd.concat(importance_frames, ignore_index=True)
        importance = (
            all_importance.groupby("feature", as_index=False)
            .agg(
                importance=("importance", "mean"),
                normalized_importance=("normalized_importance", "mean"),
            )
            .sort_values("importance", ascending=False, ignore_index=True)
        )
    return _CVResult(
        oof_frame=oof_frame,
        test_frame=test_frame,
        fold_metrics=pd.DataFrame.from_records(fold_records),
        feature_importance=importance,
        assignments=assignments,
        split_hash=split_signature(assignments),
        model_paths=model_paths,
    )


def _slice_metrics(
    raw_rows: pd.DataFrame,
    oof: pd.DataFrame,
    id_column: str,
    target_column: str = TARGET_COLUMN,
) -> pd.DataFrame:
    """Compute per-slice metrics by aligning OOF rows back to their raw inputs.

    ``raw_rows`` is a RAW input dataframe, never a persisted artifact, so it
    must be read through its own actual resolved id column -- ``id_column``,
    required with no default here, precisely because assuming a canonical
    literal (the previous hardcoded ``raw_rows["ID"]``) raises ``KeyError``
    against the real Train file, whose id column is ``sample_id``. ``oof``,
    by contrast, is always a persisted artifact frame produced by
    ``_run_cv``, so it is always keyed by the fixed canonical
    ``ID_COLUMN``/``target_column``.
    """

    raw_schema = infer_schema(raw_rows, id_column=id_column)
    positions = raw_rows[id_column].astype(str).reset_index().set_index(id_column)
    aligned_positions = positions.loc[oof[ID_COLUMN].astype(str), "index"].to_numpy(dtype=int)
    canonical = extract_spatiotemporal(
        raw_rows.iloc[aligned_positions], schema=raw_schema
    ).reset_index(drop=True)
    diagnostic = pd.DataFrame(index=np.arange(len(oof)))
    diagnostic["month"] = canonical["timestamp"].dt.month.to_numpy()
    diagnostic["latitude_band"] = pd.cut(
        canonical["latitude"], bins=[-90, -60, -30, 0, 30, 60, 90], include_lowest=True
    ).astype(str)
    diagnostic["spatial_block"] = spatial_block_labels(
        raw_rows.iloc[aligned_positions], id_column=id_column
    ).astype(str).to_numpy()
    truth = oof[target_column].to_numpy(dtype=float)
    prediction = oof["prediction"].to_numpy(dtype=float)
    records: List[pd.DataFrame] = []
    for column in ("month", "latitude_band", "spatial_block"):
        current = grouped_metrics(diagnostic, truth, prediction, by=[column])
        current = current.rename(columns={column: "slice_value"})
        current.insert(0, "slice", column)
        records.append(current)
    # Labels are based on each fold's training-target 5th/95th percentiles,
    # saved by ``_run_cv``. Validation targets never define their own slices.
    diagnostic["target_extreme"] = oof["target_extreme"].astype(str).to_numpy()
    current = grouped_metrics(diagnostic, truth, prediction, by=["target_extreme"])
    current = current.rename(columns={"target_extreme": "slice_value"})
    current.insert(0, "slice", "target_extreme")
    records.append(current)
    return pd.concat(records, ignore_index=True)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def append_experiment_registry(registry_path: PathLike, row: Mapping[str, Any]) -> None:
    """Append exactly one schema-compatible registry row, with an advisory file lock."""

    destination = Path(registry_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a+", newline="", encoding="utf-8") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        handle.seek(0)
        reader = csv.reader(handle)
        existing_header = next(reader, None)
        columns = existing_header or EXPERIMENT_REGISTRY_COLUMNS
        if existing_header is not None and not set(EXPERIMENT_REGISTRY_COLUMNS).issubset(columns):
            raise ValueError("Experiment registry has an incompatible header: %s" % columns)
        handle.seek(0, os.SEEK_END)
        # BASE-005 reconciliation (Phase 3): csv.DictWriter's own default
        # lineterminator is "\r\n" regardless of the file's own newline=""
        # mode (that setting only stops Python's universal-newline layer
        # from a SECOND translation on top of whatever the writer emits) --
        # every row this function ever wrote before this fix carried a
        # trailing \r, which is exactly why git diff --check flagged this
        # registry. Explicit "\n" here is a root-cause fix, not just a
        # one-time cleanup: without it, the very next appended row (e.g.
        # Phase 5's reproduction row) would reintroduce CRLF immediately.
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        if existing_header is None:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in columns})
        handle.flush()
        os.fsync(handle.fileno())


def append_submission_registry(registry_path: PathLike, row: Mapping[str, Any]) -> None:
    """Record a locally generated candidate without implying approval or upload."""

    forbidden = {
        "public_rmse": row.get("public_rmse"),
        "submitted_at": row.get("submitted_at"),
        "selected_for_private": row.get("selected_for_private"),
        "human_approved_at": row.get("human_approved_at"),
        "human_approved_by": row.get("human_approved_by"),
    }
    if any(value not in (None, "", False) for value in forbidden.values()):
        raise ValueError(
            "Automated candidate generation cannot record approval, upload, public score, "
            "or private-selection fields"
        )
    destination = Path(registry_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a+", newline="", encoding="utf-8") as handle:
        try:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except ImportError:
            pass
        handle.seek(0)
        reader = csv.reader(handle)
        existing_header = next(reader, None)
        columns = existing_header or SUBMISSION_REGISTRY_COLUMNS
        if existing_header is not None and not set(SUBMISSION_REGISTRY_COLUMNS).issubset(columns):
            raise ValueError("Submission registry has an incompatible header: %s" % columns)
        submission_id = str(row.get("submission_id", ""))
        if not submission_id:
            raise ValueError("submission_id is required")
        existing_rows = list(csv.DictReader(handle, fieldnames=columns))
        if any(existing.get("submission_id") == submission_id for existing in existing_rows):
            raise ValueError("Submission ID is already recorded: %s" % submission_id)
        handle.seek(0, os.SEEK_END)
        # BASE-005 reconciliation (Phase 3): see append_experiment_registry's
        # identical fix above -- csv.DictWriter's default lineterminator is
        # "\r\n" regardless of this file's own newline="" mode.
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        if existing_header is None:
            writer.writeheader()
        safe_row = {column: row.get(column, "") for column in columns}
        safe_row.update(
            {
                "public_rmse": "",
                "submitted_at": "",
                "selected_for_private": "",
                "human_approved_at": "",
                "human_approved_by": "",
            }
        )
        writer.writerow(safe_row)
        handle.flush()
        os.fsync(handle.fileno())


def _run_id(config: Mapping[str, Any], config_hash: str) -> str:
    experiment = dict(config.get("experiment", {}))
    name = str(experiment.get("name", "experiment")).replace(" ", "_")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    return "%s-%s-%s" % (name, timestamp, config_hash[:8])


def run_experiment(config_path: PathLike) -> ExperimentResult:
    """Execute one immutable configured experiment and persist its evidence."""

    resolved = resolve_experiment_config(config_path)
    # GATE-001: for an official (human-gated) config, this must run before
    # anything else below -- before a run directory exists, before any
    # artifact is written, before any CSV is loaded, before anything is fit.
    # It raises PermissionError and leaves no trace on disk if any of the
    # five approved source files no longer match the signed data contract.
    verified_source_hashes = enforce_source_immutability(resolved)
    # VAL-001: for an official config, this must also run before anything
    # else below -- same timing contract as enforce_source_immutability.
    # Raises PermissionError and leaves no trace on disk if the configured
    # split does not resolve to a frozen, independently verified artifact.
    frozen_split_manifest = enforce_frozen_split(resolved)
    config = resolved.experiment
    experiment_config = dict(config.get("experiment", {}))
    outputs = dict(config.get("outputs", {}))
    task = dict(config.get("task", {}))
    evaluation = dict(config.get("evaluation", {}))
    # Phase 3 / VAL-001: opt-in mask-aware validation. Unset (the default for
    # every config that predates this) leaves validation_mask_lookup None and
    # _run_cv's new parameter untouched, so existing configs are byte-for-byte
    # unaffected. Actually loading the lookup happens later, inside the try
    # block, once frozen_split_manifest below has already proven the split is
    # a verified frozen artifact -- never before that.
    masking_config = dict(config.get("validation_masking", {}))
    mask_aware_enabled = bool(masking_config.get("enabled", False))
    mask_column = str(masking_config.get("column", "TWS_t"))
    seed = int(experiment_config.get("seed", 42))
    _seed_everything(seed)
    config_hash = _config_hash(resolved)
    run_id = _run_id(config, config_hash)
    run_root = resolve_from(resolved.experiment_path, outputs.get("runs_dir", "../artifacts/runs"))
    registry_path = resolve_from(
        resolved.experiment_path, outputs.get("registry", "../experiments/registry.csv")
    )
    run_dir = run_root / run_id
    if run_dir.exists() and not bool(outputs.get("overwrite_existing_run", False)):
        raise FileExistsError("Run output already exists: %s" % run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    resolved_config_path = run_dir / "resolved_config.yaml"
    with resolved_config_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(resolved.as_dict(), handle, sort_keys=False)

    started = datetime.now(timezone.utc)
    started_clock = time.monotonic()
    max_minutes = float(experiment_config.get("max_runtime_minutes", 0) or 0)
    deadline = started_clock + max_minutes * 60.0 if max_minutes > 0 else None
    git_sha = _git_revision(resolved.experiment_path.parent)
    data_hash = "unavailable"
    split_id = str(dict(resolved.split.get("split", {})).get("id", "unknown"))
    model_name = str(dict(config.get("model", {})).get("name", "unknown"))
    feature_names: List[str] = []
    try:
        source_hashes, data_hash = _data_hashes(resolved)
        # _load_data performs its own atomic hash-and-parse check for an
        # official config (GATE-001 correction round 3, item 4), reading
        # each CSV's bytes exactly once and deriving both the hash
        # comparison and the parsed frame from that single read -- this
        # supersedes the former second enforce_source_immutability call
        # here (GATE-001 correction round 2, item 5): closing the window
        # between the preflight check above (before run_dir existed) and
        # the CSVs actually being read is now a side effect of how the data
        # is read, not a separate, later re-hash of whatever happens to be
        # on disk at that later moment. verified_source_hashes is
        # overwritten so metadata.json records this freshest evidence. A
        # no-op for a non-official config, same as the preflight call. If
        # this raises, run_dir already exists (unlike the first call), so
        # the except block below still writes failure.json.
        data, verified_source_hashes = _load_data(resolved)
        target_column = data.train_schema.target_column or str(task.get("target_column", "Target"))
        id_column = data.train_schema.id_column
        expected_test_only_columns = [
            str(column)
            for column in dict(resolved.data.get("schema", {})).get(
                "expected_test_only_columns", []
            )
        ]
        train_features, test_features = _build_feature_frames(
            data, config, target_column, expected_test_only_columns=expected_test_only_columns
        )
        feature_names = list(train_features.columns)
        y = pd.to_numeric(data.train[target_column], errors="raise").to_numpy(dtype=float)
        ids = data.train[id_column].astype(str).reset_index(drop=True)
        test_ids = data.test[data.test_schema.id_column].astype(str).reset_index(drop=True)

        # Phase 3 / VAL-001: build the mask-aware validation lookup only now
        # that frozen_split_manifest (computed before any of this ran) has
        # already independently re-verified the frozen artifact. The lookup
        # comes EXCLUSIVELY from that artifact's own simulated_tws_t_masked
        # column -- never recomputed here -- so the run can never silently
        # drift from Phase 2's frozen evidence.
        validation_mask_lookup: Optional[Dict[str, bool]] = None
        if mask_aware_enabled:
            if not frozen_split_manifest:
                raise PermissionError(
                    "validation_masking.enabled is true but this run's split did not "
                    "resolve to a verified frozen artifact (split.frozen_dir); mask-aware "
                    "validation requires VAL-001's frozen simulated_tws_t_masked column"
                )
            mask_frozen_dir = _frozen_split_dir(resolved)
            assert mask_frozen_dir is not None  # enforce_frozen_split already proved this
            mask_frame = load_frozen_assignments(mask_frozen_dir)
            validation_mask_lookup = dict(
                zip(
                    mask_frame["ID"].astype(str),
                    mask_frame["simulated_tws_t_masked"].astype(bool),
                )
            )

        # BASE-005 / Mission 2, Phase 2-3: an opt-in causal recursive
        # inference path. Unset (the default for every config that predates
        # this) leaves recursive_enabled False and every existing config's
        # behavior byte-for-byte unaffected -- the non-recursive _run_cv
        # branch below is untouched.
        inference_config = dict(config.get("inference", {}))
        recursive_enabled = str(inference_config.get("mode", "direct")).lower() == "recursive"

        primary_splits = make_configured_splits(data.train, resolved.split)
        recursive_extra: Optional[Dict[str, Any]] = None
        if recursive_enabled:
            if validation_mask_lookup is None:
                raise PermissionError(
                    "inference.mode: recursive requires validation_masking.enabled: true -- "
                    "the causal rollout must be driven by VAL-001's frozen "
                    "simulated_tws_t_masked column, never recomputed or assumed"
                )
            test_masked_column = str(inference_config.get("test_masked_column", "TWS_t_masked"))
            if test_masked_column not in data.test.columns:
                raise KeyError(
                    "inference.mode: recursive requires Test's %r column to derive the real "
                    "masking lookup for Test inference" % test_masked_column
                )
            test_mask_lookup = dict(
                zip(
                    data.test[data.test_schema.id_column].astype(str),
                    data.test[test_masked_column].astype(bool),
                )
            )
            recursive_result: RecursiveCVResult = run_recursive_cv(
                raw_train=data.train.reset_index(drop=True),
                train_features=train_features,
                raw_test=data.test.reset_index(drop=True),
                y=y,
                ids=ids,
                test_ids=test_ids,
                splits=primary_splits,
                model_config=dict(config.get("model", {})),
                full_config=config,
                seed=seed,
                raw_id_column=id_column,
                test_id_column=data.test_schema.id_column,
                run_dir=run_dir,
                train_schema=data.train_schema,
                test_schema=data.test_schema,
                validation_mask_lookup=validation_mask_lookup,
                test_mask_lookup=test_mask_lookup,
                target_column=target_column,
                mask_column=mask_column,
                deadline=deadline,
                expected_max_train_time=inference_config.get("expected_max_train_time"),
            )
            primary = _CVResult(
                oof_frame=recursive_result.oof_frame,
                test_frame=recursive_result.test_frame,
                fold_metrics=recursive_result.fold_metrics,
                feature_importance=recursive_result.feature_importance,
                assignments=recursive_result.assignments,
                split_hash=recursive_result.split_hash,
                model_paths=recursive_result.fold_model_paths,
            )
            recursive_extra = {
                "full_fit_provenance": recursive_result.full_fit_provenance,
                "oof_chain_depth_table": recursive_result.oof_chain_depth_table.to_dict(orient="records"),
                "test_chain_depth_counts": recursive_result.test_chain_depth_counts,
                "test_depth_weighted_oof_rmse": recursive_result.test_depth_weighted_oof_rmse,
            }
        else:
            primary = _run_cv(
                raw_train=data.train.reset_index(drop=True),
                train_features=train_features,
                test_features=test_features,
                y=y,
                ids=ids,
                test_ids=test_ids,
                splits=primary_splits,
                model_config=dict(config.get("model", {})),
                full_config=config,
                seed=seed,
                raw_id_column=id_column,
                run_dir=run_dir,
                deadline=deadline,
                validation_mask_lookup=validation_mask_lookup,
                mask_column=mask_column,
            )
        primary.oof_frame.to_csv(run_dir / "oof_predictions.csv", index=False)
        assert primary.test_frame is not None
        primary.test_frame.to_csv(run_dir / "test_predictions.csv", index=False)
        primary.fold_metrics.to_csv(run_dir / "fold_metrics.csv", index=False)
        primary.assignments.to_csv(run_dir / "fold_assignments.csv", index=False)
        if primary.feature_importance is not None:
            primary.feature_importance.to_csv(run_dir / "feature_importance.csv", index=False)
        (run_dir / "feature_names.json").write_text(
            json.dumps(feature_names, indent=2) + "\n", encoding="utf-8"
        )
        if recursive_extra is not None:
            # Phase 3: full-fit provenance persisted separately from
            # fold_metrics.csv's per-fold provenance, in its own file, per
            # the mission's explicit requirement.
            _write_json(run_dir / "full_fit_provenance.json", recursive_extra["full_fit_provenance"])
            # BASE-005 reconciliation (Phase 3): chain-depth diagnostics
            # persisted as their own explicit CSV (chain_depth/n/rmse/bias),
            # not just embedded in metrics.json -- the mission's explicit
            # requirement, and what audit.py's chain_depth_diagnostics_valid
            # gate independently re-reads for any inference_mode=recursive
            # run. Same records as metrics["oof_chain_depth_table"] below,
            # written once here so the two never have to be kept in sync by
            # hand.
            pd.DataFrame(recursive_extra["oof_chain_depth_table"]).to_csv(
                run_dir / "chain_depth_metrics.csv", index=False
            )

        truth = primary.oof_frame[TARGET_COLUMN].to_numpy(dtype=float)
        prediction = primary.oof_frame["prediction"].to_numpy(dtype=float)
        id_to_reference = pd.Series(
            data.train[str(task.get("reference_column", "TWS_t"))].to_numpy(dtype=float),
            index=ids,
        )
        reference = id_to_reference.loc[primary.oof_frame[ID_COLUMN]].to_numpy(dtype=float)
        score = evaluate_forecast(truth, prediction, reference)

        # Phase 3 / VAL-001: pooled (all-fold) masked/visible breakdown, from
        # the SAME frozen mask lookup _run_cv already used to simulate the
        # estimator's own validation input -- joined back onto the OOF frame
        # by ID, never re-derived. score["rmse"] above stays the pooled OOF
        # RMSE over every validation row (masked and visible together) --
        # unchanged. Only the "persistence" figure is replaced: the mission
        # requires it be reported exclusively on visible rows, never by
        # peeking at Train's true TWS_t on a row the simulation marks
        # unavailable and never by imputing it.
        mask_pool: Dict[str, Any] = {}
        if validation_mask_lookup is not None:
            oof_ids = primary.oof_frame[ID_COLUMN].astype(str)
            unknown_pool_ids = [value for value in oof_ids if value not in validation_mask_lookup]
            if unknown_pool_ids:
                raise AssertionError(
                    "Pooled OOF frame has %d ID(s) absent from the frozen split's mask "
                    "lookup: %s" % (len(unknown_pool_ids), unknown_pool_ids[:5])
                )
            masked_bool = oof_ids.map(validation_mask_lookup).to_numpy(dtype=bool)
            visible_bool = ~masked_bool
            visible_count = int(visible_bool.sum())
            masked_count = int(masked_bool.sum())
            visible_persistence_rmse = (
                rmse(truth[visible_bool], reference[visible_bool]) if visible_count else None
            )
            visible_row_rmse = (
                rmse(truth[visible_bool], prediction[visible_bool]) if visible_count else None
            )
            masked_row_rmse = (
                rmse(truth[masked_bool], prediction[masked_bool]) if masked_count else None
            )
            score["persistence_rmse"] = visible_persistence_rmse
            if visible_persistence_rmse is not None and visible_row_rmse is not None:
                score["rmse_improvement"] = visible_persistence_rmse - visible_row_rmse
                score["rmse_improvement_percent"] = (
                    100.0 * (visible_persistence_rmse - visible_row_rmse) / visible_persistence_rmse
                    if visible_persistence_rmse > 0.0
                    else 0.0
                )
            else:
                score["rmse_improvement"] = None
                score["rmse_improvement_percent"] = None
            mask_pool = {
                "masked_row_count": masked_count,
                "visible_row_count": visible_count,
                "masked_row_rmse": masked_row_rmse,
                "visible_row_rmse": visible_row_rmse,
                "visible_persistence_coverage": (
                    visible_count / (visible_count + masked_count)
                    if (visible_count + masked_count)
                    else None
                ),
            }
        slices = _slice_metrics(
            data.train.reset_index(drop=True), primary.oof_frame, id_column=id_column
        )
        extreme_rows = slices.loc[slices["slice"] == "target_extreme"]
        extremes = {
            str(row.slice_value): {
                "n": float(row.n),
                "rmse": float(row.rmse),
                "mae": float(row.mae),
                "bias": float(row.bias),
            }
            for row in extreme_rows.itertuples(index=False)
        }
        extreme_candidates = [
            values["rmse"] for label, values in extremes.items() if label in ("low", "high")
        ]
        extreme_rmse = max(extreme_candidates) if extreme_candidates else None
        metrics: Dict[str, Any] = {
            "oof_rmse": score["rmse"],
            "bias": score["bias"],
            "persistence_rmse": score["persistence_rmse"],
            "absolute_improvement_vs_persistence": score["rmse_improvement"],
            "relative_improvement_vs_persistence": (
                score["rmse_improvement_percent"] / 100.0
                if score.get("rmse_improvement_percent") is not None
                else None
            ),
            "n_oof_rows": len(primary.oof_frame),
            "fold_metrics": primary.fold_metrics.to_dict(orient="records"),
            "extreme_metrics": extremes,
            "extreme_rmse": extreme_rmse,
            "spatial_rmse": None,
            **mask_pool,
        }
        if recursive_extra is not None:
            # Mission requirement: preserve the pooled OOF RMSE above
            # ("oof_rmse") as primary -- audit.py's oof_rmse_reproduces check
            # recomputes it directly from oof_predictions.csv and must keep
            # matching regardless of inference mode -- and add the
            # predeclared Test-depth-weighted secondary metric alongside it,
            # never in place of it.
            metrics["oof_chain_depth_table"] = recursive_extra["oof_chain_depth_table"]
            metrics["test_chain_depth_counts"] = recursive_extra["test_chain_depth_counts"]
            metrics["test_depth_weighted_oof_rmse"] = recursive_extra["test_depth_weighted_oof_rmse"]
        slices.to_csv(run_dir / "slice_metrics.csv", index=False)

        if bool(evaluation.get("run_spatial_stress", False)):
            spatial_value = evaluation.get("spatial_split_config")
            if not spatial_value:
                raise ValueError("run_spatial_stress requires spatial_split_config")
            spatial_path = resolve_from(resolved.experiment_path, spatial_value)
            spatial_config = load_yaml(spatial_path)
            spatial_splits = make_configured_splits(data.train, spatial_config)
            spatial = _run_cv(
                raw_train=data.train.reset_index(drop=True),
                train_features=train_features,
                test_features=test_features,
                y=y,
                ids=ids,
                test_ids=test_ids,
                splits=spatial_splits,
                model_config=dict(config.get("model", {})),
                full_config=config,
                seed=seed + 10000,
                raw_id_column=id_column,
                run_dir=run_dir,
                model_prefix="spatial_fold",
                predict_test=False,
                save_models=False,
                deadline=deadline,
            )
            spatial.oof_frame.to_csv(run_dir / "spatial_oof_predictions.csv", index=False)
            spatial.fold_metrics.to_csv(run_dir / "spatial_fold_metrics.csv", index=False)
            metrics["spatial_rmse"] = rmse(
                spatial.oof_frame[TARGET_COLUMN], spatial.oof_frame["prediction"]
            )

        runtime = time.monotonic() - started_clock
        model_size = sum(path.stat().st_size for path in primary.model_paths) / (1024.0 * 1024.0)
        if recursive_extra is not None:
            full_fit_path = Path(recursive_extra["full_fit_provenance"]["full_fit_model_path"])
            model_size += full_fit_path.stat().st_size / (1024.0 * 1024.0)
        finished = datetime.now(timezone.utc)
        metadata: Dict[str, Any] = {
            "run_id": run_id,
            "status": "completed",
            "seed": seed,
            "git_sha": git_sha,
            "data_hash": data_hash,
            "source_hashes": source_hashes,
            # GATE-001: the five files' hashes as verified by _load_data's
            # atomic hash-and-parse check (empty for a non-official config)
            # -- the SAME read that produced the DataFrames actually used
            # below, not a separate, later re-hash of whatever happens to be
            # on disk (GATE-001 correction round 3, item 4). audit_run
            # re-derives this independently from the signed contract via a
            # trusted project root (never from this recording or this run's
            # own resolved_config.yaml), so a forged copy here cannot
            # manufacture approval.
            "verified_source_hashes": verified_source_hashes,
            # VAL-001: the frozen split manifest as independently re-verified
            # by enforce_frozen_split immediately before this run started
            # (empty for a non-official config, or one whose split has no
            # frozen_dir). Recorded for provenance only -- audit/independent
            # review should re-verify the frozen artifact itself, never trust
            # this recording alone, mirroring verified_source_hashes above.
            "frozen_split_manifest": frozen_split_manifest,
            "config_hash": config_hash,
            "split_id": split_id,
            "split_hash": primary.split_hash,
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "runtime_seconds": runtime,
            "peak_memory_mb": _peak_memory_mb(),
            "model_size_mb": model_size,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "feature_count": len(feature_names),
            "warnings": [
                "Real-data use requires a human-verified data contract and split geometry.",
                "This run has not received independent leakage or reproducibility approval.",
            ],
        }
        if recursive_extra is not None:
            metadata["inference_mode"] = "recursive"
            metadata["full_fit_provenance"] = recursive_extra["full_fit_provenance"]
        _write_json(run_dir / "metrics.json", metrics)
        _write_json(run_dir / "metadata.json", metadata)
        report_path = write_run_report(
            run_dir / "report.md",
            run_id,
            config,
            metrics,
            metadata,
            fold_metrics=primary.fold_metrics,
            feature_importance=primary.feature_importance,
        )
        append_experiment_registry(
            registry_path,
            {
                "run_id": run_id,
                "git_sha": git_sha,
                "data_hash": data_hash,
                "split_id": split_id,
                "seed": seed,
                "features": ";".join(feature_names),
                "model": model_name,
                "oof_rmse": metrics["oof_rmse"],
                "spatial_rmse": metrics["spatial_rmse"],
                "extreme_rmse": metrics["extreme_rmse"],
                "runtime_seconds": runtime,
                "model_size_mb": model_size,
                "status": "completed",
                "notes": str(experiment_config.get("hypothesis_id", "")),
            },
        )
        return ExperimentResult(
            run_id=run_id,
            run_dir=run_dir,
            metrics=metrics,
            metadata=metadata,
            oof_predictions_path=run_dir / "oof_predictions.csv",
            test_predictions_path=run_dir / "test_predictions.csv",
            report_path=report_path,
            resolved_config_path=resolved_config_path,
        )
    except Exception as exc:
        runtime = time.monotonic() - started_clock
        failure = {
            "run_id": run_id,
            "status": "failed",
            "seed": seed,
            "git_sha": git_sha,
            "data_hash": data_hash,
            "config_hash": config_hash,
            "split_id": split_id,
            "started_at": started.isoformat(),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "runtime_seconds": runtime,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        _write_json(run_dir / "failure.json", failure)
        append_experiment_registry(
            registry_path,
            {
                "run_id": run_id,
                "git_sha": git_sha,
                "data_hash": data_hash,
                "split_id": split_id,
                "seed": seed,
                "features": ";".join(feature_names),
                "model": model_name,
                "runtime_seconds": runtime,
                "status": "failed",
                "notes": "%s: %s" % (type(exc).__name__, str(exc)),
            },
        )
        raise
