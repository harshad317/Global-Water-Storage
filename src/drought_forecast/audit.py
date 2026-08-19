"""Independent integrity checks for completed experiment artifacts."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from .config import load_yaml, resolve_from
from .data import (
    DATA_MODE_OFFICIAL,
    IMMUTABLE_SOURCE_FILENAMES,
    REQUIRED_OFFICIAL_PATH_KEYS,
    official_mode_problems,
    parse_contract_source_hashes_from_text,
    read_csv_with_hash,
    read_text_with_hash,
    resolve_data_mode,
    sha256_file,
)
from .metrics import rmse
from .recursive import chain_depth_metrics_table
from .schema import ID_COLUMN, TARGET_COLUMN, SchemaError, is_target_column
from .splits import split_signature


PathLike = Union[str, Path]


@dataclass(frozen=True)
class RunAudit:
    """Machine-readable result of an independent run-artifact audit."""

    run_dir: Path
    passed: bool
    checks: Mapping[str, bool]
    errors: Tuple[str, ...]
    recomputed_metrics: Mapping[str, float]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "run_dir": str(self.run_dir),
            "passed": self.passed,
            "checks": dict(self.checks),
            "errors": list(self.errors),
            "recomputed_metrics": dict(self.recomputed_metrics),
        }


REQUIRED_RUN_FILES = (
    "resolved_config.yaml",
    "oof_predictions.csv",
    "test_predictions.csv",
    "fold_metrics.csv",
    "fold_assignments.csv",
    "metrics.json",
    "metadata.json",
    "feature_names.json",
    "report.md",
)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _record(checks: Dict[str, bool], errors: List[str], name: str, condition: bool, message: str) -> None:
    checks[name] = bool(condition)
    if not condition:
        errors.append(message)


def _resolve_relative_to_data_config(resolved: Mapping[str, Any], value: Any) -> Optional[Path]:
    """Resolve a raw path value against resolved_config.yaml's
    ``data_config_path`` parent directory -- the same base directory
    ``experiment.py::_resolve_data_path``/``resolve_from`` used when the run
    was produced. Shared by every resolver below so they cannot silently
    drift apart about what "relative" means.
    """

    if not isinstance(resolved, Mapping):
        return None
    data_config_path = resolved.get("data_config_path")
    if not value or not data_config_path:
        return None
    candidate = Path(str(value))
    if not candidate.is_absolute():
        candidate = (Path(str(data_config_path)).resolve().parent / candidate).resolve()
    return candidate


def _resolve_config_relative_path(resolved: Mapping[str, Any], key: str) -> Optional[Path]:
    """Resolve one of resolved_config.yaml's ``data_config.paths.<key>`` entries
    to an absolute path, the same way ``experiment.py::_resolve_data_path``
    resolved it when the run was produced -- so the audit locates the exact
    file the run itself would have loaded, not a guess.

    GATE-001 correction round 3: this resolves from the run's OWN
    (untrusted) ``resolved_config.yaml`` and must never be used for the
    official-run trust decisions (classification, or the signed
    contract/verification/five-source-file paths) -- those now resolve
    exclusively from ``audit_run``'s ``project_root`` via
    ``_resolve_trusted_path`` (items 1 and 3). This helper remains in use
    only for checks that are legitimately per-run regardless of
    official-ness, e.g. locating a run's own configured
    ``SampleSubmission.csv`` to check ``test_predictions.csv`` against, and
    the general, best-effort ``available_source_hashes_match`` check below.
    """

    if not isinstance(resolved, Mapping):
        return None
    data_config = resolved.get("data_config", {})
    if not isinstance(data_config, Mapping):
        return None
    paths = data_config.get("paths", {})
    if not isinstance(paths, Mapping):
        return None
    return _resolve_relative_to_data_config(resolved, paths.get(key))


def _resolve_trusted_path(trusted_data_config_path: Path, value: Any) -> Optional[Path]:
    """Resolve a raw path value from the TRUSTED project root's own
    ``configs/data.yaml`` (GATE-001 correction round 3, items 1 and 3).

    Mirrors ``experiment.py::_resolve_data_path``'s resolution rule (relative
    to the data config file's own parent directory, absolute values passed
    through unchanged) -- except rooted at ``project_root``, the value the
    CALLER of ``audit_run`` explicitly vouches for, never at anything
    embedded in a run's own (untrusted) ``resolved_config.yaml``.
    """

    if value in (None, "", "null"):
        return None
    return resolve_from(trusted_data_config_path, str(value))


def _resolves_under(candidate_value: Any, container_dir: Path) -> bool:
    """True iff ``candidate_value`` names a real, existing file whose
    resolved path lives inside ``container_dir`` (at any depth).

    Used to confirm a recursive run's claimed model paths
    (``full_fit_model_path``/``fold_model_paths`` in ``full_fit_provenance.json``)
    actually live under THIS run's own ``<run_dir>/models`` directory, rather
    than merely existing somewhere on disk -- a schema-valid path pointing at
    a file outside the run (a different run's model, an unrelated file
    engineered to exist, or anything else outside ``models/``) must not be
    accepted as this run's own evidence of having actually fit a model.
    """

    if not candidate_value:
        return False
    try:
        candidate = Path(str(candidate_value)).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    if not candidate.is_file():
        return False
    return container_dir.resolve() in candidate.parents


def _verification_problems(
    trusted_human_gate: Mapping[str, Any],
    verification_path: Optional[Path],
    contract_path: Optional[Path],
    contract_hash: Optional[str],
) -> List[str]:
    """Independently re-derive whether ``data/verification.yaml`` itself
    still shows a valid, current human sign-off, mirroring
    ``experiment.py::enforce_data_verification``'s checks.

    audit.py deliberately does not import from experiment.py -- the audit
    must not trust the runner's own code path -- so this is a parallel,
    audit-local re-implementation. ``trusted_human_gate`` and
    ``verification_path`` come from the TRUSTED project root's own
    ``configs/data.yaml`` (GATE-001 correction round 3, item 3), never from
    a run's own ``resolved_config.yaml`` -- a run cannot redirect this check
    to a fabricated verification file by editing its own artifacts.

    ``contract_hash`` is the signed contract's SHA-256, precomputed by the
    caller (GATE-001 correction round 5, item 4) via a single atomic
    ``read_text_with_hash`` call -- ``None`` when ``contract_path`` does not
    resolve to a readable file. This function never reads the contract
    itself, so this check and the caller's separate parse of the contract's
    Source files table always agree on exactly which bytes were read.

    GATE-001 item 1: without this check, an attacker who mutates BOTH the
    contract (to claim fabricated or merely re-described hashes) AND
    ``data/verification.yaml`` (updating ``contract_sha256`` to re-"sign"
    the tampered contract) would fool every check that only asks "does the
    contract's table agree with the current files and with metadata.json",
    since that question says nothing about whether the contract itself was
    ever actually approved. Must run, and its problems must be recorded,
    before anything derived from the contract's Source files table is
    trusted for anything.
    """

    problems: List[str] = []

    if verification_path is None:
        return ["trusted project's configs/data.yaml human_gate.verification_file does not resolve"]
    if not verification_path.is_file():
        return ["Data verification file is missing: %s" % verification_path]
    try:
        with verification_path.open("r", encoding="utf-8") as handle:
            verification = yaml.safe_load(handle) or {}
    except Exception as exc:  # noqa: BLE001 - collect, never crash the audit
        return ["Could not read/parse data verification file %s: %s" % (verification_path, exc)]
    if not isinstance(verification, Mapping):
        return ["Data verification file %s does not contain a mapping" % verification_path]

    accepted = str(trusted_human_gate.get("accepted_status", "verified")).strip().lower()
    actual_status = str(verification.get("status", "unverified")).strip().lower()
    if actual_status != accepted:
        problems.append(
            "data/verification.yaml status is %r, expected %r" % (actual_status, accepted)
        )
    reviewer = verification.get("reviewer")
    reviewed_at = verification.get("reviewed_at")
    expected_hash = verification.get("contract_sha256")
    if not reviewer:
        problems.append("data/verification.yaml is missing reviewer")
    if not reviewed_at:
        problems.append("data/verification.yaml is missing reviewed_at")
    if not expected_hash:
        problems.append("data/verification.yaml is missing contract_sha256")

    if contract_path is None or contract_hash is None:
        problems.append("signed data contract is missing; cannot cross-check contract_sha256")
    elif expected_hash:
        if str(expected_hash).strip().lower() != contract_hash:
            problems.append(
                "data/verification.yaml's contract_sha256 (%s) does not match the current "
                "contract's hash (%s); the contract changed after signing, or "
                "verification.yaml was re-signed against a different contract"
                % (expected_hash, contract_hash)
            )
    return problems


def _test_submission_problems(
    test: pd.DataFrame, sample_submission: pd.DataFrame, id_column: str
) -> List[str]:
    """Return every mismatch between ``test_predictions.csv`` and
    ``SampleSubmission.csv``'s ID column, without stopping at the first.

    SampleSubmission.csv is the ground truth for which IDs a submission must
    cover -- exactly, both in membership and in row count. Both frames are
    expected to already use the canonical ``id_column`` (``ID_COLUMN`` by the
    time this is called from ``audit_run``).
    """

    problems: List[str] = []
    if id_column not in sample_submission.columns:
        return [f"SampleSubmission.csv is missing the {id_column!r} column"]
    if id_column not in test.columns:
        return [f"test_predictions.csv is missing the {id_column!r} column"]

    sample_raw = sample_submission[id_column]
    test_raw = test[id_column]
    if sample_raw.isna().any():
        problems.append("SampleSubmission.csv contains missing/null IDs")
    if test_raw.isna().any():
        problems.append("test_predictions.csv contains missing/null IDs")

    sample_ids = sample_raw.dropna().astype(str)
    test_ids = test_raw.dropna().astype(str)
    if sample_ids.duplicated().any():
        examples = sample_ids[sample_ids.duplicated(keep=False)].head(5).tolist()
        problems.append(f"SampleSubmission.csv contains duplicate IDs, e.g. {examples}")
    if test_ids.duplicated().any():
        examples = test_ids[test_ids.duplicated(keep=False)].head(5).tolist()
        problems.append(f"test_predictions.csv contains duplicate IDs, e.g. {examples}")

    sample_set = set(sample_ids)
    test_set = set(test_ids)
    unknown = sorted(test_set - sample_set)
    missing = sorted(sample_set - test_set)
    if unknown:
        problems.append(
            f"test_predictions.csv contains {len(unknown)} ID(s) not in "
            f"SampleSubmission.csv, e.g. {unknown[:5]}"
        )
    if missing:
        problems.append(
            f"test_predictions.csv is missing {len(missing)} ID(s) present in "
            f"SampleSubmission.csv, e.g. {missing[:5]}"
        )
    if len(test) != len(sample_submission):
        problems.append(
            f"test_predictions.csv has {len(test)} row(s); SampleSubmission.csv "
            f"has {len(sample_submission)}"
        )
    return problems


def audit_run(run_dir: PathLike, project_root: PathLike, metric_tolerance: float = 1e-12) -> RunAudit:
    """Audit a completed run without trusting the model-building process.

    The audit's primary evidence is the run's own persisted artifacts:
    file completeness, metadata status, ID coverage, finite predictions,
    feature exclusion, fold-role isolation, split hashes, and the recorded
    OOF RMSE. It also independently re-derives evidence that is resolved
    from the run's own ``resolved_config.yaml`` rather than trusted from
    ``metadata.json``, and is not itself a persisted run artifact:

    - ``resolved_config.yaml``'s own hash, recomputed and compared against
      ``metadata.json``'s recorded ``config_hash`` (GATE-001 item 2) -- this
      catches ANY edit to the persisted config made after the run completed,
      including but not limited to ``human_gate`` or a source path.
    - the applicable ``SampleSubmission.csv`` (test predictions must cover
      exactly its ID set) -- resolved from the run's own config for a
      non-official run, or from the TRUSTED project root for an official one
      (GATE-001 correction round 4, item 3; see below).

    ``project_root`` is a REQUIRED, explicit trust anchor (GATE-001
    correction round 3, items 1 and 3): a directory whose ``configs/data.yaml``
    the CALLER of ``audit_run`` vouches for independently of this specific
    run's own artifacts -- typically the actual checked-out project (a
    human reviewer's own clone, or CI's checkout at a reviewed revision),
    never the run directory being audited. It has no default, because the
    entire point is that the caller must consciously supply a trust
    boundary rather than audit_run silently trusting the run to name its
    own. Its ``configs/data.yaml`` must exist and be readable -- a missing
    OR unreadable trusted policy file fails the audit outright
    (``trusted_policy_readable``), rather than being silently treated as "no
    policy, so non-official" (GATE-001 correction round 4, item 1). From
    that policy, ``audit_run`` independently derives:

    - whether this run is even held to the official-run checks at all,
      through the EXPLICIT, top-level ``data_config.data_mode`` field
      (GATE-001 correction round 5, item 1) -- the SAME field and the SAME
      ``data.resolve_data_mode`` function ``experiment.py::enforce_source_immutability``
      reads, so the runner and the audit can never silently disagree about
      what "official" means. A missing or invalid ``data_mode`` fails the
      audit outright (``data_mode_valid``), exactly like a missing trusted
      policy file -- synthetic is never the silent default. This retires
      round 3/4's "does this structurally look official" heuristic
      (``classify_data_gate``/``OFFICIAL_ONLY_PATH_KEYS``) entirely: an
      explicit ``data_mode: synthetic`` is honored unconditionally, with no
      further hash verification, regardless of what ``human_gate`` or
      ``paths`` also happen to contain -- the whole point of an explicit
      declaration is that it is authoritative, not merely one signal among
      several. An explicit ``data_mode: official`` is, in turn, checked for
      internal consistency (GATE-001 correction round 5, item 2) via
      ``data.official_mode_problems`` -- the SAME function the runner calls
      -- which requires BOTH ``human_gate.require_verified_contract: true``
      AND every one of ``REQUIRED_OFFICIAL_PATH_KEYS`` to be configured;
      any inconsistency fails ``source_immutability_verified`` directly. A
      run's own claims about its ``human_gate`` flag, its paths, or its
      recorded ``verified_source_hashes`` never factor into any of this at
      all, so none of them can be edited (before or after the run) to
      change the classification (GATE-001 item 1).
    - for an official run: ``data/verification.yaml``'s own sign-off --
      status, reviewer, review date, and its ``contract_sha256`` against
      the CURRENT contract's hash -- and the five approved source files'
      current hashes, required to resolve to the exact filename GATE-001
      assigns each key, against the signed contract's table (GATE-001 item
      4) -- all resolved from the TRUSTED project root's own
      ``configs/data.yaml``, never from the run's own artifacts (GATE-001
      item 3). The signed contract and the trusted ``SampleSubmission.csv``
      are each read exactly once, atomically hashing and parsing the SAME
      in-memory bytes (GATE-001 correction round 5, item 4), never a
      separate hash-only read followed by a separate parse/text read of the
      same path. The run's own recorded ``verified_source_hashes`` is cross-
      checked against this independently-derived evidence, never trusted by
      itself, since a run cannot be trusted to have honestly reported its
      own approval.

    Separately, the general, best-effort ``available_source_hashes_match``
    check (every run, official or not, resolved from the run's OWN config)
    reuses the trusted ``SampleSubmission.csv`` hash above whenever its own
    claimed path for a key resolves to that same file, instead of a second,
    independent ``sha256_file`` read of it (GATE-001 correction round 6,
    item 3) -- mirroring the reuse the official five-source-file check above
    already does, for this separate check. Any other path -- a different
    file, or any path when this run is not official -- still gets its own
    fresh read.
    """

    directory = Path(run_dir).resolve()
    checks: Dict[str, bool] = {}
    errors: List[str] = []
    recomputed: Dict[str, float] = {}

    _record(checks, errors, "run_directory_exists", directory.is_dir(), f"Missing run directory: {directory}")
    if not directory.is_dir():
        return RunAudit(directory, False, checks, tuple(errors), recomputed)

    missing = [name for name in REQUIRED_RUN_FILES if not (directory / name).is_file()]
    _record(
        checks,
        errors,
        "required_artifacts_present",
        not missing,
        "Missing required run artifacts: %s" % missing,
    )
    if missing:
        return RunAudit(directory, False, checks, tuple(errors), recomputed)

    try:
        with (directory / "resolved_config.yaml").open("r", encoding="utf-8") as handle:
            resolved = yaml.safe_load(handle) or {}
        metrics = _load_json(directory / "metrics.json")
        metadata = _load_json(directory / "metadata.json")
        feature_names = _load_json(directory / "feature_names.json")
        oof = pd.read_csv(directory / "oof_predictions.csv")
        test = pd.read_csv(directory / "test_predictions.csv")
        assignments = pd.read_csv(directory / "fold_assignments.csv")
    except Exception as exc:
        _record(checks, errors, "artifacts_parse", False, "Could not parse artifacts: %s" % exc)
        return RunAudit(directory, False, checks, tuple(errors), recomputed)
    checks["artifacts_parse"] = True

    # GATE-001 correction round 3 (items 1+3): official/synthetic
    # classification and the canonical verification/contract/source paths
    # must come from a TRUSTED external policy -- the project_root the
    # CALLER explicitly vouches for -- never from anything embedded in this
    # run's own (untrusted) resolved_config.yaml. A run directory an
    # unattended loop wrote to is exactly the kind of location this project
    # cannot trust; project_root is presumed to be outside that loop's
    # reach (e.g. a human reviewer's own checked-out clone), so it is safe
    # to treat as ground truth for what "official" means and where the
    # signed contract, the verification file, and the five source files
    # canonically live. GATE-001 correction round 4, item 1: a missing
    # trusted policy file must fail the audit exactly like an unreadable
    # one -- synthetic classification must come from an EXPLICIT, readable
    # policy, never be inferred from the absence of one. Before this fix,
    # pointing project_root at any directory without a configs/data.yaml (an
    # empty checkout, a decoy, or simply the wrong path) silently classified
    # every run audited against it as non-official and skipped
    # source_immutability_verified entirely, regardless of whether the run
    # itself was actually official.
    project_root_resolved = Path(project_root).resolve()
    trusted_data_config_path = project_root_resolved / "configs" / "data.yaml"
    if not trusted_data_config_path.is_file():
        _record(
            checks,
            errors,
            "trusted_policy_readable",
            False,
            "Trusted project root has no configs/data.yaml at %s -- official/synthetic "
            "classification must come from an explicit, readable trusted policy file, "
            "never be inferred from a missing one" % trusted_data_config_path,
        )
        return RunAudit(directory, False, checks, tuple(errors), recomputed)
    try:
        trusted_data_config = load_yaml(trusted_data_config_path)
    except Exception as exc:  # noqa: BLE001 - collect, never crash the audit
        _record(
            checks,
            errors,
            "trusted_policy_readable",
            False,
            "Could not read/parse trusted project configs/data.yaml at %s: %s"
            % (trusted_data_config_path, exc),
        )
        return RunAudit(directory, False, checks, tuple(errors), recomputed)
    checks["trusted_policy_readable"] = True
    trusted_human_gate_raw = trusted_data_config.get("human_gate", {})
    trusted_human_gate: Mapping[str, Any] = (
        trusted_human_gate_raw if isinstance(trusted_human_gate_raw, Mapping) else {}
    )
    trusted_paths_raw = trusted_data_config.get("paths", {})
    trusted_paths: Mapping[str, Any] = trusted_paths_raw if isinstance(trusted_paths_raw, Mapping) else {}

    # GATE-001 correction round 5, item 1: data_mode is the ONE explicit,
    # human-declared signal for official-vs-synthetic, read from the TRUSTED
    # root's own configs/data.yaml -- the SAME field and resolver
    # enforce_source_immutability uses, so the runner and the audit can
    # never silently disagree. A missing or invalid value fails the audit
    # outright, exactly like a missing/unreadable trusted policy file:
    # synthetic classification must never be inferred from data_mode being
    # absent. This retires round 3/4's "does this structurally look
    # official" heuristic entirely.
    data_mode = resolve_data_mode(trusted_data_config)
    if data_mode is None:
        _record(
            checks,
            errors,
            "data_mode_valid",
            False,
            "Trusted project's configs/data.yaml data_mode must be explicitly 'official' or "
            "'synthetic' (found %r at %s) -- official/synthetic classification must come "
            "from an explicit, valid data_mode, never be inferred from a missing or invalid "
            "one" % (trusted_data_config.get("data_mode"), trusted_data_config_path),
        )
        return RunAudit(directory, False, checks, tuple(errors), recomputed)
    checks["data_mode_valid"] = True

    # GATE-001 correction round 5, item 2: the six required official paths
    # (REQUIRED_OFFICIAL_PATH_KEYS), resolved from the TRUSTED root, feed
    # both the official-mode consistency check further down and the
    # sample-submission trust decision (item 3) immediately below. Computed
    # once, early, so every later check shares the same answer.
    official_paths: Dict[str, Optional[Path]] = {
        key: _resolve_trusted_path(trusted_data_config_path, trusted_paths.get(key))
        for key in REQUIRED_OFFICIAL_PATH_KEYS
    }

    # GATE-001 correction round 5, item 4: for an official run, read the
    # trusted SampleSubmission.csv exactly once here -- atomically hashing
    # and parsing the SAME in-memory bytes -- so both the
    # test_predictions_match_sample_submission check below and the five-key
    # hash loop further down reuse this one DataFrame/hash instead of each
    # independently re-reading the file from disk.
    trusted_sample_submission_path: Optional[Path] = None
    trusted_sample_submission_frame: Optional[pd.DataFrame] = None
    trusted_sample_submission_hash: Optional[str] = None
    trusted_sample_submission_error: Optional[str] = None
    if data_mode == DATA_MODE_OFFICIAL:
        trusted_sample_submission_path = official_paths.get("sample_submission")
        if trusted_sample_submission_path is not None and trusted_sample_submission_path.is_file():
            try:
                trusted_sample_submission_frame, trusted_sample_submission_hash = read_csv_with_hash(
                    trusted_sample_submission_path
                )
            except Exception as exc:  # noqa: BLE001 - collect, never crash the audit
                trusted_sample_submission_error = "Could not read SampleSubmission.csv at %s: %s" % (
                    trusted_sample_submission_path,
                    exc,
                )

    # Every OOF/test/submission/ensemble artifact this pipeline persists
    # always uses the fixed canonical ID/Target names (D-013), regardless of
    # what data_config.schema.id_column/experiment_config.task.target_column
    # say -- those describe the RAW source file's own column names (e.g. the
    # real Train file's sample_id/target), not the persisted-artifact
    # contract. Consulting the config here would make the audit validate
    # against the wrong names whenever raw and canonical naming diverge.
    id_column, target_column = ID_COLUMN, TARGET_COLUMN
    _record(
        checks,
        errors,
        "metadata_completed",
        metadata.get("status") == "completed",
        "metadata.json does not declare a completed run",
    )

    # FINAL BASE-005 reconciliation, item 1: the signal that gates every
    # recursive-only evidence check below now comes from TWO independent
    # sources instead of trusting metadata.json alone -- metadata.json's own
    # "inference_mode" key (set to "recursive" exclusively by experiment.py's
    # recursive branch, run_recursive_cv) AND the run's persisted
    # resolved_config.yaml's experiment_config.inference.mode (the same field
    # experiment.py itself reads, via `recursive_enabled`, to decide whether
    # to call run_recursive_cv in the first place). Trusting metadata.json
    # alone was fail-open: a run whose resolved_config.yaml plainly declares
    # inference.mode: recursive, but whose metadata.json omits or falsifies
    # "inference_mode", would previously have every recursive-only check
    # below silently skipped -- exactly the class of downgrade a tampered or
    # buggy metadata.json could exploit. is_recursive_run is now an OR of
    # both sources (either one claiming recursion is enough to trigger the
    # stricter checks; a false "non-recursive" in only one source must never
    # suppress them), and the two sources are separately required to AGREE --
    # any disagreement is itself recorded as a failure below, never silently
    # tolerated. Absent for every run that predates this mission and for
    # every non-recursive run today (neither source ever names anything but
    # "recursive"/"direct" -- omission means non-recursive on both sides), so
    # both conditions are False and every check below that is gated on
    # is_recursive_run stays exactly as permissive as before this
    # reconciliation for those runs ("non-recursive runs must retain
    # existing behavior").
    experiment_config = resolved.get("experiment_config", {}) if isinstance(resolved, Mapping) else {}
    inference_config_from_resolved = (
        experiment_config.get("inference", {}) if isinstance(experiment_config, Mapping) else {}
    )
    recursive_mode_from_config = (
        str(
            inference_config_from_resolved.get("mode", "")
            if isinstance(inference_config_from_resolved, Mapping)
            else ""
        )
        .strip()
        .lower()
        == "recursive"
    )
    recursive_mode_from_metadata = metadata.get("inference_mode") == "recursive"
    is_recursive_run = recursive_mode_from_config or recursive_mode_from_metadata
    _record(
        checks,
        errors,
        "recursive_mode_sources_agree",
        recursive_mode_from_config == recursive_mode_from_metadata,
        "resolved_config.yaml's experiment_config.inference.mode (recursive=%r) disagrees "
        "with metadata.json's inference_mode (recursive=%r) -- a run's declared inference "
        "mode and its recorded metadata must agree"
        % (recursive_mode_from_config, recursive_mode_from_metadata),
    )

    model_config_from_resolved = (
        experiment_config.get("model", {}) if isinstance(experiment_config, Mapping) else {}
    )
    model_name_from_resolved = str(
        model_config_from_resolved.get("name", "")
        if isinstance(model_config_from_resolved, Mapping)
        else ""
    ).strip().lower()

    # GATE-001 item 2: metadata.json's config_hash is captured once, in
    # memory, at run time (experiment.py::_config_hash), from the exact same
    # data that gets persisted into resolved_config.yaml. Recomputing it
    # here from the file this audit actually reads catches ANY edit made to
    # resolved_config.yaml after the run completed -- including, but not
    # limited to, changing human_gate or a source path, since every field of
    # the persisted config participates in the hash. json.dumps(...,
    # sort_keys=True) sorts recursively, so this does not depend on key
    # order surviving the YAML round-trip.
    recomputed_config_hash = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    _record(
        checks,
        errors,
        "config_hash_matches",
        metadata.get("config_hash") == recomputed_config_hash,
        "resolved_config.yaml's recomputed hash (%s) does not match metadata.json's recorded "
        "config_hash (%r); the persisted config changed after the run completed"
        % (recomputed_config_hash, metadata.get("config_hash")),
    )

    required_oof = {id_column, target_column, "prediction", "fold"}
    required_test = {id_column, "prediction"}
    _record(
        checks,
        errors,
        "prediction_columns",
        required_oof.issubset(oof.columns) and required_test.issubset(test.columns),
        "OOF/test prediction columns do not satisfy the persisted contract",
    )
    if checks["prediction_columns"]:
        oof_ids = oof[id_column].astype("string")
        test_ids = test[id_column].astype("string")
        id_integrity = (
            not oof_ids.isna().any()
            and not test_ids.isna().any()
            and not oof_ids.duplicated().any()
            and not test_ids.duplicated().any()
        )
        _record(
            checks,
            errors,
            "prediction_ids_unique",
            id_integrity,
            "OOF or test predictions contain missing/duplicate IDs",
        )
        truth = pd.to_numeric(oof[target_column], errors="coerce").to_numpy(dtype=float)
        oof_prediction = pd.to_numeric(oof["prediction"], errors="coerce").to_numpy(dtype=float)
        test_prediction = pd.to_numeric(test["prediction"], errors="coerce").to_numpy(dtype=float)
        finite = np.isfinite(truth).all() and np.isfinite(oof_prediction).all() and np.isfinite(test_prediction).all()
        _record(
            checks,
            errors,
            "predictions_finite",
            bool(finite),
            "Targets or predictions contain missing/non-finite values",
        )
        if finite:
            recomputed_rmse = rmse(truth, oof_prediction)
            recomputed["oof_rmse"] = recomputed_rmse
            recorded_rmse = float(metrics.get("oof_rmse", np.nan))
            metric_matches = np.isfinite(recorded_rmse) and np.isclose(
                recomputed_rmse, recorded_rmse, rtol=0.0, atol=metric_tolerance
            )
            _record(
                checks,
                errors,
                "oof_rmse_reproduces",
                bool(metric_matches),
                "Recorded OOF RMSE does not match predictions: recorded=%r recomputed=%r"
                % (recorded_rmse, recomputed_rmse),
            )

        # Required, not best-effort: a run's test_predictions.csv must cover
        # exactly the applicable SampleSubmission.csv's ID set and count,
        # with no unknown, missing, null, or duplicate IDs on either side.
        #
        # GATE-001 correction round 4, item 3: for an OFFICIAL run, that file
        # must be resolved from the TRUSTED project_root's own
        # configs/data.yaml, never from the run's own resolved_config.yaml --
        # otherwise a run whose predictions do not actually cover the REAL
        # SampleSubmission.csv's required IDs could redirect
        # data_config.paths.sample_submission at a decoy file engineered to
        # match the (incomplete or wrong) predictions instead, passing a
        # check that only asked "does resolved_config.yaml's own pointer
        # agree with itself". Non-official runs have no trusted root to defer
        # to for this, so they keep resolving from their own config exactly
        # as before.
        if data_mode == DATA_MODE_OFFICIAL:
            sample_submission_source = "trusted project's configs/data.yaml paths.sample_submission"
            if trusted_sample_submission_path is None:
                _record(
                    checks,
                    errors,
                    "test_predictions_match_sample_submission",
                    False,
                    "%s does not resolve a path" % sample_submission_source,
                )
            elif trusted_sample_submission_frame is None:
                _record(
                    checks,
                    errors,
                    "test_predictions_match_sample_submission",
                    False,
                    trusted_sample_submission_error
                    or (
                        "SampleSubmission.csv not found at resolved path (%s): %s"
                        % (sample_submission_source, trusted_sample_submission_path)
                    ),
                )
            else:
                submission_problems = _test_submission_problems(
                    test, trusted_sample_submission_frame, id_column
                )
                _record(
                    checks,
                    errors,
                    "test_predictions_match_sample_submission",
                    not submission_problems,
                    "; ".join(submission_problems),
                )
        else:
            sample_submission_path = _resolve_config_relative_path(resolved, "sample_submission")
            sample_submission_source = "resolved_config.yaml's data_config.paths.sample_submission"
            if sample_submission_path is None:
                _record(
                    checks,
                    errors,
                    "test_predictions_match_sample_submission",
                    False,
                    "%s does not resolve a path" % sample_submission_source,
                )
            elif not sample_submission_path.is_file():
                _record(
                    checks,
                    errors,
                    "test_predictions_match_sample_submission",
                    False,
                    "SampleSubmission.csv not found at resolved path (%s): %s"
                    % (sample_submission_source, sample_submission_path),
                )
            else:
                try:
                    sample_submission = pd.read_csv(sample_submission_path)
                except Exception as exc:
                    _record(
                        checks,
                        errors,
                        "test_predictions_match_sample_submission",
                        False,
                        "Could not read SampleSubmission.csv at %s: %s" % (sample_submission_path, exc),
                    )
                else:
                    submission_problems = _test_submission_problems(test, sample_submission, id_column)
                    _record(
                        checks,
                        errors,
                        "test_predictions_match_sample_submission",
                        not submission_problems,
                        "; ".join(submission_problems),
                    )

    # FINAL BASE-005 reconciliation, item 10: fold_metrics.csv is already
    # required to exist (REQUIRED_RUN_FILES), but its CONTENT was never
    # previously parsed or validated by this function -- a file containing
    # garbage bytes, or only a header with zero rows, satisfied
    # "required_artifacts_present" and was never looked at again. Validated
    # here for EVERY run, recursive or not, against only the nine columns
    # both the non-recursive _run_cv and the recursive run_recursive_cv
    # unconditionally write (fold, train_rows, validation_rows, rmse, bias,
    # persistence_rmse, improvement, train_target_q05, train_target_q95) --
    # deliberately NOT the additional columns that exist only when mask-aware
    # validation or recursive inference is enabled (masked_rows/visible_rows/
    # masked_rmse/visible_rmse/max_chain_depth), since those are legitimately
    # absent otherwise and requiring them unconditionally would reject valid
    # non-mask-aware, non-recursive runs ("preserve valid non-recursive
    # behavior").
    fold_metrics_path = directory / "fold_metrics.csv"
    try:
        fold_metrics_frame = pd.read_csv(fold_metrics_path)
    except Exception as exc:
        fold_metrics_valid = False
        errors.append("Could not read fold_metrics.csv: %s" % exc)
    else:
        required_fold_columns = {
            "fold",
            "train_rows",
            "validation_rows",
            "rmse",
            "bias",
            "persistence_rmse",
            "improvement",
            "train_target_q05",
            "train_target_q95",
        }
        fold_metrics_valid = required_fold_columns.issubset(fold_metrics_frame.columns)
        if not fold_metrics_valid:
            errors.append(
                "fold_metrics.csv is missing required columns: %s"
                % sorted(required_fold_columns - set(fold_metrics_frame.columns))
            )
        elif len(fold_metrics_frame) == 0:
            fold_metrics_valid = False
            errors.append("fold_metrics.csv is empty (no fold rows)")
        else:
            fold_numbers_series = pd.to_numeric(fold_metrics_frame["fold"], errors="coerce")
            fold_numbers_ok = (
                not fold_numbers_series.isna().any()
                and (fold_numbers_series == fold_numbers_series.astype(int)).all()
                and (fold_numbers_series >= 0).all()
                and not fold_numbers_series.duplicated().any()
            )
            if not fold_numbers_ok:
                fold_metrics_valid = False
                errors.append(
                    "fold_metrics.csv's 'fold' column must contain unique, non-negative "
                    "integers; found %r" % (fold_metrics_frame["fold"].tolist(),)
                )
            rmse_values = pd.to_numeric(fold_metrics_frame["rmse"], errors="coerce").to_numpy(dtype=float)
            bias_values = pd.to_numeric(fold_metrics_frame["bias"], errors="coerce").to_numpy(dtype=float)
            if not (np.isfinite(rmse_values).all() and (rmse_values >= 0).all()):
                fold_metrics_valid = False
                errors.append("fold_metrics.csv's 'rmse' column must be finite and non-negative")
            if not np.isfinite(bias_values).all():
                fold_metrics_valid = False
                errors.append("fold_metrics.csv's 'bias' column must be finite")
    _record(
        checks,
        errors,
        "fold_metrics_valid",
        fold_metrics_valid,
        "fold_metrics.csv is malformed, empty, or contains invalid fold/rmse/bias values",
    )

    # FINAL BASE-005 reconciliation, item 6: for a recursive run,
    # oof_predictions.csv and test_predictions.csv must each carry their own
    # chain_depth/tws_source columns -- the per-row evidence every other
    # cross-check below (items 7/8/9) recomputes FROM. Their absence would
    # silently degrade every one of those cross-checks to "cannot verify",
    # which must be a recorded failure, never a vacuous pass.
    recursive_prediction_columns_ok = True
    if is_recursive_run:
        required_recursive_columns = {"chain_depth", "tws_source"}
        missing_oof_cols = required_recursive_columns - set(oof.columns)
        missing_test_cols = required_recursive_columns - set(test.columns)
        if missing_oof_cols or missing_test_cols:
            recursive_prediction_columns_ok = False
            errors.append(
                "A recursive run's oof_predictions.csv/test_predictions.csv must contain "
                "chain_depth and tws_source columns; missing oof=%s test=%s"
                % (sorted(missing_oof_cols), sorted(missing_test_cols))
            )
        else:
            oof_depth_numeric = pd.to_numeric(oof["chain_depth"], errors="coerce")
            test_depth_numeric = pd.to_numeric(test["chain_depth"], errors="coerce")
            depths_ok = (
                not oof_depth_numeric.isna().any()
                and not test_depth_numeric.isna().any()
                and (oof_depth_numeric == oof_depth_numeric.astype(int)).all()
                and (test_depth_numeric == test_depth_numeric.astype(int)).all()
                and (oof_depth_numeric >= 0).all()
                and (test_depth_numeric >= 0).all()
            )
            if not depths_ok:
                recursive_prediction_columns_ok = False
                errors.append(
                    "oof_predictions.csv/test_predictions.csv's chain_depth values must all be "
                    "non-negative integers"
                )
            valid_sources = {"visible", "recursive"}
            oof_sources_ok = set(oof["tws_source"].astype(str).unique()).issubset(valid_sources)
            test_sources_ok = set(test["tws_source"].astype(str).unique()).issubset(valid_sources)
            if not (oof_sources_ok and test_sources_ok):
                recursive_prediction_columns_ok = False
                errors.append(
                    "oof_predictions.csv/test_predictions.csv's tws_source values must all be "
                    "'visible' or 'recursive'"
                )
    _record(
        checks,
        errors,
        "recursive_prediction_columns_valid",
        recursive_prediction_columns_ok,
        "A recursive run's OOF/Test predictions must carry valid chain_depth/tws_source "
        "evidence columns",
    )

    feature_list_ok = isinstance(feature_names, list) and all(
        isinstance(name, str) for name in feature_names
    )
    _record(
        checks,
        errors,
        "feature_manifest_valid",
        feature_list_ok,
        "feature_names.json must contain a list of strings",
    )
    if feature_list_ok:
        leaked = [name for name in feature_names if is_target_column(name, target_column)]
        _record(
            checks,
            errors,
            "target_excluded_from_features",
            not leaked,
            "Target-like columns appear in the feature manifest: %s" % leaked,
        )

    # BASE-005 reconciliation (Phase 3): full_fit_provenance.json.
    # Schema/parse validation (when the file IS present) is unchanged from
    # before this reconciliation and applies regardless of inference mode --
    # a malformed file is never acceptable evidence for anyone. What is NEW
    # is the ``else`` branch: previously an ABSENT file always passed
    # trivially; now it fails closed specifically when this run's own
    # metadata declares inference_mode=recursive, since a recursive run
    # without full-fit provenance has no evidence its Test predictions ever
    # came from the mandated full-Train refit. A non-recursive run (or a run
    # that predates this key entirely) keeps the exact prior behavior: no
    # file, trivial pass.
    full_fit_path = directory / "full_fit_provenance.json"
    if full_fit_path.is_file():
        try:
            full_fit_provenance = _load_json(full_fit_path)
        except Exception as exc:
            _record(
                checks,
                errors,
                "full_fit_provenance_valid",
                False,
                "Could not parse full_fit_provenance.json: %s" % exc,
            )
        else:
            provenance_ok = isinstance(full_fit_provenance, Mapping)
            if provenance_ok:
                # BASE-005 v1->v2 / audit-hardening follow-up: fold_model_paths
                # and fold_best_iterations must be PRESENT (the key itself),
                # in addition to the five keys already required. Their
                # CONTENT is checked separately below -- fold_best_iterations
                # legitimately empty for a non-LightGBM model family is not
                # an error, only the key's absence is.
                provenance_ok = all(
                    key in full_fit_provenance
                    for key in (
                        "mode",
                        "recursive_mode",
                        "train_rows",
                        "train_max_timestamp",
                        "prediction_source",
                        "fold_model_paths",
                        "fold_best_iterations",
                    )
                )
                if not provenance_ok:
                    errors.append(
                        "full_fit_provenance.json is missing one or more required keys "
                        "(mode/recursive_mode/train_rows/train_max_timestamp/"
                        "prediction_source/fold_model_paths/fold_best_iterations): %r"
                        % (sorted(full_fit_provenance.keys()) if isinstance(full_fit_provenance, Mapping) else full_fit_provenance,)
                    )
            # Presence alone is not evidence: a tampered/stale file can carry
            # every required key with the WRONG value (e.g. recursive_mode
            # flipped to false, or prediction_source pointing at a
            # non-recursive code path) just as easily as a missing key.
            if provenance_ok:
                recursive_mode_value = full_fit_provenance.get("recursive_mode")
                if recursive_mode_value is not True:
                    provenance_ok = False
                    errors.append(
                        "full_fit_provenance.json's recursive_mode must be exactly true for a "
                        "recursive run; found %r" % (recursive_mode_value,)
                    )
            if provenance_ok:
                prediction_source_value = full_fit_provenance.get("prediction_source")
                if prediction_source_value != "full_refit_recursive_rollout":
                    provenance_ok = False
                    errors.append(
                        "full_fit_provenance.json's prediction_source must be "
                        "'full_refit_recursive_rollout' for a recursive run; found %r"
                        % (prediction_source_value,)
                    )
            # Schema-valid JSON naming a full-fit model that no longer exists
            # on disk -- or that exists but lives OUTSIDE this run's own
            # models/ directory (a different run's model, or any other file
            # engineered to exist) -- is not real evidence of a completed
            # full refit specific to THIS run.
            models_dir = directory / "models"
            if provenance_ok:
                model_path_value = full_fit_provenance.get("full_fit_model_path")
                if not _resolves_under(model_path_value, models_dir):
                    provenance_ok = False
                    errors.append(
                        "full_fit_provenance.json's full_fit_model_path does not resolve to an "
                        "existing file under %s: %r" % (models_dir, model_path_value)
                    )
            # Every per-fold model must ALSO exist inside THIS run's own
            # models/ directory -- not just the full-fit model, and not
            # merely somewhere on disk. fold_model_paths must be a non-empty
            # list (one entry per fold, written unconditionally regardless of
            # model family) whose every entry resolves to a real file under
            # models/, and every entry must be DISTINCT -- reusing the same
            # file for two different folds is not independent per-fold
            # evidence, even though each individual entry "exists".
            if provenance_ok:
                fold_model_paths_value = full_fit_provenance.get("fold_model_paths")
                fold_model_paths_ok = (
                    isinstance(fold_model_paths_value, list) and len(fold_model_paths_value) > 0
                )
                outside_or_missing_fold_models: List[str] = []
                resolved_fold_model_paths: List[Path] = []
                if fold_model_paths_ok:
                    for entry in fold_model_paths_value:
                        if not _resolves_under(entry, models_dir):
                            outside_or_missing_fold_models.append(str(entry))
                        else:
                            resolved_fold_model_paths.append(Path(str(entry)).resolve())
                if not fold_model_paths_ok or outside_or_missing_fold_models:
                    provenance_ok = False
                    errors.append(
                        "full_fit_provenance.json's fold_model_paths must be a non-empty list "
                        "of existing files under %s; outside/missing: %r (value=%r)"
                        % (models_dir, outside_or_missing_fold_models, fold_model_paths_value)
                    )
                elif len(set(resolved_fold_model_paths)) != len(resolved_fold_model_paths):
                    provenance_ok = False
                    errors.append(
                        "full_fit_provenance.json's fold_model_paths must be pairwise distinct "
                        "(one model file per fold); found: %r" % (fold_model_paths_value,)
                    )
            # fold_best_iterations: for a LightGBM run (the only model family
            # that reports best_iteration_ at all -- recursive.py's own
            # `if best_iteration:` truthy-gated append), the producer writes
            # exactly one entry per fold, so this must be a list of exactly
            # len(fold_model_paths) positive integers. For every other model
            # family (Ridge, persistence, ...), best_iteration_ legitimately
            # does not exist and the list is legitimately empty -- the KEY
            # and its TYPE are still required evidence, but an empty list is
            # not itself an error for those families ("preserve valid
            # non-recursive/non-LightGBM behavior"). Any entry that IS
            # present, for any model family, must still be a positive
            # integer -- a garbage or non-positive value is never acceptable
            # evidence merely because the family permits an empty list.
            if provenance_ok:
                fold_best_iterations_value = full_fit_provenance.get("fold_best_iterations")
                if not isinstance(fold_best_iterations_value, list):
                    provenance_ok = False
                    errors.append(
                        "full_fit_provenance.json's fold_best_iterations must be a list; "
                        "found %r" % (fold_best_iterations_value,)
                    )
                else:
                    entries_are_positive_ints = all(
                        isinstance(value, int) and not isinstance(value, bool) and value > 0
                        for value in fold_best_iterations_value
                    )
                    if not entries_are_positive_ints:
                        provenance_ok = False
                        errors.append(
                            "full_fit_provenance.json's fold_best_iterations entries must all be "
                            "positive integers; found %r" % (fold_best_iterations_value,)
                        )
                    elif model_name_from_resolved == "lightgbm" and fold_model_paths_ok:
                        expected_fold_count = len(fold_model_paths_value)
                        if len(fold_best_iterations_value) != expected_fold_count:
                            provenance_ok = False
                            errors.append(
                                "full_fit_provenance.json's fold_best_iterations must contain "
                                "exactly one positive integer per fold for a lightgbm run "
                                "(expected %d, found %d): %r"
                                % (
                                    expected_fold_count,
                                    len(fold_best_iterations_value),
                                    fold_best_iterations_value,
                                )
                            )
            # "Full-data row count/time evidence": train_rows/train_max_timestamp
            # must be present (checked above) AND sane, not merely present.
            if provenance_ok:
                train_rows_value = full_fit_provenance.get("train_rows")
                train_max_timestamp_value = full_fit_provenance.get("train_max_timestamp")
                row_count_sane = isinstance(train_rows_value, int) and train_rows_value > 0
                timestamp_sane = bool(
                    train_max_timestamp_value
                    and not pd.isna(pd.to_datetime(train_max_timestamp_value, errors="coerce"))
                )
                if not (row_count_sane and timestamp_sane):
                    provenance_ok = False
                    errors.append(
                        "full_fit_provenance.json's train_rows/train_max_timestamp are present "
                        "but not sane: train_rows=%r train_max_timestamp=%r"
                        % (train_rows_value, train_max_timestamp_value)
                    )
            # Sane is not the same as CORRECT: independently re-derive the
            # true full-Train row count and max timestamp from the TRUSTED
            # project root's own Train.csv (never from the run's own
            # artifacts) and require an exact match. A run that trained on a
            # truncated/stale/wrong Train file, or simply hand-edited these
            # two numbers after the fact, must not pass merely because the
            # numbers happen to look plausible in isolation. Scoped to
            # official runs only -- mirrors every other "trust the real
            # files" check in this function (available_source_hashes_match,
            # source_immutability_verified): a synthetic run's trusted
            # config is not expected to name a real Train.csv at all, and
            # data_mode=synthetic is unconditionally exempt from source
            # verification throughout this module.
            if provenance_ok and is_recursive_run and data_mode == DATA_MODE_OFFICIAL:
                trusted_train_path = official_paths.get("train")
                if trusted_train_path is None or not trusted_train_path.is_file():
                    provenance_ok = False
                    errors.append(
                        "Cannot independently verify full_fit_provenance.json's train_rows/"
                        "train_max_timestamp: trusted Train.csv is not resolvable/present at %r"
                        % (trusted_train_path,)
                    )
                else:
                    try:
                        true_train_time = pd.read_csv(trusted_train_path, usecols=["time"])["time"]
                        true_train_rows = int(len(true_train_time))
                        true_train_max_timestamp = (
                            pd.to_datetime(true_train_time).max().strftime("%Y-%m-%d")
                        )
                    except Exception as exc:
                        provenance_ok = False
                        errors.append(
                            "Could not independently re-derive Train row count/max timestamp "
                            "from %s: %s" % (trusted_train_path, exc)
                        )
                    else:
                        claimed_max_timestamp = pd.to_datetime(
                            train_max_timestamp_value, errors="coerce"
                        )
                        claimed_max_timestamp_str = (
                            claimed_max_timestamp.strftime("%Y-%m-%d")
                            if not pd.isna(claimed_max_timestamp)
                            else None
                        )
                        if train_rows_value != true_train_rows:
                            provenance_ok = False
                            errors.append(
                                "full_fit_provenance.json's train_rows=%r does not match the "
                                "trusted Train.csv's actual row count %r"
                                % (train_rows_value, true_train_rows)
                            )
                        if claimed_max_timestamp_str != true_train_max_timestamp:
                            provenance_ok = False
                            errors.append(
                                "full_fit_provenance.json's train_max_timestamp=%r does not "
                                "match the trusted Train.csv's actual maximum timestamp %r"
                                % (train_max_timestamp_value, true_train_max_timestamp)
                            )
            # FINAL BASE-005 reconciliation, item 4: metadata.json embeds its
            # own copy of the full-fit provenance (metadata["full_fit_provenance"],
            # written from the exact same in-memory dict as the standalone
            # full_fit_provenance.json at run time -- experiment.py writes
            # both from recursive_extra["full_fit_provenance"]). The two are
            # identical at write time by construction; any divergence now
            # means one of the two files was edited (or replaced) after the
            # run completed -- itself evidence the run's provenance is no
            # longer trustworthy, even if each file individually still looks
            # internally well-formed.
            if provenance_ok:
                embedded_provenance = metadata.get("full_fit_provenance")
                if not isinstance(embedded_provenance, Mapping):
                    provenance_ok = False
                    errors.append(
                        "metadata.json's full_fit_provenance is missing or not a mapping for a "
                        "recursive run: %r" % (embedded_provenance,)
                    )
                elif dict(embedded_provenance) != dict(full_fit_provenance):
                    provenance_ok = False
                    errors.append(
                        "metadata.json's embedded full_fit_provenance disagrees with the "
                        "standalone full_fit_provenance.json -- one was edited after the run "
                        "completed"
                    )
            _record(
                checks,
                errors,
                "full_fit_provenance_valid",
                provenance_ok,
                "full_fit_provenance.json is malformed or missing required fields",
            )
    elif is_recursive_run:
        _record(
            checks,
            errors,
            "full_fit_provenance_valid",
            False,
            "metadata.json declares inference_mode=recursive but full_fit_provenance.json "
            "is missing",
        )
    else:
        checks["full_fit_provenance_valid"] = True

    # FINAL BASE-005 reconciliation, items 5/7/9: chain-depth diagnostics
    # CSV. Item 5: the ONLY canonical filename is chain_depth_metrics.csv --
    # experiment.py never writes anything else; a prior version of this
    # function also accepted a differently-named "test_chain_depth_metrics.csv"
    # as a substitute, which no production code path has ever written, so a
    # decoy file under that name could previously stand in for the real
    # evidence. Item 9: rows must have unique, non-negative integer
    # chain_depth values (chain_depth_metrics_table never produces a
    # duplicate depth bucket), non-negative counts, and finite RMSE that is
    # ALSO non-negative (a root-mean-square is mathematically never negative;
    # bias may legitimately be negative, so only its finiteness is
    # required). Item 7: for a recursive run, the table is independently
    # RECOMPUTED from oof_predictions.csv's own truth/prediction/chain_depth
    # columns -- via the SAME chain_depth_metrics_table function the
    # producer itself uses -- and compared row-for-row against what is
    # persisted; the file's own internal consistency (checked above) is not
    # evidence it was actually derived from the real OOF predictions, only
    # an independent recomputation is.
    chain_depth_path = directory / "chain_depth_metrics.csv"
    chain_depth_diagnostics_valid = True
    chain_depth_frame: Optional[pd.DataFrame] = None
    chain_depth_file_present = chain_depth_path.is_file()
    if chain_depth_file_present:
        try:
            chain_depth_frame = pd.read_csv(chain_depth_path)
        except Exception as exc:
            chain_depth_diagnostics_valid = False
            errors.append("Could not read chain_depth_metrics.csv: %s" % exc)
            chain_depth_frame = None
        else:
            required_columns = {"chain_depth", "n", "rmse", "bias"}
            if not required_columns.issubset(chain_depth_frame.columns):
                chain_depth_diagnostics_valid = False
                errors.append("chain_depth_metrics.csv is missing chain-depth columns")
                chain_depth_frame = None
            elif len(chain_depth_frame) == 0:
                # An empty (header-only) file trivially satisfies "columns
                # present" and "every value finite" (vacuously true over zero
                # rows) without carrying any actual diagnostic evidence --
                # must be rejected explicitly, not accepted by the absence
                # of a violation.
                chain_depth_diagnostics_valid = False
                errors.append("chain_depth_metrics.csv is empty (no chain-depth rows)")
                chain_depth_frame = None
            else:
                depth_values = pd.to_numeric(chain_depth_frame["chain_depth"], errors="coerce")
                n_values = pd.to_numeric(chain_depth_frame["n"], errors="coerce")
                rmse_values = pd.to_numeric(chain_depth_frame["rmse"], errors="coerce")
                bias_values = pd.to_numeric(chain_depth_frame["bias"], errors="coerce")
                depths_ok = (
                    not depth_values.isna().any()
                    and (depth_values == depth_values.astype(int)).all()
                    and (depth_values >= 0).all()
                    and not depth_values.duplicated().any()
                )
                counts_ok = not n_values.isna().any() and (n_values >= 0).all()
                rmse_numeric = rmse_values.to_numpy(dtype=float)
                bias_numeric = bias_values.to_numpy(dtype=float)
                rmse_ok = np.isfinite(rmse_numeric).all() and (rmse_numeric >= 0).all()
                bias_ok = np.isfinite(bias_numeric).all()
                if not (depths_ok and counts_ok and rmse_ok and bias_ok):
                    chain_depth_diagnostics_valid = False
                    errors.append(
                        "chain_depth_metrics.csv contains invalid chain_depth/n/rmse/bias "
                        "values (depths must be unique non-negative integers; n non-negative; "
                        "rmse finite and non-negative; bias finite)"
                    )
                # chain_depth_metrics.csv (the OOF-side table) must account
                # for every OOF row exactly once -- its own persisted
                # evidence (the "n" column) must agree with the persisted
                # oof_predictions.csv row count, not merely look
                # individually plausible.
                elif int(n_values.sum()) != len(oof):
                    chain_depth_diagnostics_valid = False
                    errors.append(
                        "chain_depth_metrics.csv's chain-depth row counts sum to %d, which does "
                        "not match oof_predictions.csv's %d rows" % (int(n_values.sum()), len(oof))
                    )
    if not chain_depth_file_present:
        if is_recursive_run:
            chain_depth_diagnostics_valid = False
            errors.append(
                "metadata.json/resolved_config.yaml declare a recursive run but the canonical "
                "chain_depth_metrics.csv does not exist"
            )
    elif is_recursive_run and chain_depth_frame is not None and recursive_prediction_columns_ok:
        recomputed_depth_table = chain_depth_metrics_table(
            pd.to_numeric(oof[target_column], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(oof["prediction"], errors="coerce").to_numpy(dtype=float),
            pd.Series(pd.to_numeric(oof["chain_depth"], errors="coerce").to_numpy()),
        )
        persisted_by_depth = {
            int(row.chain_depth): row for row in chain_depth_frame.itertuples(index=False)
        }
        recomputed_by_depth = {
            int(row.chain_depth): row for row in recomputed_depth_table.itertuples(index=False)
        }
        depth_sets_differ = set(persisted_by_depth) != set(recomputed_by_depth)
        value_mismatches: List[str] = []
        if not depth_sets_differ:
            for depth_value, recomputed_row in recomputed_by_depth.items():
                persisted_row = persisted_by_depth[depth_value]
                if int(persisted_row.n) != int(recomputed_row.n):
                    value_mismatches.append(
                        "depth %d: n persisted=%r recomputed=%r"
                        % (depth_value, persisted_row.n, recomputed_row.n)
                    )
                elif not np.isclose(
                    float(persisted_row.rmse), float(recomputed_row.rmse), rtol=0.0, atol=metric_tolerance
                ):
                    value_mismatches.append(
                        "depth %d: rmse persisted=%r recomputed=%r"
                        % (depth_value, persisted_row.rmse, recomputed_row.rmse)
                    )
                elif not np.isclose(
                    float(persisted_row.bias), float(recomputed_row.bias), rtol=0.0, atol=metric_tolerance
                ):
                    value_mismatches.append(
                        "depth %d: bias persisted=%r recomputed=%r"
                        % (depth_value, persisted_row.bias, recomputed_row.bias)
                    )
        if depth_sets_differ or value_mismatches:
            chain_depth_diagnostics_valid = False
            errors.append(
                "chain_depth_metrics.csv does not match a fresh recomputation from "
                "oof_predictions.csv's own truth/prediction/chain_depth columns: "
                "depth_sets_differ=%r mismatches=%r" % (depth_sets_differ, value_mismatches)
            )
    checks["chain_depth_diagnostics_valid"] = chain_depth_diagnostics_valid

    # BASE-005 reconciliation (Phase 3), NEW check: a recursive run's
    # metrics.json must carry non-empty Test chain-depth counts (the mission's
    # "Test chain-depth counts" evidence item) -- experiment.py always writes
    # this for a recursive run (metrics["test_chain_depth_counts"], from
    # RecursiveCVResult.test_chain_depth_counts); its absence means the run's
    # own metrics were hand-edited or truncated after the fact. Trivially
    # passes for a non-recursive run, which never sets this key -- this check
    # did not exist before this reconciliation, so there is no prior
    # behavior for a non-recursive run to preserve.
    test_chain_depth_counts_ok = True
    if is_recursive_run:
        test_chain_depth_counts_value = metrics.get("test_chain_depth_counts")
        test_chain_depth_counts_ok = bool(
            isinstance(test_chain_depth_counts_value, Mapping) and test_chain_depth_counts_value
        )
        # Presence of a non-empty mapping is not the same as VALID evidence:
        # every depth key and every count must be a well-formed non-negative
        # integer, keys must be pairwise distinct once cast to int (guards
        # against e.g. "0" and "0.0" both collapsing onto depth 0 and
        # silently doubling that bucket's weight), and -- since this is the
        # Test set's OWN evidence -- the counts must sum to exactly the
        # number of Test rows this run actually persisted
        # (test_predictions.csv), not merely to some internally-consistent-
        # looking total.
        parsed_test_counts_by_depth: Dict[int, int] = {}
        if test_chain_depth_counts_ok:
            malformed_entries = []
            duplicate_keys = []
            total_count = 0
            for depth_key, count_value in test_chain_depth_counts_value.items():
                try:
                    depth_int = int(depth_key)
                    count_int = int(count_value)
                except (TypeError, ValueError):
                    malformed_entries.append((depth_key, count_value))
                    continue
                if depth_int < 0 or count_int < 0 or float(count_int) != float(count_value):
                    malformed_entries.append((depth_key, count_value))
                    continue
                if depth_int in parsed_test_counts_by_depth:
                    duplicate_keys.append((depth_key, count_value))
                    continue
                parsed_test_counts_by_depth[depth_int] = count_int
                total_count += count_int
            if malformed_entries:
                test_chain_depth_counts_ok = False
                errors.append(
                    "metrics.json's test_chain_depth_counts has malformed/negative "
                    "depth keys or counts: %r" % (malformed_entries,)
                )
            elif duplicate_keys:
                test_chain_depth_counts_ok = False
                errors.append(
                    "metrics.json's test_chain_depth_counts has depth keys that collide "
                    "once cast to int (duplicate effective depths): %r" % (duplicate_keys,)
                )
            elif total_count != len(test):
                test_chain_depth_counts_ok = False
                errors.append(
                    "metrics.json's test_chain_depth_counts sums to %d, which does not "
                    "match test_predictions.csv's %d rows" % (total_count, len(test))
                )
            elif recursive_prediction_columns_ok:
                # Item 8: an internally-consistent-looking histogram (right
                # total, well-formed keys) is still not evidence unless it
                # matches the REAL per-row chain_depth values persisted in
                # test_predictions.csv -- otherwise metrics.json could carry
                # an arbitrary redistribution across depths (e.g. every row
                # misattributed to depth 0) sharing only the correct total,
                # and none of the checks above would have caught it.
                recomputed_test_counts_raw = (
                    pd.to_numeric(test["chain_depth"], errors="coerce")
                    .astype(int)
                    .value_counts()
                    .to_dict()
                )
                recomputed_test_counts = {
                    int(depth_value): int(count_value)
                    for depth_value, count_value in recomputed_test_counts_raw.items()
                }
                if recomputed_test_counts != parsed_test_counts_by_depth:
                    test_chain_depth_counts_ok = False
                    errors.append(
                        "metrics.json's test_chain_depth_counts %r does not match the "
                        "histogram recomputed from test_predictions.csv's own chain_depth "
                        "column %r" % (parsed_test_counts_by_depth, recomputed_test_counts)
                    )
    _record(
        checks,
        errors,
        "test_chain_depth_counts_present",
        test_chain_depth_counts_ok,
        "metadata.json declares inference_mode=recursive but metrics.json's "
        "test_chain_depth_counts is missing, empty, or does not describe every Test row "
        "exactly once with valid non-negative depth keys/counts matching the real "
        "chain_depth values in test_predictions.csv",
    )

    expected_assignment_columns = ["fold", "role", "row_position", "ID"]
    assignment_schema_ok = list(assignments.columns) == expected_assignment_columns
    _record(
        checks,
        errors,
        "fold_assignment_schema",
        assignment_schema_ok,
        "Fold assignments must have ordered columns %s" % expected_assignment_columns,
    )
    if assignment_schema_ok:
        isolated = True
        for _, fold_rows in assignments.groupby("fold", sort=False):
            training = set(fold_rows.loc[fold_rows["role"] == "train", "ID"].astype(str))
            validation = set(
                fold_rows.loc[fold_rows["role"] == "validation", "ID"].astype(str)
            )
            if not training or not validation or training.intersection(validation):
                isolated = False
                break
        _record(
            checks,
            errors,
            "fold_roles_isolated",
            isolated,
            "At least one fold is empty or contains an ID in both train and validation",
        )
        validation_ids = set(
            assignments.loc[assignments["role"] == "validation", "ID"].astype(str)
        )
        oof_ids_for_check = set(oof[id_column].astype(str)) if id_column in oof else set()
        _record(
            checks,
            errors,
            "oof_matches_validation_ids",
            validation_ids == oof_ids_for_check,
            "OOF ID coverage differs from frozen validation assignments",
        )
        actual_split_hash = split_signature(assignments)
        _record(
            checks,
            errors,
            "split_hash_matches",
            metadata.get("split_hash") == actual_split_hash,
            "metadata split hash does not match fold_assignments.csv",
        )

    source_hashes = metadata.get("source_hashes", {})
    source_paths = resolved.get("data_config", {}).get("paths", {}) if isinstance(resolved, Mapping) else {}
    data_config_path = resolved.get("data_config_path") if isinstance(resolved, Mapping) else None
    verified_sources = 0
    mismatched_sources: List[str] = []
    if isinstance(source_hashes, Mapping) and isinstance(source_paths, Mapping) and data_config_path:
        config_directory = Path(str(data_config_path)).resolve().parent
        for key, expected_hash in source_hashes.items():
            value = source_paths.get(key)
            if not value:
                continue
            candidate = Path(str(value))
            if not candidate.is_absolute():
                candidate = (config_directory / candidate).resolve()
            if candidate.is_file():
                verified_sources += 1
                # GATE-001 correction round 6, item 3: when this run's own
                # claimed path for `key` happens to resolve to the SAME file
                # as the trusted SampleSubmission.csv already read atomically
                # above (official runs only), reuse that hash instead of a
                # second, independent sha256_file read of the same path --
                # mirroring the reuse the official five-key loop below already
                # does for the same file, for this separate, best-effort,
                # every-config check. Any other path (a different file, or
                # any path when this run is not official / the trusted read
                # did not happen) still gets its own fresh sha256_file read.
                if (
                    trusted_sample_submission_hash is not None
                    and trusted_sample_submission_path is not None
                    and candidate.resolve() == trusted_sample_submission_path.resolve()
                ):
                    current_hash = trusted_sample_submission_hash
                else:
                    current_hash = sha256_file(candidate)
                if current_hash != expected_hash:
                    mismatched_sources.append(key)
    checks["available_source_hashes_match"] = not mismatched_sources
    if mismatched_sources:
        errors.append("Source-file hashes changed for: %s" % mismatched_sources)
    recomputed["source_files_rehashed"] = float(verified_sources)

    # GATE-001 correction round 3 (items 1+3): independently re-derive the
    # approved hashes from the signed data contract, resolved from the
    # TRUSTED project root, and cross-check independent sources against each
    # other -- verification.yaml's own sign-off, the contract's approval,
    # the CURRENT on-disk files, and what the run itself recorded. A run's
    # own metadata.json is never trusted as approval evidence by itself: a
    # forged "verified_source_hashes" claiming a mutated file was approved
    # is still caught here, because the approved hash comes from re-reading
    # the signed contract at its TRUSTED location, not from metadata.json or
    # from any path the run itself claims. Non-official runs (e.g. synthetic
    # smoke tests, audited against a trusted root whose own configs/data.yaml
    # declares data_mode: synthetic) are not applicable and pass trivially,
    # mirroring enforce_source_immutability's own synthetic short-circuit at
    # run time.
    #
    # GATE-001 correction round 5, item 1: classification comes ENTIRELY
    # from the trusted project's own explicit data_mode -- never from this
    # run's own resolved_config.yaml. A run's own claimed mode, flag, paths,
    # or recorded verified_source_hashes never factor into this decision at
    # all, so editing any of them (before or after the run) cannot change
    # whether the checks below apply. data_mode was already resolved and
    # validated above (data_mode_valid); an explicit "synthetic" is honored
    # unconditionally here, with no further hash verification, regardless of
    # what human_gate or paths also happen to contain.
    if data_mode != DATA_MODE_OFFICIAL:
        checks["source_immutability_verified"] = True
    else:
        # GATE-001 correction round 5, item 2: an explicit data_mode:
        # official declaration is checked for internal consistency via the
        # SAME shared data.official_mode_problems function
        # enforce_source_immutability uses -- human_gate.require_verified_contract
        # true AND every required official path configured. A trusted root
        # cannot declare official mode and then be left inconsistent (flag
        # off, or a required path missing) and have runs audited against it
        # silently pass; any inconsistency fails source_immutability_verified
        # directly, without attempting the hash-verification steps below
        # (which need exactly the paths/flag this check found missing).
        immutability_problems: List[str] = list(official_mode_problems(trusted_human_gate, official_paths))
        contract_hashes: Dict[str, str] = {}
        recorded: Any = {}
        if immutability_problems:
            # GATE-001 correction round 5, item 2: an inconsistent official
            # declaration (flag not true, or a required path missing) fails
            # source_immutability_verified directly, without attempting the
            # hash-verification steps below -- they need exactly the
            # paths/flag this check already found missing, mirroring round
            # 4's fail-closed "looks official but flag is off" outcome.
            # contract_hashes/recorded stay at their empty defaults above, so
            # the five-key loop further down is skipped (its `if
            # contract_hashes:` guard sees an empty mapping).
            pass
        else:
            verification_path = _resolve_trusted_path(
                trusted_data_config_path, trusted_human_gate.get("verification_file")
            )
            contract_path = official_paths["data_contract"]

            # GATE-001 correction round 5, item 4: read the signed contract's
            # bytes exactly once, deriving BOTH its own hash (for the
            # verification.yaml cross-check immediately below) and its parsed
            # Source files table (further below) from that SAME in-memory copy
            # -- never a separate hash-only read followed by a separate
            # text-only read of the same path, which would leave a
            # swap-and-restore window between them.
            contract_text: Optional[str] = None
            contract_hash: Optional[str] = None
            if contract_path is not None and contract_path.is_file():
                try:
                    contract_text, contract_hash = read_text_with_hash(contract_path)
                except OSError as exc:
                    immutability_problems.append(
                        "Could not read signed data contract %s: %s" % (contract_path, exc)
                    )

            # GATE-001 item 1: before trusting ANYTHING the signed contract's
            # Source files table claims, independently confirm that
            # data/verification.yaml itself still shows a valid, current human
            # sign-off for THIS contract -- status, reviewer, review date, and an
            # exact contract_sha256 match -- resolved from the TRUSTED project
            # root (item 3), never from a run's own resolved_config.yaml.
            # Without this, an attacker who controls a run's own artifacts could
            # redirect data_config.paths.data_contract/human_gate.verification_file
            # to a separate, self-consistent, fabricated contract+verification
            # pair and fool every check that only asked "does
            # resolved_config.yaml's own pointers agree with themselves" --
            # resolving from the trusted root instead makes that redirect a
            # no-op.
            immutability_problems.extend(
                _verification_problems(trusted_human_gate, verification_path, contract_path, contract_hash)
            )

            if contract_text is None:
                if contract_path is None or not contract_path.is_file():
                    immutability_problems.append(
                        "trusted project's configs/data.yaml does not resolve a readable "
                        "paths.data_contract"
                    )
                # else: the OSError branch above already recorded why the read failed.
            else:
                try:
                    contract_hashes = parse_contract_source_hashes_from_text(contract_text, contract_path)
                except SchemaError as exc:
                    immutability_problems.append(
                        "signed data contract's Source files table is invalid: %s" % exc
                    )
            recorded = metadata.get("verified_source_hashes")
            if not isinstance(recorded, Mapping):
                recorded = {}
                immutability_problems.append("run metadata's verified_source_hashes is missing or malformed")
        if contract_hashes:
            # GATE-001 item 4 (naming): each key must resolve, from the
            # TRUSTED project root, to a file with the EXACT required
            # filename, not merely to some path whose basename happens to be
            # a key in contract_hashes -- otherwise configuring one key to
            # point at a different, validly-approved file (duplicated,
            # swapped, or aliased) would pass a basename-only lookup. Five
            # pairwise-distinct required filenames also structurally
            # guarantee five distinct resolved files; the explicit
            # distinctness check below is defense in depth against a future
            # change to the mapping, not a reachable failure mode of this
            # loop as written.
            resolved_source_paths: Dict[str, Path] = {}
            for key, required_filename in IMMUTABLE_SOURCE_FILENAMES.items():
                path = _resolve_trusted_path(trusted_data_config_path, trusted_paths.get(key))
                if path is None:
                    immutability_problems.append(
                        "trusted project's configs/data.yaml paths.%s does not resolve" % key
                    )
                    continue
                if path.name != required_filename:
                    immutability_problems.append(
                        "trusted project's configs/data.yaml paths.%s must resolve to a file "
                        "named %r, found %r at %s (duplicated, swapped, aliased, or incorrectly "
                        "named source path)" % (key, required_filename, path.name, path)
                    )
                    continue
                if not path.is_file():
                    immutability_problems.append(
                        "approved source file for %r no longer exists: %s" % (key, path)
                    )
                    continue
                approved_hash = contract_hashes.get(required_filename)
                if approved_hash is None:
                    immutability_problems.append(
                        "signed contract has no approved entry for %r (%s)" % (key, required_filename)
                    )
                    continue
                # GATE-001 correction round 5, item 4: the trusted
                # SampleSubmission.csv was already read atomically above
                # (frame + hash from the SAME bytes); reuse that hash here
                # instead of a second, independent sha256_file read of the
                # same path. Falls back to a fresh read only if that earlier
                # atomic read did not happen or did not succeed, so this
                # loop's own correctness never depends on the cache being
                # populated.
                if key == "sample_submission" and trusted_sample_submission_hash is not None:
                    current_hash = trusted_sample_submission_hash
                else:
                    current_hash = sha256_file(path)
                recorded_hash = recorded.get(key)
                if current_hash != approved_hash:
                    immutability_problems.append(
                        "%s no longer matches the signed contract (approved=%s current=%s)"
                        % (required_filename, approved_hash, current_hash)
                    )
                if recorded_hash != approved_hash:
                    immutability_problems.append(
                        "run metadata's recorded hash for %r does not match the signed contract "
                        "(approved=%s recorded=%r); metadata is not trusted as approval evidence"
                        % (key, approved_hash, recorded_hash)
                    )
                resolved_source_paths[key] = path

            resolved_distinct = {path.resolve() for path in resolved_source_paths.values()}
            if resolved_source_paths and len(resolved_distinct) != len(resolved_source_paths):
                immutability_problems.append(
                    "the approved source paths do not resolve to distinct files: %s"
                    % sorted(str(path) for path in resolved_source_paths.values())
                )
        _record(
            checks,
            errors,
            "source_immutability_verified",
            not immutability_problems,
            "; ".join(immutability_problems),
        )

    return RunAudit(directory, all(checks.values()), checks, tuple(errors), recomputed)


def write_audit_report(audit: RunAudit, output_path: Optional[PathLike] = None) -> Path:
    """Write JSON and a sibling Markdown verification report."""

    json_path = Path(output_path).resolve() if output_path else audit.run_dir / "verification.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(audit.as_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path = json_path.with_suffix(".md")
    lines = [
        "# Independent run verification",
        "",
        "- Run: `%s`" % audit.run_dir,
        "- Result: **%s**" % ("PASS" if audit.passed else "FAIL"),
        "",
        "## Checks",
        "",
    ]
    for name, passed in audit.checks.items():
        lines.append("- [%s] `%s`" % ("x" if passed else " ", name))
    lines.extend(["", "## Errors", ""])
    if audit.errors:
        lines.extend("- %s" % error for error in audit.errors)
    else:
        lines.append("- None")
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path
