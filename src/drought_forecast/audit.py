"""Independent integrity checks for completed experiment artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from .data import sha256_file
from .metrics import rmse
from .schema import is_target_column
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


def _resolved_roles(config: Mapping[str, Any]) -> Tuple[str, str]:
    experiment_config = config.get("experiment_config", config)
    data_config = config.get("data_config", {})
    if not isinstance(experiment_config, Mapping):
        experiment_config = {}
    if not isinstance(data_config, Mapping):
        data_config = {}
    task = experiment_config.get("task", {})
    schema = data_config.get("schema", {})
    if not isinstance(task, Mapping):
        task = {}
    if not isinstance(schema, Mapping):
        schema = {}
    return str(schema.get("id_column", "ID")), str(task.get("target_column", "Target"))


def _record(checks: Dict[str, bool], errors: List[str], name: str, condition: bool, message: str) -> None:
    checks[name] = bool(condition)
    if not condition:
        errors.append(message)


def audit_run(run_dir: PathLike, metric_tolerance: float = 1e-12) -> RunAudit:
    """Audit a completed run without trusting the model-building process.

    The audit reads only persisted artifacts. It validates file completeness,
    metadata status, ID coverage, finite predictions, feature exclusion,
    fold-role isolation, split hashes, and the recorded OOF RMSE.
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

    id_column, target_column = _resolved_roles(resolved)
    _record(
        checks,
        errors,
        "metadata_completed",
        metadata.get("status") == "completed",
        "metadata.json does not declare a completed run",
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
                if sha256_file(candidate) != expected_hash:
                    mismatched_sources.append(key)
    checks["available_source_hashes_match"] = not mismatched_sources
    if mismatched_sources:
        errors.append("Source-file hashes changed for: %s" % mismatched_sources)
    recomputed["source_files_rehashed"] = float(verified_sources)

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

