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
from .data import CompetitionData, load_competition_data, sha256_file
from .features import build_features
from .metrics import evaluate_forecast, grouped_metrics, rmse
from .models import (
    create_estimator,
    feature_importance,
    fit_estimator,
    persistence_values,
    split_model_config,
    target_transform_from_config,
)
from .reporting import write_run_report
from .schema import extract_spatiotemporal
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
    contract_path = _resolve_data_path(resolved, "data_contract")
    if contract_path is None or not contract_path.is_file():
        raise PermissionError("The reviewed data contract file is missing")
    actual_hash = sha256_file(contract_path)
    if str(expected_hash).strip().lower() != actual_hash:
        raise PermissionError(
            "The data contract changed after approval; expected %s but found %s"
            % (expected_hash, actual_hash)
        )


def _load_data(resolved: ResolvedExperimentConfig) -> CompetitionData:
    enforce_data_verification(resolved)
    schema = dict(resolved.data.get("schema", {}))
    train_path = _resolve_data_path(resolved, "train")
    test_path = _resolve_data_path(resolved, "test")
    sample_path = _resolve_data_path(resolved, "sample_submission")
    if train_path is None or test_path is None or sample_path is None:
        raise ValueError("Data config must resolve train, test, and sample_submission paths")
    return load_competition_data(
        train_path=train_path,
        test_path=test_path,
        sample_submission_path=sample_path,
        labels_path=_resolve_data_path(resolved, "labels"),
        id_column=str(schema.get("id_column", "ID")),
        target_column=str(schema.get("target_column", "Target")),
    )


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
    data: CompetitionData, config: Mapping[str, Any], target_column: str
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
        generated_families = {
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
        drop_columns: List[str] = []
        for flag, columns in generated_families.items():
            if feature_config.get(flag, True) is False:
                drop_columns.extend(columns)
        if feature_config.get("add_spei_contrasts", True) is False:
            drop_columns.extend(
                column for column in train_features.columns if column.startswith("spei_contrast_")
            )
        train_features = train_features.drop(columns=drop_columns, errors="ignore")
        test_features = test_features.drop(columns=drop_columns, errors="ignore")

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
                column for column in train_features.columns if column.startswith("spei_contrast_")
            )
            requested = {str(column) for column in numeric_columns}
            keep = [
                column
                for column in train_features.columns
                if column in requested or column in generated
            ]
            train_features = train_features.loc[:, keep]
            test_features = test_features.loc[:, keep]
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
    target_column: str,
    run_dir: Path,
    model_prefix: str = "fold",
    predict_test: bool = True,
    save_models: bool = True,
    deadline: Optional[float] = None,
) -> _CVResult:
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
        raw_valid = estimator.predict(X_valid)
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
        fold_records.append(
            {
                "fold": fold,
                "train_rows": len(train_index),
                "validation_rows": len(valid_index),
                "rmse": diagnostics["rmse"],
                "persistence_rmse": diagnostics["persistence_rmse"],
                "improvement": diagnostics["rmse_improvement"],
                "train_target_q05": lower_threshold,
                "train_target_q95": upper_threshold,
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
            "ID": ids.iloc[np.flatnonzero(covered)].astype(str).to_numpy(),
            target_column: y[covered],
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
                "ID": test_ids.astype(str).to_numpy(),
                "prediction": np.mean(np.column_stack(test_fold_predictions), axis=1),
            }
        )
    assignments = freeze_split_assignments(raw_train, splits, id_column="ID")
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
    raw_rows: pd.DataFrame, oof: pd.DataFrame, target_column: str = "Target"
) -> pd.DataFrame:
    positions = raw_rows["ID"].astype(str).reset_index().set_index("ID")
    aligned_positions = positions.loc[oof["ID"].astype(str), "index"].to_numpy(dtype=int)
    canonical = extract_spatiotemporal(raw_rows.iloc[aligned_positions]).reset_index(drop=True)
    diagnostic = pd.DataFrame(index=np.arange(len(oof)))
    diagnostic["month"] = canonical["timestamp"].dt.month.to_numpy()
    diagnostic["latitude_band"] = pd.cut(
        canonical["latitude"], bins=[-90, -60, -30, 0, 30, 60, 90], include_lowest=True
    ).astype(str)
    diagnostic["spatial_block"] = spatial_block_labels(
        raw_rows.iloc[aligned_positions]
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
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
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
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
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
    config = resolved.experiment
    experiment_config = dict(config.get("experiment", {}))
    outputs = dict(config.get("outputs", {}))
    task = dict(config.get("task", {}))
    evaluation = dict(config.get("evaluation", {}))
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
        data = _load_data(resolved)
        target_column = data.train_schema.target_column or str(task.get("target_column", "Target"))
        id_column = data.train_schema.id_column
        train_features, test_features = _build_feature_frames(data, config, target_column)
        feature_names = list(train_features.columns)
        y = pd.to_numeric(data.train[target_column], errors="raise").to_numpy(dtype=float)
        ids = data.train[id_column].astype(str).reset_index(drop=True)
        test_ids = data.test[data.test_schema.id_column].astype(str).reset_index(drop=True)
        primary_splits = make_configured_splits(data.train, resolved.split)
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
            target_column=target_column,
            run_dir=run_dir,
            deadline=deadline,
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

        truth = primary.oof_frame[target_column].to_numpy(dtype=float)
        prediction = primary.oof_frame["prediction"].to_numpy(dtype=float)
        id_to_reference = pd.Series(
            data.train[str(task.get("reference_column", "TWS_t"))].to_numpy(dtype=float),
            index=ids,
        )
        reference = id_to_reference.loc[primary.oof_frame["ID"]].to_numpy(dtype=float)
        score = evaluate_forecast(truth, prediction, reference)
        slices = _slice_metrics(
            data.train.reset_index(drop=True), primary.oof_frame, target_column=target_column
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
            "persistence_rmse": score["persistence_rmse"],
            "absolute_improvement_vs_persistence": score["rmse_improvement"],
            "relative_improvement_vs_persistence": score["rmse_improvement_percent"] / 100.0,
            "n_oof_rows": len(primary.oof_frame),
            "fold_metrics": primary.fold_metrics.to_dict(orient="records"),
            "extreme_metrics": extremes,
            "extreme_rmse": extreme_rmse,
            "spatial_rmse": None,
        }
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
                target_column=target_column,
                run_dir=run_dir,
                model_prefix="spatial_fold",
                predict_test=False,
                save_models=False,
                deadline=deadline,
            )
            spatial.oof_frame.to_csv(run_dir / "spatial_oof_predictions.csv", index=False)
            spatial.fold_metrics.to_csv(run_dir / "spatial_fold_metrics.csv", index=False)
            metrics["spatial_rmse"] = rmse(
                spatial.oof_frame[target_column], spatial.oof_frame["prediction"]
            )

        runtime = time.monotonic() - started_clock
        model_size = sum(path.stat().st_size for path in primary.model_paths) / (1024.0 * 1024.0)
        finished = datetime.now(timezone.utc)
        metadata: Dict[str, Any] = {
            "run_id": run_id,
            "status": "completed",
            "seed": seed,
            "git_sha": git_sha,
            "data_hash": data_hash,
            "source_hashes": source_hashes,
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
