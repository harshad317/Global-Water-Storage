"""ID-safe nonnegative ensembling learned exclusively from OOF predictions."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import yaml

from .config import load_yaml, resolve_from
from .schema import ID_COLUMN, TARGET_COLUMN


PathLike = Union[str, Path]


@dataclass(frozen=True)
class AlignedPredictions:
    ids: pd.Series
    matrix: np.ndarray
    names: Tuple[str, ...]
    target: Optional[np.ndarray] = None


@dataclass(frozen=True)
class BlendResult:
    weights: np.ndarray
    predictions: np.ndarray
    rmse: float
    member_rmse: Dict[str, float]
    iterations: int


@dataclass(frozen=True)
class EnsembleArtifacts:
    ensemble_id: str
    output_dir: Path
    oof_predictions_path: Path
    test_predictions_path: Path
    weights_path: Path
    metrics_path: Path
    report_path: Path
    weights: Dict[str, float]
    metrics: Dict[str, Any]


def _prediction_column(frame: pd.DataFrame, requested: str, target_column: str) -> str:
    candidates = [requested, "prediction", "Prediction", "pred", "Target"]
    for candidate in candidates:
        if candidate in frame.columns and not (
            candidate == target_column and requested in frame.columns and requested != target_column
        ):
            return candidate
    raise ValueError(
        "No prediction column found. Looked for %s in %s"
        % (candidates, list(frame.columns))
    )


def align_prediction_frames(
    frames: Sequence[pd.DataFrame],
    names: Optional[Sequence[str]] = None,
    id_column: str = "ID",
    prediction_column: str = "prediction",
    target_column: str = "Target",
    require_identical_ids: bool = True,
    require_identical_targets: bool = True,
    require_target: bool = True,
) -> AlignedPredictions:
    """Align member predictions by ID and reject duplicates or silent row loss."""

    if not frames:
        raise ValueError("At least one prediction frame is required")
    member_names = tuple(names or ["member_%d" % index for index in range(len(frames))])
    if len(member_names) != len(frames) or len(set(member_names)) != len(member_names):
        raise ValueError("Member names must be unique and match the number of frames")

    normalized: List[pd.DataFrame] = []
    id_sets: List[set] = []
    for name, original in zip(member_names, frames):
        if id_column not in original.columns:
            raise ValueError("%s has no %r column" % (name, id_column))
        if original[id_column].isna().any() or original[id_column].duplicated().any():
            raise ValueError("%s contains missing or duplicate IDs" % name)
        prediction_name = _prediction_column(original, prediction_column, target_column)
        columns = [id_column, prediction_name]
        if target_column in original.columns and target_column != prediction_name:
            columns.append(target_column)
        current = original.loc[:, columns].copy()
        current = current.rename(columns={prediction_name: "__prediction"})
        values = pd.to_numeric(current["__prediction"], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("%s contains non-finite predictions" % name)
        normalized.append(current)
        id_sets.append(set(current[id_column].tolist()))

    reference_ids = id_sets[0]
    if require_identical_ids and any(current != reference_ids for current in id_sets[1:]):
        details = [len(reference_ids.symmetric_difference(current)) for current in id_sets[1:]]
        raise ValueError("Prediction members do not have identical ID coverage: %s" % details)

    ordered_ids = normalized[0][id_column]
    if not require_identical_ids:
        common = set.intersection(*id_sets)
        ordered_ids = ordered_ids[ordered_ids.isin(common)]
    if ordered_ids.empty:
        raise ValueError("Prediction members have no common IDs")

    matrix_columns: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    for name, current in zip(member_names, normalized):
        indexed = current.set_index(id_column).reindex(ordered_ids.tolist())
        if indexed["__prediction"].isna().any():
            raise ValueError("%s is missing predictions after ID alignment" % name)
        matrix_columns.append(indexed["__prediction"].to_numpy(dtype=float))
        if target_column in indexed.columns:
            target_values = pd.to_numeric(indexed[target_column], errors="coerce").to_numpy(
                dtype=float
            )
            if not np.isfinite(target_values).all():
                raise ValueError("%s contains non-finite OOF targets" % name)
            targets.append(target_values)

    target: Optional[np.ndarray] = None
    if require_target:
        if len(targets) != len(frames):
            raise ValueError("Every OOF member must contain the target column %r" % target_column)
        target = targets[0]
        if require_identical_targets:
            for name, member_target in zip(member_names[1:], targets[1:]):
                if not np.allclose(
                    target, member_target, equal_nan=False, rtol=1e-10, atol=1e-12
                ):
                    raise ValueError("OOF targets differ for member %s after ID alignment" % name)

    return AlignedPredictions(
        ids=ordered_ids.reset_index(drop=True),
        matrix=np.column_stack(matrix_columns),
        names=member_names,
        target=target,
    )


def project_to_simplex(values: Sequence[float], total: float = 1.0) -> np.ndarray:
    """Euclidean projection onto ``weights >= 0`` and ``sum(weights) = total``."""

    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("Simplex projection requires a non-empty one-dimensional vector")
    if not np.isfinite(vector).all() or total <= 0:
        raise ValueError("Simplex input must be finite and total must be positive")
    ordered = np.sort(vector)[::-1]
    cumulative = np.cumsum(ordered) - total
    candidates = np.nonzero(ordered - cumulative / np.arange(1, len(vector) + 1) > 0)[0]
    if candidates.size == 0:
        return np.full_like(vector, total / len(vector))
    rho = int(candidates[-1])
    threshold = cumulative[rho] / float(rho + 1)
    return np.maximum(vector - threshold, 0.0)


def fit_nonnegative_weights(
    target: Sequence[float],
    prediction_matrix: np.ndarray,
    weight_sum: float = 1.0,
    max_iter: int = 20000,
    tolerance: float = 1e-12,
) -> Tuple[np.ndarray, int]:
    """Fit convex blend weights with deterministic projected gradient descent."""

    y = np.asarray(target, dtype=float)
    matrix = np.asarray(prediction_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != len(y) or matrix.shape[1] == 0:
        raise ValueError("Prediction matrix must have shape (n_rows, n_members)")
    if not np.isfinite(y).all() or not np.isfinite(matrix).all():
        raise ValueError("Target and prediction matrix must be finite")
    weights = np.full(matrix.shape[1], weight_sum / matrix.shape[1], dtype=float)
    spectral_norm = float(np.linalg.norm(matrix, ord=2))
    if spectral_norm == 0:
        return weights, 0
    lipschitz = 2.0 * spectral_norm * spectral_norm / max(1, matrix.shape[0])
    step = 1.0 / lipschitz
    for iteration in range(1, max_iter + 1):
        gradient = 2.0 * matrix.T.dot(matrix.dot(weights) - y) / matrix.shape[0]
        updated = project_to_simplex(weights - step * gradient, total=weight_sum)
        if np.max(np.abs(updated - weights)) <= tolerance:
            return updated, iteration
        weights = updated
    return weights, max_iter


def fit_blend(
    aligned: AlignedPredictions,
    weight_sum: float = 1.0,
    max_iter: int = 20000,
    tolerance: float = 1e-12,
) -> BlendResult:
    if aligned.target is None:
        raise ValueError("OOF targets are required to learn ensemble weights")
    weights, iterations = fit_nonnegative_weights(
        aligned.target,
        aligned.matrix,
        weight_sum=weight_sum,
        max_iter=max_iter,
        tolerance=tolerance,
    )
    predictions = aligned.matrix.dot(weights)
    score = float(np.sqrt(np.mean(np.square(aligned.target - predictions))))
    member_rmse = {
        name: float(np.sqrt(np.mean(np.square(aligned.target - aligned.matrix[:, index]))))
        for index, name in enumerate(aligned.names)
    }
    return BlendResult(weights, predictions, score, member_rmse, iterations)


def blend_with_weights(aligned: AlignedPredictions, weights: Sequence[float]) -> np.ndarray:
    values = np.asarray(weights, dtype=float)
    if values.shape != (aligned.matrix.shape[1],):
        raise ValueError("Weight count does not match ensemble member count")
    if not np.isfinite(values).all() or np.any(values < 0) or not np.isclose(values.sum(), 1.0):
        raise ValueError("Blend weights must be finite, nonnegative, and sum to one")
    return aligned.matrix.dot(values)


def _read_member(
    member: Any, runs_dir: Path
) -> Tuple[str, pd.DataFrame, pd.DataFrame, Dict[str, str]]:
    if isinstance(member, str):
        name = member
        run_dir = runs_dir / member
        oof_path = run_dir / "oof_predictions.csv"
        test_path = run_dir / "test_predictions.csv"
    elif isinstance(member, Mapping):
        name = str(member.get("name", member.get("run_id", "member")))
        run_dir = runs_dir / str(member.get("run_id", name))
        oof_path = Path(member.get("oof_path", run_dir / "oof_predictions.csv"))
        test_path = Path(member.get("test_path", run_dir / "test_predictions.csv"))
    else:
        raise TypeError("Each ensemble member must be a run ID or mapping")
    if not oof_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Missing OOF/test artifacts for %s: %s, %s" % (name, oof_path, test_path)
        )
    metadata_path = run_dir / "metadata.json"
    metadata: Dict[str, Any] = {}
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return name, pd.read_csv(oof_path), pd.read_csv(test_path), {
        "oof_path": str(oof_path.resolve()),
        "test_path": str(test_path.resolve()),
        "oof_sha256": _sha256_file(oof_path),
        "test_sha256": _sha256_file(test_path),
        "metadata": metadata,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_ensemble(config_path: PathLike) -> EnsembleArtifacts:
    """Build and persist an ensemble from the repository's ensemble YAML."""

    started_clock = time.monotonic()
    config_file = Path(config_path).resolve()
    config = load_yaml(config_file)
    ensemble_config = dict(config.get("ensemble", {}))
    optimization = dict(config.get("optimization", {}))
    outputs = dict(config.get("outputs", {}))
    members = list(ensemble_config.get("members", []))
    if len(members) < 2:
        raise ValueError("An ensemble requires at least two verified member runs")

    # Every OOF/test artifact this pipeline persists is always keyed by the
    # canonical ID/Target names (D-013), regardless of any raw source file's
    # own column names, so a non-canonical join_key/target_column could never
    # correctly match a real member file. Reject explicitly -- before
    # touching any member file on disk -- instead of silently using, or
    # silently overriding, a misconfigured value.
    id_column = str(ensemble_config.get("join_key", ID_COLUMN))
    if id_column != ID_COLUMN:
        raise ValueError(
            "ensemble.join_key must be the canonical %r; every OOF/test prediction "
            "artifact this pipeline persists uses that name regardless of raw "
            "source-file naming, so a different join_key can never match a real "
            "member file. Got %r." % (ID_COLUMN, id_column)
        )
    target_column = str(ensemble_config.get("target_column", TARGET_COLUMN))
    if target_column != TARGET_COLUMN:
        raise ValueError(
            "ensemble.target_column must be the canonical %r for the same reason. "
            "Got %r." % (TARGET_COLUMN, target_column)
        )
    prediction_column = str(ensemble_config.get("prediction_column", "prediction"))

    runs_dir = resolve_from(config_file, outputs.get("runs_dir", "../artifacts/runs"))
    ensemble_root = resolve_from(
        config_file, outputs.get("ensemble_dir", "../artifacts/ensembles")
    )
    names: List[str] = []
    oof_frames: List[pd.DataFrame] = []
    test_frames: List[pd.DataFrame] = []
    provenance: Dict[str, Any] = {}
    for member in members:
        name, oof, test, paths = _read_member(member, runs_dir)
        names.append(name)
        oof_frames.append(oof)
        test_frames.append(test)
        provenance[name] = paths

    metadata_values = [details["metadata"] for details in provenance.values()]
    metadata_present = [bool(value) for value in metadata_values]
    if any(metadata_present) and not all(metadata_present):
        raise ValueError("Either every ensemble member must have metadata.json or none may")
    common_metadata: Dict[str, str] = {}
    if all(metadata_present):
        for key in ("data_hash", "split_hash", "split_id"):
            values = {str(value.get(key, "")) for value in metadata_values}
            if len(values) != 1 or "" in values:
                raise ValueError("Ensemble members have incompatible %s values: %s" % (key, values))
            common_metadata[key] = next(iter(values))

    oof_aligned = align_prediction_frames(
        oof_frames,
        names=names,
        id_column=id_column,
        prediction_column=prediction_column,
        target_column=target_column,
        require_identical_ids=bool(ensemble_config.get("require_identical_oof_ids", True)),
        require_identical_targets=bool(
            ensemble_config.get("require_identical_oof_targets", True)
        ),
        require_target=True,
    )
    blend = fit_blend(
        oof_aligned,
        weight_sum=float(optimization.get("weight_sum", 1.0)),
        max_iter=int(optimization.get("max_iter", 20000)),
        tolerance=float(optimization.get("tolerance", 1e-12)),
    )
    test_aligned = align_prediction_frames(
        test_frames,
        names=names,
        id_column=id_column,
        prediction_column=prediction_column,
        target_column=target_column,
        require_identical_ids=True,
        require_target=False,
    )
    test_predictions = blend_with_weights(test_aligned, blend.weights)
    acceptance = dict(config.get("acceptance", {}))
    best_member_rmse = min(blend.member_rmse.values())
    accepted = blend.rmse < best_member_rmse - float(acceptance.get("tolerance", 1e-12))
    if not bool(acceptance.get("must_beat_every_member_oof", True)):
        accepted = True

    digest = hashlib.sha256(
        json.dumps(
            {"config": config, "members": names, "weights": blend.weights.tolist()},
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:10]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ensemble_name = str(ensemble_config.get("name", "ensemble"))
    ensemble_id = "%s-%s-%s" % (ensemble_name, timestamp, digest)
    output_dir = ensemble_root / ensemble_id
    if output_dir.exists() and not bool(outputs.get("overwrite_existing_run", False)):
        raise FileExistsError("Ensemble output already exists: %s" % output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    oof_output = pd.DataFrame(
        {
            id_column: oof_aligned.ids,
            target_column: oof_aligned.target,
            prediction_column: blend.predictions,
        }
    )
    test_output = pd.DataFrame(
        {id_column: test_aligned.ids, prediction_column: test_predictions}
    )
    oof_path = output_dir / "oof_predictions.csv"
    test_path = output_dir / "test_predictions.csv"
    weights_path = output_dir / "weights.json"
    metrics_path = output_dir / "metrics.json"
    oof_output.to_csv(oof_path, index=False)
    test_output.to_csv(test_path, index=False)
    weights = {name: float(weight) for name, weight in zip(names, blend.weights)}
    metrics: Dict[str, Any] = {
        "ensemble_id": ensemble_id,
        "oof_rmse": blend.rmse,
        "member_rmse": blend.member_rmse,
        "iterations": blend.iterations,
        "n_oof_rows": len(oof_output),
        "n_test_rows": len(test_output),
        "best_member_rmse": best_member_rmse,
        "accepted": accepted,
    }
    weights_path.write_text(json.dumps(weights, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    from .reporting import write_ensemble_report

    report_path = write_ensemble_report(
        output_dir / "report.md", ensemble_id, metrics, weights, provenance
    )
    runtime = time.monotonic() - started_clock
    metadata = {
        "ensemble_id": ensemble_id,
        "status": "accepted" if accepted else "rejected",
        "runtime_seconds": runtime,
        "member_run_ids": names,
        "data_hash": common_metadata.get("data_hash", "unavailable"),
        "split_hash": common_metadata.get("split_hash", "unavailable"),
        "split_id": common_metadata.get("split_id", "unavailable"),
        "weights_frozen_before_leaderboard": True,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    registry_value = outputs.get("registry")
    if registry_value:
        from .experiment import append_experiment_registry

        registry_path = resolve_from(config_file, registry_value)
        append_experiment_registry(
            registry_path,
            {
                "run_id": ensemble_id,
                "git_sha": "unavailable",
                "data_hash": metadata["data_hash"],
                "split_id": metadata["split_id"],
                "seed": optimization.get("seed", ""),
                "features": ";".join(names),
                "model": "nonnegative_oof_blend",
                "oof_rmse": blend.rmse,
                "runtime_seconds": runtime,
                "model_size_mb": (
                    weights_path.stat().st_size + test_path.stat().st_size
                )
                / (1024.0 * 1024.0),
                "status": metadata["status"],
                "notes": json.dumps(weights, sort_keys=True),
            },
        )

    return EnsembleArtifacts(
        ensemble_id=ensemble_id,
        output_dir=output_dir,
        oof_predictions_path=oof_path,
        test_predictions_path=test_path,
        weights_path=weights_path,
        metrics_path=metrics_path,
        report_path=report_path,
        weights=weights,
        metrics=metrics,
    )
