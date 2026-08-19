from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from drought_forecast.ensemble import (
    align_prediction_frames,
    build_ensemble,
    fit_blend,
)


def test_alignment_uses_ids_and_fits_nonnegative_simplex_weights():
    first = pd.DataFrame(
        {
            "ID": ["a", "b", "c", "d"],
            "Target": [0.0, 1.0, 2.0, 3.0],
            "prediction": [0.0, 0.0, 0.0, 0.0],
        }
    )
    second = pd.DataFrame(
        {
            "ID": ["d", "b", "a", "c"],
            "Target": [3.0, 1.0, 0.0, 2.0],
            "prediction": [4.0, 4.0 / 3.0, 0.0, 8.0 / 3.0],
        }
    )
    aligned = align_prediction_frames([first, second], names=["zero", "scaled"])
    assert aligned.ids.tolist() == ["a", "b", "c", "d"]
    np.testing.assert_allclose(aligned.matrix[:, 1], [0.0, 4.0 / 3.0, 8.0 / 3.0, 4.0])

    blend = fit_blend(aligned)
    np.testing.assert_allclose(blend.weights, [0.25, 0.75], atol=1e-6)
    assert np.all(blend.weights >= 0.0)
    assert blend.weights.sum() == pytest.approx(1.0)
    assert blend.rmse < 1e-8


def test_alignment_rejects_incompatible_member_coverage():
    first = pd.DataFrame(
        {"ID": ["a", "b"], "Target": [1.0, 2.0], "prediction": [1.1, 2.1]}
    )
    second = pd.DataFrame(
        {"ID": ["a", "c"], "Target": [1.0, 3.0], "prediction": [1.0, 3.0]}
    )
    with pytest.raises(ValueError, match="identical ID coverage"):
        align_prediction_frames([first, second])


def test_build_ensemble_writes_id_aligned_artifacts(tmp_path):
    runs = tmp_path / "runs"
    for run_id in ("run-a", "run-b"):
        (runs / run_id).mkdir(parents=True)

    target = pd.DataFrame({"ID": ["x", "y", "z"], "Target": [1.0, 2.0, 3.0]})
    oof_a = target.assign(prediction=[1.0, 2.2, 2.8])
    oof_b = target.iloc[[2, 0, 1]].assign(prediction=[3.1, 0.9, 2.0])
    test_a = pd.DataFrame({"ID": ["t1", "t2"], "prediction": [4.0, 5.0]})
    test_b = pd.DataFrame({"ID": ["t2", "t1"], "prediction": [5.2, 3.8]})
    oof_a.to_csv(runs / "run-a" / "oof_predictions.csv", index=False)
    oof_b.to_csv(runs / "run-b" / "oof_predictions.csv", index=False)
    test_a.to_csv(runs / "run-a" / "test_predictions.csv", index=False)
    test_b.to_csv(runs / "run-b" / "test_predictions.csv", index=False)

    config = {
        "ensemble": {
            "name": "smoke-blend",
            "members": ["run-a", "run-b"],
            "join_key": "ID",
            "target_column": "Target",
            "prediction_column": "prediction",
            "require_identical_oof_ids": True,
            "require_identical_oof_targets": True,
        },
        "optimization": {"weight_sum": 1.0},
        "outputs": {
            "runs_dir": "runs",
            "ensemble_dir": "ensembles",
            "overwrite_existing_run": False,
        },
    }
    config_path = tmp_path / "ensemble.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = build_ensemble(config_path)

    weights = json.loads(result.weights_path.read_text(encoding="utf-8"))
    assert set(weights) == {"run-a", "run-b"}
    assert sum(weights.values()) == pytest.approx(1.0)
    test_output = pd.read_csv(result.test_predictions_path)
    assert test_output["ID"].tolist() == ["t1", "t2"]
    assert np.isfinite(test_output["prediction"]).all()


def _write_two_members(runs_dir):
    for run_id in ("run-a", "run-b"):
        (runs_dir / run_id).mkdir(parents=True)
    target = pd.DataFrame({"ID": ["x", "y", "z"], "Target": [1.0, 2.0, 3.0]})
    target.assign(prediction=[1.0, 2.2, 2.8]).to_csv(
        runs_dir / "run-a" / "oof_predictions.csv", index=False
    )
    target.assign(prediction=[1.1, 1.9, 3.2]).to_csv(
        runs_dir / "run-b" / "oof_predictions.csv", index=False
    )
    pd.DataFrame({"ID": ["t1", "t2"], "prediction": [4.0, 5.0]}).to_csv(
        runs_dir / "run-a" / "test_predictions.csv", index=False
    )
    pd.DataFrame({"ID": ["t1", "t2"], "prediction": [3.9, 5.1]}).to_csv(
        runs_dir / "run-b" / "test_predictions.csv", index=False
    )


def test_build_ensemble_emits_canonical_id_target_columns(tmp_path):
    """Item 4 (PIPE-002 continuation): build_ensemble's own persisted
    oof_predictions.csv/test_predictions.csv must use the canonical ID/Target
    column names -- proving full member consumption through to canonical
    output, not just that the config declared canonical names.
    """
    runs = tmp_path / "runs"
    _write_two_members(runs)
    config = {
        "ensemble": {
            "name": "canonical-check",
            "members": ["run-a", "run-b"],
            "join_key": "ID",
            "target_column": "Target",
            "prediction_column": "prediction",
        },
        "optimization": {"weight_sum": 1.0},
        "outputs": {
            "runs_dir": "runs",
            "ensemble_dir": "ensembles",
            "overwrite_existing_run": False,
        },
    }
    config_path = tmp_path / "ensemble.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    result = build_ensemble(config_path)

    oof_output = pd.read_csv(result.oof_predictions_path)
    test_output = pd.read_csv(result.test_predictions_path)
    assert {"ID", "Target"}.issubset(oof_output.columns)
    assert "ID" in test_output.columns
    assert len(oof_output) == 3
    assert len(test_output) == 2


def test_build_ensemble_rejects_noncanonical_join_key(tmp_path):
    """Item 4: a non-canonical join_key must be rejected explicitly, not
    silently honored or silently overridden -- every member OOF/test file
    this pipeline produces is always keyed by canonical ID (D-013), so a
    different join_key could never correctly match a real member file."""
    runs = tmp_path / "runs"
    _write_two_members(runs)
    config = {
        "ensemble": {
            "name": "bad-join-key",
            "members": ["run-a", "run-b"],
            "join_key": "sample_id",
            "target_column": "Target",
        },
        "outputs": {"runs_dir": "runs", "ensemble_dir": "ensembles"},
    }
    config_path = tmp_path / "ensemble.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="join_key"):
        build_ensemble(config_path)


def test_build_ensemble_rejects_noncanonical_target_column(tmp_path):
    """Item 4: a non-canonical target_column must also be rejected
    explicitly, for the same reason as join_key above."""
    runs = tmp_path / "runs"
    _write_two_members(runs)
    config = {
        "ensemble": {
            "name": "bad-target-column",
            "members": ["run-a", "run-b"],
            "join_key": "ID",
            "target_column": "target",
        },
        "outputs": {"runs_dir": "runs", "ensemble_dir": "ensembles"},
    }
    config_path = tmp_path / "ensemble.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError, match="target_column"):
        build_ensemble(config_path)
