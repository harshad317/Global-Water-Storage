from __future__ import annotations

import json

import pandas as pd
import yaml

from drought_forecast.audit import audit_run, write_audit_report
from drought_forecast.splits import split_signature


def _write_valid_run(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assignments = pd.DataFrame(
        [
            {"fold": 0, "role": "train", "row_position": 0, "ID": "a"},
            {"fold": 0, "role": "validation", "row_position": 1, "ID": "b"},
            {"fold": 1, "role": "train", "row_position": 0, "ID": "a"},
            {"fold": 1, "role": "train", "row_position": 1, "ID": "b"},
            {"fold": 1, "role": "validation", "row_position": 2, "ID": "c"},
        ],
        columns=["fold", "role", "row_position", "ID"],
    )
    assignments.to_csv(run_dir / "fold_assignments.csv", index=False)
    oof = pd.DataFrame(
        {"ID": ["b", "c"], "Target": [2.0, 4.0], "prediction": [1.0, 5.0], "fold": [0, 1]}
    )
    oof.to_csv(run_dir / "oof_predictions.csv", index=False)
    pd.DataFrame({"ID": ["t"], "prediction": [3.0]}).to_csv(
        run_dir / "test_predictions.csv", index=False
    )
    pd.DataFrame({"fold": [0, 1], "rmse": [1.0, 1.0]}).to_csv(
        run_dir / "fold_metrics.csv", index=False
    )
    resolved = {
        "experiment_config": {"task": {"target_column": "Target"}},
        "data_config": {"schema": {"id_column": "ID"}, "paths": {}},
        "data_config_path": str(tmp_path / "configs" / "data.yaml"),
    }
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps({"oof_rmse": 1.0}), encoding="utf-8"
    )
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "status": "completed",
                "split_hash": split_signature(assignments),
                "source_hashes": {},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "feature_names.json").write_text(
        json.dumps(["TWS_t", "SPEI_01"]), encoding="utf-8"
    )
    (run_dir / "report.md").write_text("# Run report\n", encoding="utf-8")
    return run_dir


def test_audit_accepts_consistent_run(tmp_path):
    run_dir = _write_valid_run(tmp_path)
    audit = audit_run(run_dir)
    assert audit.passed
    assert audit.recomputed_metrics["oof_rmse"] == 1.0
    output = write_audit_report(audit)
    assert output.is_file()
    assert output.with_suffix(".md").is_file()


def test_audit_rejects_metric_mismatch_and_target_feature(tmp_path):
    run_dir = _write_valid_run(tmp_path)
    (run_dir / "metrics.json").write_text(
        json.dumps({"oof_rmse": 0.01}), encoding="utf-8"
    )
    (run_dir / "feature_names.json").write_text(
        json.dumps(["TWS_t", "Target"]), encoding="utf-8"
    )
    audit = audit_run(run_dir)
    assert not audit.passed
    assert not audit.checks["oof_rmse_reproduces"]
    assert not audit.checks["target_excluded_from_features"]


def test_audit_rejects_missing_artifacts(tmp_path):
    audit = audit_run(tmp_path / "missing")
    assert not audit.passed
    assert "Missing run directory" in audit.errors[0]

