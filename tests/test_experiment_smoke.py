from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from drought_forecast.audit import audit_run
from drought_forecast.experiment import run_experiment


def _write_synthetic_project(tmp_path):
    config_dir = tmp_path / "configs"
    raw_dir = tmp_path / "data" / "raw"
    config_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    rows = []
    cells = [(-45.0, -120.0), (-15.0, -30.0), (15.0, 30.0), (45.0, 120.0)]
    for month_index, period in enumerate(pd.period_range("2022-01", periods=8, freq="M")):
        for cell_index, (latitude, longitude) in enumerate(cells):
            tws = 10.0 + 0.4 * month_index + 0.15 * cell_index
            spei_01 = np.sin(month_index / 2.0) + 0.1 * cell_index
            spei_12 = 0.2 * month_index - 0.05 * cell_index
            soil = 2.0 + 0.3 * spei_01 + 0.02 * latitude
            target = tws + 0.6 * spei_01 - 0.2 * spei_12 + 0.1 * soil
            rows.append(
                {
                    "ID": "%s_%s_%s" % (period.to_timestamp().strftime("%Y%m%d"), latitude, longitude),
                    "TWS_t": tws,
                    "SPEI_01": spei_01,
                    "SPEI_12": spei_12,
                    "SOIL_MOISTURE_t": soil,
                    "Target": target,
                }
            )
    train = pd.DataFrame(rows)
    test_rows = []
    for cell_index, (latitude, longitude) in enumerate(cells):
        test_rows.append(
            {
                "ID": "20220901_%s_%s" % (latitude, longitude),
                "TWS_t": 13.2 + 0.15 * cell_index,
                "SPEI_01": -0.4 + 0.1 * cell_index,
                "SPEI_12": 1.6 - 0.05 * cell_index,
                "SOIL_MOISTURE_t": 2.0 + 0.3 * (-0.4 + 0.1 * cell_index) + 0.02 * latitude,
            }
        )
    test = pd.DataFrame(test_rows)
    sample = pd.DataFrame({"ID": test["ID"], "Target": np.zeros(len(test))})
    train.to_csv(raw_dir / "Train.csv", index=False)
    test.to_csv(raw_dir / "Test.csv", index=False)
    sample.to_csv(raw_dir / "SampleSubmission.csv", index=False)

    data_config = {
        # GATE-001 correction round 5, item 1: an explicit data_mode is now
        # required -- a missing value fails run_experiment outright, so this
        # synthetic smoke-test fixture must declare it rather than relying
        # on the absence of human_gate to imply synthetic.
        "data_mode": "synthetic",
        "paths": {
            "train": "../data/raw/Train.csv",
            "test": "../data/raw/Test.csv",
            "labels": None,
            "sample_submission": "../data/raw/SampleSubmission.csv",
        },
        "schema": {"id_column": "ID", "target_column": "Target", "baseline_column": "TWS_t"},
    }
    split_config = {
        "split": {
            "id": "synthetic-expanding-v1",
            "strategy": "expanding_time",
            "n_splits": 2,
            "time_column": "auto",
            "id_column": "ID",
            "validation_steps": "auto",
            "minimum_train_steps": "auto",
            "gap_steps": 0,
        }
    }
    experiment_config = {
        "experiment": {
            "name": "synthetic-ridge",
            "hypothesis_id": "SMOKE-001",
            "hypothesis": "Residual Ridge runs deterministically end to end.",
            "acceptance": "Finite ID-aligned OOF and test predictions.",
            "seed": 1234,
            "max_runtime_minutes": 2,
        },
        "data_config": "data.yaml",
        "split_config": "split.yaml",
        "task": {
            "formulation": "residual",
            "target_column": "Target",
            "reference_column": "TWS_t",
        },
        "features": {
            "numeric_columns": "auto",
            "exclude": ["ID", "Target"],
            "deterministic_builder": True,
        },
        "model": {"name": "ridge", "backend": "scikit_learn", "parameters": {"alpha": 1.0}},
        "evaluation": {"primary_metric": "rmse", "run_spatial_stress": False},
        "outputs": {
            "runs_dir": "../artifacts/runs",
            "registry": "../experiments/registry.csv",
            "overwrite_existing_run": False,
        },
    }
    (config_dir / "data.yaml").write_text(yaml.safe_dump(data_config), encoding="utf-8")
    (config_dir / "split.yaml").write_text(yaml.safe_dump(split_config), encoding="utf-8")
    experiment_path = config_dir / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment_config), encoding="utf-8")
    return experiment_path, len(test)


def test_synthetic_experiment_is_deterministic_and_auditable(tmp_path):
    config_path, test_rows = _write_synthetic_project(tmp_path)
    first = run_experiment(config_path)
    second = run_experiment(config_path)

    first_oof = pd.read_csv(first.oof_predictions_path).sort_values("ID").reset_index(drop=True)
    second_oof = pd.read_csv(second.oof_predictions_path).sort_values("ID").reset_index(drop=True)
    first_test = pd.read_csv(first.test_predictions_path).sort_values("ID").reset_index(drop=True)
    second_test = pd.read_csv(second.test_predictions_path).sort_values("ID").reset_index(drop=True)
    np.testing.assert_allclose(first_oof["prediction"], second_oof["prediction"])
    np.testing.assert_allclose(first_test["prediction"], second_test["prediction"])
    assert first_oof["ID"].is_unique
    assert len(first_test) == test_rows
    assert first.metrics["oof_rmse"] == second.metrics["oof_rmse"]
    assert first.metrics["n_oof_rows"] > 0
    assert np.isfinite(first.metrics["oof_rmse"])

    expected = {
        "resolved_config.yaml",
        "oof_predictions.csv",
        "test_predictions.csv",
        "fold_metrics.csv",
        "fold_assignments.csv",
        "slice_metrics.csv",
        "metrics.json",
        "metadata.json",
        "report.md",
    }
    assert expected.issubset({path.name for path in first.run_dir.iterdir()})
    metadata = json.loads((first.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["seed"] == 1234
    registry = pd.read_csv(tmp_path / "experiments" / "registry.csv")
    assert len(registry) == 2
    assert set(registry["status"]) == {"completed"}
    audit = audit_run(first.run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
