"""Phase 3 smoke test: an official, mask-aware direct-Ridge run.

This is the mission's required "small end-to-end smoke test" for
``configs/005_ridge_direct_maskaware.yaml``'s real mechanism -- run here
against a tiny synthetic fixture (never real data; ``data/verification.yaml``
and real ``data/raw`` are never touched by a test) before the one authorized
full official experiment runs against the real files.

Two properties matter:

1. The whole pipeline (frozen split -> mask lookup -> masked estimator input
   -> masked/visible/persistence reporting) completes without crashing and
   produces finite, mission-shaped metrics (``test_mask_aware_run_...``).
2. Masking is not a no-op: a validation row the frozen split marks masked
   must have its TWS_t genuinely hidden from the estimator at predict time,
   while a visible row keeps its true value (``test_mask_aware_validation_...``).
   Proven by injecting an absurd, out-of-training-range TWS_t value on one
   masked row and one visible row of the same fold: a masked absurd value
   must be imputed away (prediction stays near the training target range); a
   visible absurd value must reach the model (prediction blows up) -- this
   also proves the fixture's model is actually sensitive to TWS_t, so the
   masked-row result cannot be dismissed as a model that ignores TWS_t
   anyway.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from drought_forecast.data import generate_data_contract, sha256_file
from drought_forecast.experiment import run_experiment
from drought_forecast.split_freeze import freeze_primary_split


def _write_mask_aware_project(tmp_path, *, tws_overrides=None):
    """Build a tiny official project wired exactly like 005_ridge_direct_maskaware.yaml.

    8 months (2021-01..2021-08), 3 cells, 2 expanding-window folds with a
    2-month validation window each: fold 0 trains Jan-Apr and validates
    May-Jun; fold 1 trains Jan-Jun and validates Jul-Aug. Within EACH fold's
    OWN validation window the mask simulation marks the FIRST validation
    month visible (nothing precedes it within that fold's own held-out
    population -- the prior month is training data for that fold, not part
    of the population) and the SECOND masked (the first month, same cells,
    precedes it by exactly one step within that same population) --
    mirroring the real frozen split's own rule exactly. So: May=visible,
    Jun=masked (fold 0); Jul=visible, Aug=masked (fold 1).

    ``tws_overrides``: optional ``{ID: value}`` to inject an out-of-range
    TWS_t for specific rows (used by the masking-effectiveness test).
    """

    config_dir = tmp_path / "configs"
    raw_dir = tmp_path / "data" / "raw"
    docs_dir = tmp_path / "docs"
    config_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)

    cells = [(-45.0, -120.0), (-15.0, -30.0), (15.0, 30.0)]
    overrides = dict(tws_overrides or {})

    def make_id(timestamp, latitude, longitude):
        return f"{timestamp.strftime('%Y%m%d')}_{latitude:g}_{longitude:g}"

    rows = []
    for month_offset in range(8):
        timestamp = pd.Timestamp("2021-01-01") + pd.DateOffset(months=month_offset)
        for cell_index, (latitude, longitude) in enumerate(cells):
            row_id = make_id(timestamp, latitude, longitude)
            tws = 10.0 + 0.4 * month_offset + 0.15 * cell_index
            if row_id in overrides:
                tws = overrides[row_id]
            spei_01 = np.sin(month_offset / 2.0) + 0.1 * cell_index
            spei_12 = 0.2 * month_offset - 0.05 * cell_index
            soil = 2.0 + 0.3 * spei_01 + 0.02 * latitude
            target = tws + 0.6 * spei_01 - 0.2 * spei_12 + 0.1 * soil
            rows.append(
                {
                    "ID": row_id,
                    "time": timestamp.strftime("%Y-%m-%d"),
                    "lat": latitude,
                    "lon": longitude,
                    "TWS_t": tws,
                    "SPEI_01": spei_01,
                    "SPEI_12": spei_12,
                    "SOIL_MOISTURE_t": soil,
                    "Target": target,
                }
            )
    train = pd.DataFrame(rows)

    test_timestamp = pd.Timestamp("2021-09-01")
    test_rows = []
    for cell_index, (latitude, longitude) in enumerate(cells):
        test_rows.append(
            {
                "ID": make_id(test_timestamp, latitude, longitude),
                "time": test_timestamp.strftime("%Y-%m-%d"),
                "lat": latitude,
                "lon": longitude,
                "TWS_t": 13.2 + 0.15 * cell_index,
                "SPEI_01": -0.4 + 0.1 * cell_index,
                "SPEI_12": 1.6 - 0.05 * cell_index,
                "SOIL_MOISTURE_t": 2.0 + 0.3 * (-0.4 + 0.1 * cell_index) + 0.02 * latitude,
            }
        )
    test = pd.DataFrame(test_rows)
    sample = pd.DataFrame({"ID": test["ID"], "Target": np.zeros(len(test))})

    train_path = raw_dir / "Train.csv"
    test_path = raw_dir / "Test.csv"
    sample_path = raw_dir / "SampleSubmission.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    sample.to_csv(sample_path, index=False)

    notebook_path = raw_dir / "StarterNotebook.ipynb"
    pdf_path = raw_dir / "Trustworthiness_Evaluation.pdf"
    notebook_path.write_text('{"cells": []}\n', encoding="utf-8")
    pdf_path.write_bytes(b"%PDF-1.4 fake-for-test")

    contract_path = docs_dir / "data_contract.md"
    generate_data_contract(
        train_path,
        test_path,
        sample_path,
        output_path=contract_path,
        starter_notebook_path=notebook_path,
        trustworthiness_document_path=pdf_path,
    )
    verification = {
        "status": "verified",
        "reviewer": "human-reviewer",
        "reviewed_at": "2026-08-13",
        "contract_sha256": sha256_file(contract_path),
        "notes": "Phase 3 mask-aware-Ridge smoke test fixture.",
    }
    (tmp_path / "data" / "verification.yaml").write_text(yaml.safe_dump(verification), encoding="utf-8")

    data_config = {
        "data_mode": "official",
        "paths": {
            "train": "../data/raw/Train.csv",
            "test": "../data/raw/Test.csv",
            "labels": None,
            "sample_submission": "../data/raw/SampleSubmission.csv",
            "starter_notebook": "../data/raw/StarterNotebook.ipynb",
            "trustworthiness_document": "../data/raw/Trustworthiness_Evaluation.pdf",
            "data_contract": "../docs/data_contract.md",
        },
        "schema": {"id_column": "ID", "target_column": "Target", "baseline_column": "TWS_t"},
        "immutability": {"raw_files_are_read_only": True, "allow_overwrite_raw": False, "verify_hash_before_each_run": True},
        "human_gate": {
            "require_verified_contract": True,
            "verification_file": "../data/verification.yaml",
            "accepted_status": "verified",
        },
    }
    (config_dir / "data.yaml").write_text(yaml.safe_dump(data_config), encoding="utf-8")

    split_section = {
        "id": "phase3_smoke_v1",
        "strategy": "expanding_time",
        "n_splits": 2,
        "time_column": "time",
        "id_column": "ID",
        "validation_steps": 2,
        "minimum_train_steps": 4,
        "gap_steps": 0,
        "frozen_dir": "../artifacts/splits/phase3_smoke_v1",
    }
    (config_dir / "split.yaml").write_text(yaml.safe_dump({"split": split_section}), encoding="utf-8")
    freeze_primary_split(
        train_path=train_path,
        split_config_path=config_dir / "split.yaml",
        output_dir=tmp_path / "artifacts" / "splits" / "phase3_smoke_v1",
        project_root=tmp_path,
    )

    experiment_config = {
        "experiment": {
            "name": "phase3-mask-aware-smoke",
            "hypothesis_id": "BASE-003",
            "hypothesis": "Direct Ridge with mask-aware validation runs end to end.",
            "acceptance": "Finite predictions; masked/visible/persistence metrics reported.",
            "seed": 20260813,
            "max_runtime_minutes": 2,
        },
        "data_config": "data.yaml",
        "split_config": "split.yaml",
        "task": {"formulation": "direct", "target_column": "Target", "reference_column": "TWS_t"},
        "features": {
            "numeric_columns": "auto",
            "exclude": ["ID", "Target"],
            "deterministic_builder": True,
            "add_soil_tws_interactions": False,
            "imputation": "median",
            "scaling": "standard",
            "dtype": "float32",
        },
        "validation_masking": {"enabled": True, "column": "TWS_t"},
        "model": {"name": "ridge", "backend": "scikit_learn", "parameters": {"alpha": 1.0}},
        "evaluation": {"primary_metric": "rmse", "run_spatial_stress": False},
        "outputs": {
            "runs_dir": "../artifacts/runs",
            "registry": "../experiments/registry.csv",
            "overwrite_existing_run": False,
        },
    }
    experiment_path = config_dir / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment_config), encoding="utf-8")
    return experiment_path, train


def test_mask_aware_run_completes_and_reports_masked_visible_metrics(tmp_path) -> None:
    experiment_path, _ = _write_mask_aware_project(tmp_path)
    result = run_experiment(experiment_path)

    metrics = result.metrics
    assert np.isfinite(metrics["oof_rmse"])
    assert np.isfinite(metrics["bias"])
    assert metrics["masked_row_count"] + metrics["visible_row_count"] == metrics["n_oof_rows"]
    assert metrics["masked_row_count"] > 0
    assert metrics["visible_row_count"] > 0
    assert np.isfinite(metrics["persistence_rmse"])
    assert np.isfinite(metrics["masked_row_rmse"])
    assert np.isfinite(metrics["visible_row_rmse"])
    assert 0.0 < metrics["visible_persistence_coverage"] < 1.0

    oof = pd.read_csv(result.oof_predictions_path)
    test_predictions = pd.read_csv(result.test_predictions_path)
    assert np.isfinite(oof["prediction"]).all()
    assert np.isfinite(test_predictions["prediction"]).all()

    fold_metrics = pd.read_csv(result.run_dir / "fold_metrics.csv")
    for column in ("bias", "masked_rows", "visible_rows", "masked_rmse", "visible_rmse", "visible_persistence_coverage"):
        assert column in fold_metrics.columns
    assert (fold_metrics["masked_rows"] > 0).all()
    assert (fold_metrics["visible_rows"] > 0).all()

    assert result.metadata["frozen_split_manifest"]["status"] == "frozen"


def test_mask_aware_validation_actually_masks_the_estimators_input(tmp_path) -> None:
    """A masked row's absurd TWS_t must be imputed away; a visible row's must not."""

    masked_id = "20210601_-45_-120"  # 2021-06, cell 0, fold 0's 2nd validation month -- masked
    visible_id = "20210501_-15_-30"  # 2021-05, cell 1, fold 0's 1st validation month -- visible
    overrides = {masked_id: 99999.0, visible_id: 99999.0}
    experiment_path, train = _write_mask_aware_project(tmp_path, tws_overrides=overrides)

    # Confirm the fixture actually classifies these rows as intended before
    # trusting the rest of the test.
    frozen_assignments = pd.read_csv(
        tmp_path / "artifacts" / "splits" / "phase3_smoke_v1" / "validation_assignments.csv"
    )
    frozen_assignments = frozen_assignments.set_index("ID")
    assert bool(frozen_assignments.loc[masked_id, "simulated_tws_t_masked"]) is True
    assert bool(frozen_assignments.loc[visible_id, "simulated_tws_t_masked"]) is False

    result = run_experiment(experiment_path)
    oof = pd.read_csv(result.oof_predictions_path).set_index("ID")

    masked_prediction = float(oof.loc[masked_id, "prediction"])
    visible_prediction = float(oof.loc[visible_id, "prediction"])

    # Normal target values in this fixture are single/double digits (TWS_t is
    # ~10-13 plus small SPEI/soil terms). A leaked 99999 TWS_t would push a
    # ridge prediction into the thousands (its coefficient on TWS_t is
    # bounded away from zero because target is constructed to depend on it
    # directly); a properly masked-and-imputed one stays near the normal
    # range.
    assert abs(masked_prediction) < 1000.0, (
        f"Masked row's prediction ({masked_prediction}) suggests the absurd TWS_t leaked "
        "into the estimator instead of being masked before prediction"
    )
    assert abs(visible_prediction) > 1000.0, (
        f"Visible row's prediction ({visible_prediction}) stayed near the normal range even "
        "though its TWS_t was never masked -- the fixture is not actually sensitive to TWS_t, "
        "so the masked-row assertion above would not be a meaningful control"
    )


def test_mask_aware_requires_a_verified_frozen_split(tmp_path) -> None:
    """validation_masking.enabled without a frozen split must fail loudly, not silently no-op."""

    experiment_path, _ = _write_mask_aware_project(tmp_path)
    split_path = tmp_path / "configs" / "split.yaml"
    payload = yaml.safe_load(split_path.read_text(encoding="utf-8"))
    del payload["split"]["frozen_dir"]
    split_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    with pytest.raises(PermissionError, match="validation_masking"):
        run_experiment(experiment_path)
