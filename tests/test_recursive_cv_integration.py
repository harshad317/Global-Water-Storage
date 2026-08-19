"""BASE-005 Phases 2-3 integration: ``run_experiment`` with
``inference.mode: recursive`` end to end, against a tiny synthetic official
project (never real data) -- mirrors ``test_phase3_mask_aware_ridge.py``'s
pattern, extended with a MULTI-MONTH synthetic Test set so a genuine
recursive chain (depths 0-3) is actually exercised, not just a single
always-visible Test origin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from drought_forecast.audit import audit_run
from drought_forecast.availability import simulate_tws_t_availability_mask
from drought_forecast.data import generate_data_contract, sha256_file
from drought_forecast.experiment import run_experiment
from drought_forecast.schema import infer_schema
from drought_forecast.split_freeze import freeze_primary_split


CELLS = [(-45.0, -120.0), (-15.0, -30.0), (15.0, 30.0)]


def _make_id(timestamp, latitude, longitude):
    return f"{timestamp.strftime('%Y%m%d')}_{latitude:g}_{longitude:g}"


def _write_recursive_project(tmp_path, *, model_config, task_config, test_months=4, extra_inference=None):
    """8-month synthetic Train (2021-01..2021-08, 3 cells) + a MULTI-MONTH
    synthetic Test (2021-09.. for ``test_months`` months, same 3 cells).

    Test's own ``TWS_t_masked`` column is generated with the SAME official
    rule (``simulate_tws_t_availability_mask``) real ``Test.csv`` uses, so
    the fixture genuinely exercises chain depths 0..``test_months - 1``: the
    first Test month is always visible (immediately follows Train's last
    month with zero gap), every later month is masked for all 3 cells.
    """

    config_dir = tmp_path / "configs"
    raw_dir = tmp_path / "data" / "raw"
    docs_dir = tmp_path / "docs"
    config_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)

    rows = []
    for month_offset in range(8):
        timestamp = pd.Timestamp("2021-01-01") + pd.DateOffset(months=month_offset)
        for cell_index, (latitude, longitude) in enumerate(CELLS):
            tws = 10.0 + 0.4 * month_offset + 0.15 * cell_index
            spei_01 = np.sin(month_offset / 2.0) + 0.1 * cell_index
            spei_12 = 0.2 * month_offset - 0.05 * cell_index
            soil = 2.0 + 0.3 * spei_01 + 0.02 * latitude
            target = tws + 0.6 * spei_01 - 0.2 * spei_12 + 0.1 * soil
            rows.append(
                {
                    "ID": _make_id(timestamp, latitude, longitude),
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

    test_rows = []
    for month_offset in range(test_months):
        timestamp = pd.Timestamp("2021-09-01") + pd.DateOffset(months=month_offset)
        for cell_index, (latitude, longitude) in enumerate(CELLS):
            # Same generative process as Train (TWS_t continues climbing) --
            # only whether it's REVEALED depends on the masking rule below.
            true_tws = 10.0 + 0.4 * (8 + month_offset) + 0.15 * cell_index
            spei_01 = np.sin((8 + month_offset) / 2.0) + 0.1 * cell_index
            spei_12 = 0.2 * (8 + month_offset) - 0.05 * cell_index
            soil = 2.0 + 0.3 * spei_01 + 0.02 * latitude
            test_rows.append(
                {
                    "ID": _make_id(timestamp, latitude, longitude),
                    "time": timestamp.strftime("%Y-%m-%d"),
                    "lat": latitude,
                    "lon": longitude,
                    "TWS_t": true_tws,
                    "SPEI_01": spei_01,
                    "SPEI_12": spei_12,
                    "SOIL_MOISTURE_t": soil,
                }
            )
    test = pd.DataFrame(test_rows)
    schema = infer_schema(test, id_column="ID")
    masked = simulate_tws_t_availability_mask(test, schema=schema, id_column="ID")
    test["TWS_t_masked"] = masked.to_numpy()
    test.loc[test["TWS_t_masked"], "TWS_t"] = np.nan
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
        "reviewed_at": "2026-08-18",
        "contract_sha256": sha256_file(contract_path),
        "notes": "BASE-005 Phase 2-3 recursive-inference smoke test fixture.",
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
        "schema": {
            "id_column": "ID",
            "target_column": "Target",
            "baseline_column": "TWS_t",
            "expected_test_only_columns": ["TWS_t_masked"],
        },
        "immutability": {
            "raw_files_are_read_only": True,
            "allow_overwrite_raw": False,
            "verify_hash_before_each_run": True,
        },
        "human_gate": {
            "require_verified_contract": True,
            "verification_file": "../data/verification.yaml",
            "accepted_status": "verified",
        },
    }
    (config_dir / "data.yaml").write_text(yaml.safe_dump(data_config), encoding="utf-8")

    split_section = {
        "id": "base005_recursive_smoke_v1",
        "strategy": "expanding_time",
        "n_splits": 2,
        "time_column": "time",
        "id_column": "ID",
        "validation_steps": 2,
        "minimum_train_steps": 4,
        "gap_steps": 0,
        "frozen_dir": "../artifacts/splits/base005_recursive_smoke_v1",
    }
    (config_dir / "split.yaml").write_text(yaml.safe_dump({"split": split_section}), encoding="utf-8")
    freeze_primary_split(
        train_path=train_path,
        split_config_path=config_dir / "split.yaml",
        output_dir=tmp_path / "artifacts" / "splits" / "base005_recursive_smoke_v1",
        project_root=tmp_path,
    )

    inference_section = {"mode": "recursive", "expected_max_train_time": "2021-08"}
    inference_section.update(extra_inference or {})

    experiment_config = {
        "experiment": {
            "name": "base005-recursive-smoke",
            "hypothesis_id": "BASE-005",
            "hypothesis": "Causal recursive inference runs end to end via run_experiment.",
            "acceptance": "Finite predictions; chain-depth diagnostics; full-refit provenance.",
            "seed": 20260818,
            "max_runtime_minutes": 2,
        },
        "data_config": "data.yaml",
        "split_config": "split.yaml",
        "task": task_config,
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
        "inference": inference_section,
        "model": model_config,
        "evaluation": {"primary_metric": "rmse", "run_spatial_stress": False},
        "outputs": {
            "runs_dir": "../artifacts/runs",
            "registry": "../experiments/registry.csv",
            "overwrite_existing_run": False,
        },
    }
    experiment_path = config_dir / "experiment.yaml"
    experiment_path.write_text(yaml.safe_dump(experiment_config), encoding="utf-8")
    return experiment_path, train, test


def test_recursive_persistence_matches_hand_verifiable_chain(tmp_path):
    """Hypothesis A's real shape: model=persistence + direct mode means
    predicted Target = the rollout's own causal TWS_t exactly. Test's first
    month is visible (predicted = true TWS_t); every later month is masked
    and must equal the PRIOR month's own prediction for that cell (since
    persistence + direct never changes the value at all).
    """

    experiment_path, train, test = _write_recursive_project(
        tmp_path,
        model_config={"name": "persistence"},
        task_config={"formulation": "direct", "target_column": "Target", "reference_column": "TWS_t"},
        test_months=4,
    )
    result = run_experiment(experiment_path)

    test_predictions = pd.read_csv(result.test_predictions_path).set_index("ID")
    assert np.isfinite(test_predictions["prediction"]).all()
    assert set(test_predictions["chain_depth"]) == {0, 1, 2, 3}

    # Cell 0's true TWS_t sequence across Test's 4 months (see the fixture's
    # generative formula): month offsets 8..11.
    true_tws_by_month = [10.0 + 0.4 * (8 + i) + 0.15 * 0 for i in range(4)]
    ids = [_make_id(pd.Timestamp("2021-09-01") + pd.DateOffset(months=i), -45.0, -120.0) for i in range(4)]
    # Persistence + direct: prediction never changes downstream of the root.
    for row_id in ids:
        assert test_predictions.loc[row_id, "prediction"] == pytest.approx(true_tws_by_month[0])
    assert test_predictions.loc[ids[0], "chain_depth"] == 0
    assert test_predictions.loc[ids[3], "chain_depth"] == 3


def test_recursive_ridge_residual_end_to_end_and_audit_passes(tmp_path):
    experiment_path, train, test = _write_recursive_project(
        tmp_path,
        model_config={"name": "ridge", "backend": "scikit_learn", "parameters": {"alpha": 1.0}},
        task_config={"formulation": "residual", "target_column": "Target", "reference_column": "TWS_t"},
        test_months=4,
    )
    result = run_experiment(experiment_path)
    metrics = result.metrics

    assert np.isfinite(metrics["oof_rmse"])
    assert metrics["test_chain_depth_counts"]  # non-empty
    assert len(metrics["oof_chain_depth_table"]) > 0
    # This tiny fixture's frozen OOF validation windows only reach chain
    # depths 0-1 (validation_steps=2), so the real TEST_CHAIN_DEPTH_COUNTS
    # (which needs depths 0-6) cannot be fully weighted here --
    # test_depth_weighted_rmse correctly returns None in that case (see its
    # own dedicated unit tests in test_recursive_rollout.py for the
    # arithmetic). What matters here is that run_experiment's metric is
    # EXACTLY what recomputing it from the persisted oof_chain_depth_table
    # gives -- i.e. the wiring, not this fixture's specific depth coverage.
    from drought_forecast.recursive import TEST_CHAIN_DEPTH_COUNTS
    from drought_forecast.recursive import test_depth_weighted_rmse as _compute_weighted

    recomputed = _compute_weighted(
        pd.DataFrame(metrics["oof_chain_depth_table"]), TEST_CHAIN_DEPTH_COUNTS
    )
    assert metrics["test_depth_weighted_oof_rmse"] == recomputed
    assert recomputed is None  # documents WHY, rather than silently passing either way

    oof = pd.read_csv(result.oof_predictions_path)
    test_predictions = pd.read_csv(result.test_predictions_path)
    for column in ("chain_depth", "tws_source"):
        assert column in oof.columns
        assert column in test_predictions.columns
    assert np.isfinite(oof["prediction"]).all()
    assert np.isfinite(test_predictions["prediction"]).all()
    assert set(test_predictions["ID"]) == set(test["ID"])
    assert len(test_predictions) == len(test)

    fold_metrics = pd.read_csv(result.run_dir / "fold_metrics.csv")
    for column in ("masked_rows", "visible_rows", "masked_rmse", "visible_rmse", "max_chain_depth"):
        assert column in fold_metrics.columns

    full_fit_path = result.run_dir / "full_fit_provenance.json"
    assert full_fit_path.is_file()
    import json

    full_fit_provenance = json.loads(full_fit_path.read_text(encoding="utf-8"))
    assert full_fit_provenance["train_rows"] == len(train)
    assert full_fit_provenance["train_max_timestamp"] == "2021-08-01"
    # BASE-005 reconciliation (Phase 3): the unified schema's remaining
    # required keys, cross-checked here against known values from this
    # fixture's own task_config/inference.mode rather than merely asserting
    # presence -- this is what would have caught the producer/auditor key
    # mismatch (audit.py's full_fit_provenance_valid gate) before it reached
    # the device.
    assert full_fit_provenance["mode"] == "residual"
    assert full_fit_provenance["recursive_mode"] is True
    assert full_fit_provenance["prediction_source"] == "full_refit_recursive_rollout"
    assert (result.run_dir / "models" / "full_fit.joblib").is_file()

    assert result.metadata["inference_mode"] == "recursive"
    assert result.metadata["full_fit_provenance"]["train_rows"] == len(train)

    audit = audit_run(result.run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors


def test_recursive_full_refit_uses_every_train_row(tmp_path):
    """Mission-required test: final fitting receives every Train row, not a
    fold-specific subset or an average of stale fold models.
    """

    experiment_path, train, _ = _write_recursive_project(
        tmp_path,
        model_config={"name": "ridge", "backend": "scikit_learn", "parameters": {"alpha": 1.0}},
        task_config={"formulation": "residual", "target_column": "Target", "reference_column": "TWS_t"},
        test_months=2,
    )
    result = run_experiment(experiment_path)
    assert result.metadata["full_fit_provenance"]["train_rows"] == len(train)
    # The full-refit model is a DISTINCT, separately-saved artifact from the
    # per-fold models -- never one of them, never an average.
    fold_paths = {p for p in (result.run_dir / "models").glob("fold_*.joblib")}
    full_fit_path = result.run_dir / "models" / "full_fit.joblib"
    assert full_fit_path not in fold_paths
    assert full_fit_path.is_file()


def test_recursive_full_refit_rejects_train_not_matching_expected_max_train_time(tmp_path):
    """BASE-005 reconciliation (Phase 2): ported from the superseded
    ``rollout.py`` alternate implementation's
    ``tests/test_full_fit.py::test_final_fit_rejects_train_not_ending_in_2015_08``,
    which hardcoded the real competition's "2015-08" cutoff directly into
    the assertion. That test exercised a DIRECT-formulation experiment and a
    full-data-refit mechanism this pipeline intentionally never added to
    direct/non-recursive runs (the mission's Phase 3 explicit instruction:
    "non-recursive runs must retain existing behavior" -- direct-mode Test
    predictions stay fold-averaged, see ``_run_cv``). The underlying
    invariant -- a full refit must reject Train data that does not reach the
    run's own configured cutoff month, rather than silently fitting on
    whatever happens to be present -- already exists in
    ``run_recursive_cv`` (``recursive.py``'s ``expected_max_train_time``
    check) but had no dedicated negative test. This test closes that gap,
    config-driven rather than hardcoded, so it is meaningful for this
    fixture's synthetic 2021 date range as well as the real 2015-08
    competition cutoff.
    """

    experiment_path, _, _ = _write_recursive_project(
        tmp_path,
        model_config={"name": "persistence"},
        task_config={"formulation": "direct", "target_column": "Target", "reference_column": "TWS_t"},
        test_months=2,
        # The fixture's Train always ends 2021-08 (8 months from 2021-01);
        # deliberately configuring a different expected cutoff must make the
        # full refit reject it rather than silently proceeding.
        extra_inference={"expected_max_train_time": "2021-07"},
    )
    with pytest.raises(AssertionError, match="2021-07"):
        run_experiment(experiment_path)


def test_recursive_requires_mask_aware_validation(tmp_path):
    experiment_path, _, _ = _write_recursive_project(
        tmp_path,
        model_config={"name": "persistence"},
        task_config={"formulation": "direct", "target_column": "Target", "reference_column": "TWS_t"},
        test_months=2,
    )
    payload = yaml.safe_load(experiment_path.read_text(encoding="utf-8"))
    payload["validation_masking"]["enabled"] = False
    experiment_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(PermissionError, match="recursive"):
        run_experiment(experiment_path)


def test_recursive_requires_test_masked_column(tmp_path):
    experiment_path, _, _ = _write_recursive_project(
        tmp_path,
        model_config={"name": "persistence"},
        task_config={"formulation": "direct", "target_column": "Target", "reference_column": "TWS_t"},
        test_months=2,
        extra_inference={"test_masked_column": "does_not_exist"},
    )
    with pytest.raises(KeyError, match="does_not_exist"):
        run_experiment(experiment_path)


def test_recursive_lightgbm_full_refit_uses_median_best_iteration_without_early_stopping(tmp_path):
    """Phase 3: when the fold estimator is LightGBM fit with early stopping,
    the full refit must fix ``n_estimators`` to the MEDIAN of the folds'
    ``best_iteration_`` values and refit WITHOUT early stopping (no eval_set
    at all) -- never Test-based, never a fold's own value carried over
    as-is.
    """

    pytest.importorskip("lightgbm")
    experiment_path, train, _ = _write_recursive_project(
        tmp_path,
        model_config={
            "name": "lightgbm",
            "parameters": {
                "n_estimators": 50,
                "learning_rate": 0.3,
                "num_leaves": 7,
                "min_child_samples": 1,
                "min_data_in_bin": 1,
                "n_jobs": 1,
                "verbosity": -1,
            },
            "fit_params": {"early_stopping_rounds": 3},
        },
        task_config={"formulation": "residual", "target_column": "Target", "reference_column": "TWS_t"},
        test_months=2,
    )
    result = run_experiment(experiment_path)
    provenance = result.metadata["full_fit_provenance"]

    assert provenance["fold_best_iterations"], "fold fits should have recorded a best_iteration_"
    assert "median_best_iteration" in provenance
    assert provenance["median_best_iteration"] == int(np.median(provenance["fold_best_iterations"]))

    import joblib

    full_model = joblib.load(result.run_dir / "models" / "full_fit.joblib")
    booster = getattr(full_model, "estimator_", full_model)
    assert booster.n_estimators == provenance["median_best_iteration"]
    # The full refit must never itself have early-stopped -- it was fit with
    # no eval_set, so best_iteration_ is unset (None/0), unlike the fold
    # models above which DO have one.
    assert not getattr(booster, "best_iteration_", None)
    assert provenance["train_rows"] == len(train)
