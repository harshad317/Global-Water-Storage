"""VAL-001: an official run whose split declares a frozen artifact must use
it, and must reject a tampered/stale/provisional/missing one -- but an
official run whose split does NOT mention a frozen artifact (every existing
GATE-001 fixture, and any other config that never opts in) must be completely
unaffected, and so must every synthetic config regardless of what its split
config says.

This intentionally builds its own small fixture (distinct from
``test_gate001_immutability.py``'s ``_write_signed_project``) because
freezing requires an EXPLICIT ``time`` column
(``drought_forecast.split_freeze.geometry_from_split_config`` refuses
``"auto"``), whereas the existing GATE-001 fixture relies on composite-ID
decomposition and deliberately stays untouched -- see
``drought_forecast.experiment.enforce_frozen_split``'s docstring for why
that fixture must never be required to opt into this gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml

from drought_forecast.data import generate_data_contract, sha256_file
from drought_forecast.experiment import run_experiment
from drought_forecast.split_freeze import freeze_primary_split


def _write_official_project_with_explicit_time(tmp_path, *, declare_frozen_dir: bool, data_mode="official"):
    config_dir = tmp_path / "configs"
    raw_dir = tmp_path / "data" / "raw"
    docs_dir = tmp_path / "docs"
    config_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)

    cells = [(-45.0, -120.0), (-15.0, -30.0), (15.0, 30.0)]
    rows = []
    for month_offset in range(8):  # 4 train + 2 + 2 validation months, 2 folds
        timestamp = pd.Timestamp("2021-01-01") + pd.DateOffset(months=month_offset)
        for cell_index, (latitude, longitude) in enumerate(cells):
            tws = 10.0 + 0.4 * month_offset + 0.15 * cell_index
            spei_01 = np.sin(month_offset / 2.0) + 0.1 * cell_index
            spei_12 = 0.2 * month_offset - 0.05 * cell_index
            soil = 2.0 + 0.3 * spei_01 + 0.02 * latitude
            target = tws + 0.6 * spei_01 - 0.2 * spei_12 + 0.1 * soil
            rows.append(
                {
                    "ID": f"{timestamp.strftime('%Y%m%d')}_{latitude:g}_{longitude:g}",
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
                "ID": f"{test_timestamp.strftime('%Y%m%d')}_{latitude:g}_{longitude:g}",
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
        "notes": "VAL-001 frozen-split-gate test fixture.",
    }
    (tmp_path / "data" / "verification.yaml").write_text(yaml.safe_dump(verification), encoding="utf-8")

    data_config = {
        "data_mode": data_mode,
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
        "id": "val001_gate_test_v1",
        "strategy": "expanding_time",
        "n_splits": 2,
        "time_column": "time",
        "id_column": "ID",
        "validation_steps": 2,
        "minimum_train_steps": 4,
        "gap_steps": 0,
    }
    if declare_frozen_dir:
        split_section["frozen_dir"] = "../artifacts/splits/val001_gate_test_v1"
    (config_dir / "split.yaml").write_text(yaml.safe_dump({"split": split_section}), encoding="utf-8")

    if declare_frozen_dir:
        freeze_primary_split(
            train_path=train_path,
            split_config_path=config_dir / "split.yaml",
            output_dir=tmp_path / "artifacts" / "splits" / "val001_gate_test_v1",
            project_root=tmp_path,
        )

    experiment_config = {
        "experiment": {
            "name": "val001-gate-test",
            "hypothesis_id": "VAL-001",
            "hypothesis": "An official run honors a frozen split when declared.",
            "acceptance": "Run succeeds iff the frozen split verifies clean.",
            "seed": 1234,
            "max_runtime_minutes": 2,
        },
        "data_config": "data.yaml",
        "split_config": "split.yaml",
        "task": {"formulation": "residual", "target_column": "Target", "reference_column": "TWS_t"},
        "features": {"numeric_columns": "auto", "exclude": ["ID", "Target"], "deterministic_builder": True},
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
    return experiment_path, tmp_path


def test_official_run_succeeds_and_records_manifest_when_frozen_split_is_clean(tmp_path) -> None:
    experiment_path, root = _write_official_project_with_explicit_time(tmp_path, declare_frozen_dir=True)
    result = run_experiment(experiment_path)
    assert result.metadata["frozen_split_manifest"]
    assert result.metadata["frozen_split_manifest"]["status"] == "frozen"
    assert result.metadata["frozen_split_manifest"]["split"]["split_id"] == "val001_gate_test_v1"


def test_official_run_is_blocked_by_a_tampered_frozen_split_before_any_artifact_exists(tmp_path) -> None:
    experiment_path, root = _write_official_project_with_explicit_time(tmp_path, declare_frozen_dir=True)
    frozen_dir = root / "artifacts" / "splits" / "val001_gate_test_v1"
    assignments_path = frozen_dir / "validation_assignments.csv"
    assignments = pd.read_csv(assignments_path)
    flip_at = assignments.index[0]
    assignments.loc[flip_at, "simulated_tws_t_masked"] = not bool(
        assignments.loc[flip_at, "simulated_tws_t_masked"]
    )
    assignments.to_csv(assignments_path, index=False)

    runs_dir = root / "artifacts" / "runs"
    with pytest.raises(PermissionError, match="VAL-001"):
        run_experiment(experiment_path)
    assert not runs_dir.exists() or not any(runs_dir.iterdir())


def test_official_run_without_frozen_dir_is_unaffected_by_this_gate(tmp_path) -> None:
    """An official config that never mentions frozen_dir must behave exactly
    as it did before VAL-001's gate existed -- proving the gate is opt-in."""

    experiment_path, root = _write_official_project_with_explicit_time(tmp_path, declare_frozen_dir=False)
    result = run_experiment(experiment_path)
    assert result.metadata["frozen_split_manifest"] == {}


def test_synthetic_run_is_unaffected_even_with_a_broken_frozen_dir_reference(tmp_path) -> None:
    """A synthetic config is exempt from this gate no matter what its split
    section says -- mirrors enforce_source_immutability's own synthetic
    short-circuit exactly."""

    experiment_path, root = _write_official_project_with_explicit_time(
        tmp_path, declare_frozen_dir=False, data_mode="synthetic"
    )
    split_path = root / "configs" / "split.yaml"
    payload = yaml.safe_load(split_path.read_text(encoding="utf-8"))
    payload["split"]["frozen_dir"] = "../artifacts/splits/does_not_exist_at_all"
    split_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    result = run_experiment(experiment_path)
    assert result.metadata["frozen_split_manifest"] == {}
