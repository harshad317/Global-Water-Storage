"""PIPE-001/PIPE-002: end-to-end proof that the schema-role boundary holds --
both that a declared test-only column (the real ``TWS_t_masked``) never
reaches an actual trained model's feature matrix, ``feature_names.json``, or
a manually configured ``features.include`` list (PIPE-001), and that every
persisted artifact (OOF, test predictions, submissions, ensemble alignment)
always uses the canonical ``ID``/``Target`` names even when the raw source
files do not (PIPE-002). This closes the gap DATA-001 deliberately left open
(see STATE.md's Known blockers: DATA-001 taught the *inspector* to recognize
and exclude declared test-only metadata, but did not touch
``features.py``/``experiment.py``, which is what actually builds the
matrices a model trains on and the artifacts every downstream consumer
reads).

These fixtures are "official-shaped" in every asymmetry that matters for
these gaps: Train's real ID column is ``sample_id`` (Test/Sample use
``ID``); Train's real target column is lowercase ``target`` (Sample/Test use
``Target``); and the declared test-only column (``TWS_t_masked``) is only
ever present in Test -- all copied verbatim from ``docs/data_contract.md``.

PIPE-002 fixed ``experiment.py::_slice_metrics``'s previously hardcoded
``raw_rows["ID"]`` (which raised ``KeyError: 'ID'`` against Train's real
``sample_id`` column -- formerly an open STATE.md Known blocker, now resolved)
by threading the actual resolved raw id column through it instead. That fix
is what makes reproducing the ID asymmetry here possible; before it, this
module deliberately used a literal ``"ID"`` Train column so it stayed within
PIPE-001's narrower scope.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import yaml

from drought_forecast.audit import audit_run
from drought_forecast.ensemble import align_prediction_frames
from drought_forecast.experiment import run_experiment
from drought_forecast.schema import SchemaError
from drought_forecast.submission import build_submission, validate_submission


_CELLS = [(-45.0, -120.0), (-15.0, -30.0), (15.0, 30.0), (45.0, 120.0)]


def _write_official_shaped_project(
    tmp_path,
    *,
    declare_test_only: bool = True,
    extra_undeclared_test_column: bool = False,
    mirror_masked_into_train: bool = False,
    features_include=None,
    duplicate_train_id: bool = False,
):
    """Build a synthetic Train/Test/SampleSubmission triple, plus matching
    data/split/experiment configs, shaped like the real official files (see
    module docstring for exactly which asymmetries are reproduced).

    Returns ``(experiment_path, raw_dir)`` -- callers that need to locate the
    raw CSVs directly (e.g. ``SampleSubmission.csv``, to exercise
    ``build_submission``) use ``raw_dir`` instead of re-deriving it from
    ``experiment_path``.
    """

    config_dir = tmp_path / "configs"
    raw_dir = tmp_path / "data" / "raw"
    config_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)

    train_rows = []
    for month_index, period in enumerate(pd.period_range("2022-01", periods=8, freq="M")):
        for cell_index, (latitude, longitude) in enumerate(_CELLS):
            tws = 10.0 + 0.4 * month_index + 0.15 * cell_index
            spei_short = np.sin(month_index / 2.0) + 0.1 * cell_index
            spei_long = 0.2 * month_index - 0.05 * cell_index
            soil = 2.0 + 0.3 * spei_short + 0.02 * latitude
            target = tws + 0.6 * spei_short - 0.2 * spei_long + 0.1 * soil
            train_rows.append(
                {
                    "sample_id": "tr_%04d" % len(train_rows),
                    "time": period.to_timestamp().strftime("%Y-%m-%d"),
                    "lat": latitude,
                    "lon": longitude,
                    "TWS_t": tws,
                    "SOIL_MOISTURE_t": soil,
                    "SPEI_1": spei_short,
                    "SPEI_12": spei_long,
                    "target": target,
                }
            )
    train = pd.DataFrame(train_rows)
    if duplicate_train_id:
        # A genuine duplicate identifier (not just a duplicate row), using
        # the real raw id column name, proves ID-uniqueness rejection still
        # holds after the sample_id/ID naming-asymmetry fix above.
        train.loc[1, "sample_id"] = train.loc[0, "sample_id"]
    if mirror_masked_into_train:
        train["TWS_t_masked"] = False

    test_rows = []
    for cell_index, (latitude, longitude) in enumerate(_CELLS):
        spei_short = -0.4 + 0.1 * cell_index
        spei_long = 1.6 - 0.05 * cell_index
        test_rows.append(
            {
                "ID": "te_%04d" % cell_index,
                "time": "2022-09-01",
                "lat": latitude,
                "lon": longitude,
                "TWS_t": 13.2 + 0.15 * cell_index,
                "SOIL_MOISTURE_t": 2.0 + 0.3 * spei_short + 0.02 * latitude,
                "SPEI_1": spei_short,
                "SPEI_12": spei_long,
                "TWS_t_masked": bool(cell_index % 2),
            }
        )
    test = pd.DataFrame(test_rows)
    if extra_undeclared_test_column:
        test["MYSTERY_EXTRA"] = np.arange(len(test), dtype=float)
    sample = pd.DataFrame({"ID": test["ID"], "Target": np.zeros(len(test))})

    train.to_csv(raw_dir / "Train.csv", index=False)
    test.to_csv(raw_dir / "Test.csv", index=False)
    sample.to_csv(raw_dir / "SampleSubmission.csv", index=False)

    schema_section = {"id_column": "ID", "target_column": "Target", "baseline_column": "TWS_t"}
    if declare_test_only:
        schema_section["expected_test_only_columns"] = ["TWS_t_masked"]
    data_config = {
        # GATE-001 correction round 5, item 1: this fixture has no
        # human_gate/official-only paths at all -- "official-shaped" in its
        # module docstring refers only to the COLUMN naming asymmetries
        # (sample_id/target/TWS_t_masked) it reproduces, not to GATE-001
        # official-ness. It must now declare data_mode explicitly, since a
        # missing value fails run_experiment outright.
        "data_mode": "synthetic",
        "paths": {
            "train": "../data/raw/Train.csv",
            "test": "../data/raw/Test.csv",
            "labels": None,
            "sample_submission": "../data/raw/SampleSubmission.csv",
        },
        "schema": schema_section,
    }
    split_config = {
        "split": {
            "id": "official-shaped-expanding-v1",
            "strategy": "expanding_time",
            "n_splits": 2,
            "time_column": "auto",
            "id_column": "ID",
            "validation_steps": "auto",
            "minimum_train_steps": "auto",
            "gap_steps": 0,
        }
    }
    if features_include is not None:
        features_section = {"include": list(features_include)}
    else:
        features_section = {
            "numeric_columns": "auto",
            "exclude": ["ID", "Target"],
            "deterministic_builder": True,
        }
    experiment_config = {
        "experiment": {
            "name": "pipe-001-official-shaped",
            "hypothesis_id": "PIPE-001",
            "hypothesis": "expected_test_only_columns is excluded end to end, through a real run_experiment call.",
            "acceptance": "TWS_t_masked never appears in feature_names.json or the train/test feature matrices.",
            "seed": 2026,
            "max_runtime_minutes": 2,
        },
        "data_config": "data.yaml",
        "split_config": "split.yaml",
        "task": {
            "formulation": "residual",
            "target_column": "Target",
            "reference_column": "TWS_t",
        },
        "features": features_section,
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
    return experiment_path, raw_dir


def test_declared_test_only_column_never_reaches_a_real_experiment_run(tmp_path) -> None:
    """Item 6: the main success path. TWS_t_masked is declared safe, Test
    genuinely carries it (as the real file does), and the full
    ``run_experiment`` pipeline must complete while keeping it out of both
    feature matrices and feature_names.json -- while TWS_t (the base,
    non-masked column) is present, proving this is a precise exclusion, not
    an accidental drop of unrelated columns.
    """

    experiment_path, _raw_dir = _write_official_shaped_project(tmp_path)

    result = run_experiment(experiment_path)

    feature_names = json.loads((result.run_dir / "feature_names.json").read_text(encoding="utf-8"))
    assert "TWS_t_masked" not in feature_names
    assert "TWS_t" in feature_names

    oof = pd.read_csv(result.oof_predictions_path)
    test_predictions = pd.read_csv(result.test_predictions_path)
    assert len(oof) > 0
    assert len(test_predictions) == 4

    metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"


def test_undeclared_extra_test_column_is_still_rejected_end_to_end(tmp_path) -> None:
    """Item 5: declaring TWS_t_masked safe must not widen the allowlist to
    any other extra-in-test column. A second, undeclared column
    (MYSTERY_EXTRA) must still cause the full pipeline to fail -- proving the
    exclusion mechanism stays precise even when exercised through the real
    ``run_experiment`` entry point, not just the lower-level
    ``load_competition_data`` this was already regression-tested at.
    """

    experiment_path, _raw_dir = _write_official_shaped_project(
        tmp_path, extra_undeclared_test_column=True
    )

    with pytest.raises(SchemaError, match="MYSTERY_EXTRA"):
        run_experiment(experiment_path)


def test_features_include_cannot_opt_declared_test_only_column_back_in(tmp_path) -> None:
    """Item 3: a manually specified ``features.include`` must not be a side
    door around the exclusion. TWS_t_masked is mirrored into Train too here
    (so the pre-existing "column must be present in both raw files" presence
    check would otherwise let it through) specifically to isolate and
    exercise PIPE-001's new schema.feature_columns-based guard.
    """

    experiment_path, _raw_dir = _write_official_shaped_project(
        tmp_path,
        mirror_masked_into_train=True,
        features_include=["TWS_t", "SOIL_MOISTURE_t", "TWS_t_masked"],
    )

    with pytest.raises(ValueError, match="TWS_t_masked"):
        run_experiment(experiment_path)


def test_features_include_still_works_for_ordinary_declared_features(tmp_path) -> None:
    """Companion to the guard above: features.include must keep working
    normally for columns that are NOT excluded, so the new check is precise
    rather than accidentally blocking every configured feature list."""

    experiment_path, _raw_dir = _write_official_shaped_project(
        tmp_path,
        features_include=["TWS_t", "SOIL_MOISTURE_t"],
    )

    result = run_experiment(experiment_path)

    feature_names = json.loads((result.run_dir / "feature_names.json").read_text(encoding="utf-8"))
    assert feature_names == ["TWS_t", "SOIL_MOISTURE_t"]


def test_full_pipeline_separates_raw_and_canonical_roles_end_to_end(tmp_path) -> None:
    """Item 8 (PIPE-002): one full synthetic run -- using Train sample_id/
    target and Test ID/TWS_t_masked, the complete official naming asymmetry
    -- proves the raw/canonical role boundary holds through every downstream
    consumer, not just run_experiment itself.
    """

    experiment_path, raw_dir = _write_official_shaped_project(tmp_path)

    result = run_experiment(experiment_path)
    metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"

    feature_names = json.loads((result.run_dir / "feature_names.json").read_text(encoding="utf-8"))
    assert "TWS_t_masked" not in feature_names

    oof = pd.read_csv(result.oof_predictions_path)
    assert {"ID", "Target"}.issubset(oof.columns)
    assert "sample_id" not in oof.columns
    assert "target" not in oof.columns

    test_predictions = pd.read_csv(result.test_predictions_path)
    assert "ID" in test_predictions.columns

    audit = audit_run(result.run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors

    # Ensemble alignment: reusing this run's own OOF as two "members" is a
    # lightweight proof that alignment mechanics accept its canonical
    # ID/Target columns -- not a full build_ensemble integration test (that
    # machinery is already exercised separately in tests/test_ensemble.py).
    aligned = align_prediction_frames(
        [oof, oof.copy()],
        names=["member_a", "member_b"],
        id_column="ID",
        target_column="Target",
    )
    assert len(aligned.ids) == len(oof)
    assert set(aligned.ids) == set(oof["ID"])
    assert aligned.matrix.shape == (len(oof), 2)

    sample_submission = pd.read_csv(raw_dir / "SampleSubmission.csv")
    submission = build_submission(test_predictions, sample_submission)
    validated = validate_submission(submission, sample_submission)
    assert len(validated) == len(sample_submission)


def test_duplicate_train_ids_still_rejected_end_to_end(tmp_path) -> None:
    """Item 9: the sample_id/ID naming-asymmetry fix (item 7) must not loosen
    ID-uniqueness enforcement. A genuine duplicate Train ``sample_id`` must
    still cause the full pipeline to fail before any model is fit.
    """

    experiment_path, _raw_dir = _write_official_shaped_project(
        tmp_path, duplicate_train_id=True
    )

    with pytest.raises(SchemaError, match="duplicate"):
        run_experiment(experiment_path)
