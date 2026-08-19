from __future__ import annotations

import hashlib
import json

import pandas as pd
import yaml

from drought_forecast.audit import audit_run, write_audit_report
from drought_forecast.data import generate_data_contract, sha256_file
from drought_forecast.recursive import chain_depth_metrics_table
from drought_forecast.splits import split_signature


def _write_valid_run(
    tmp_path,
    *,
    sample_submission_ids=("t",),
    raw_id_column="ID",
    raw_target_column="Target",
    inference_mode=None,
    write_full_fit_provenance=True,
    write_chain_depth_diagnostics=True,
    write_test_chain_depth_counts=True,
    full_fit_model_exists=True,
):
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
    # FINAL BASE-005 reconciliation, item 6: a recursive run's
    # oof_predictions.csv/test_predictions.csv must carry their own
    # chain_depth/tws_source columns. These two OOF rows' truth/prediction/
    # chain_depth values ([2.0, 4.0] / [1.0, 5.0] / [0, 1]) are reused below,
    # unmodified, as the direct input to the SAME chain_depth_metrics_table
    # function the producer itself uses, so this fixture's
    # chain_depth_metrics.csv is always a genuine (not hand-typed/decoy)
    # recomputation match -- item 7's cross-check is exercised honestly by
    # every test that uses this fixture, not merely tolerated by coincidence.
    oof_data = {
        "ID": ["b", "c"],
        "Target": [2.0, 4.0],
        "prediction": [1.0, 5.0],
        "fold": [0, 1],
    }
    test_data = {"ID": ["t"], "prediction": [3.0]}
    if inference_mode == "recursive":
        oof_data["chain_depth"] = [0, 1]
        oof_data["tws_source"] = ["visible", "recursive"]
        # metrics["test_chain_depth_counts"] below (when written) is {"0": 1}
        # -- this single Test row's own chain_depth must agree, so item 8's
        # recompute-and-compare passes honestly for the positive-control
        # tests and is deliberately broken only by tests that mutate
        # metrics.json afterward.
        test_data["chain_depth"] = [0]
        test_data["tws_source"] = ["recursive"]
    oof = pd.DataFrame(oof_data)
    oof.to_csv(run_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(test_data).to_csv(run_dir / "test_predictions.csv", index=False)
    # FINAL BASE-005 reconciliation, item 10: fold_metrics.csv must carry all
    # nine columns both _run_cv and run_recursive_cv unconditionally write.
    pd.DataFrame(
        {
            "fold": [0, 1],
            "train_rows": [3, 2],
            "validation_rows": [1, 1],
            "rmse": [1.0, 1.0],
            "bias": [0.0, 0.0],
            "persistence_rmse": [1.5, 1.5],
            "improvement": [0.1, 0.1],
            "train_target_q05": [1.0, 1.0],
            "train_target_q95": [4.0, 4.0],
        }
    ).to_csv(run_dir / "fold_metrics.csv", index=False)
    # SampleSubmission.csv lives alongside data/raw, resolved relative to
    # data_config_path -- see audit.py's _resolve_config_relative_path. By
    # default its ID set/count exactly matches test_predictions.csv above
    # (["t"]); tests that want a mismatch pass a different
    # sample_submission_ids to isolate exactly one problem at a time.
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"ID": list(sample_submission_ids), "Target": [0.0] * len(sample_submission_ids)}
    ).to_csv(data_dir / "SampleSubmission.csv", index=False)
    # GATE-001 round 4, item 1: audit_run's project_root (tmp_path in every
    # test below) must have a real, readable configs/data.yaml -- a missing
    # one now fails the audit outright rather than being silently treated as
    # non-official.
    # GATE-001 round 5, item 1: data_mode is now the ONE explicit signal for
    # official-vs-synthetic, and a missing/invalid value fails the audit
    # outright -- so this trusted policy must declare "synthetic" explicitly
    # (never inferred from the empty paths mapping below), keeping every
    # test below at its original, pre-round-5 outcome.
    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "data.yaml").write_text(
        yaml.safe_dump({"data_mode": "synthetic", "paths": {}}), encoding="utf-8"
    )
    resolved = {
        "experiment_config": {"task": {"target_column": raw_target_column}},
        "data_config": {
            "schema": {"id_column": raw_id_column},
            "paths": {"sample_submission": "../data/raw/SampleSubmission.csv"},
        },
        "data_config_path": str(tmp_path / "configs" / "data.yaml"),
    }
    if inference_mode == "recursive":
        # FINAL BASE-005 reconciliation, item 1: is_recursive_run now
        # requires resolved_config.yaml's experiment_config.inference.mode to
        # AGREE with metadata.json's inference_mode, not merely trust
        # metadata.json alone -- so this fixture's two recursive-run signals
        # must be declared consistently for the positive-control tests, the
        # same way a real recursive experiment run's persisted config would.
        resolved["experiment_config"]["inference"] = {"mode": "recursive"}
    (run_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(resolved), encoding="utf-8"
    )
    # GATE-001 item 2: audit_run recomputes resolved_config.yaml's hash from
    # the file it actually reads and compares it against metadata.json's
    # config_hash -- computed here the same way, from the SAME resolved dict
    # just persisted, so this hand-rolled fixture (unlike a real run_experiment
    # run) stays internally consistent with that new, required check.
    config_hash = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    metrics = {"oof_rmse": 1.0}
    metadata = {
        "status": "completed",
        "split_hash": split_signature(assignments),
        "source_hashes": {},
        "config_hash": config_hash,
    }
    # BASE-005 reconciliation (Phase 3): opt-in recursive-run evidence, so
    # the SAME hand-rolled fixture this file already uses for every other
    # audit check can also exercise the new inference_mode=recursive
    # fail-closed gates (full_fit_provenance_valid / chain_depth_diagnostics_valid
    # / test_chain_depth_counts_present) -- every existing call site above
    # leaves inference_mode=None, so none of the checks below run for them
    # and their original, pre-reconciliation behavior is unchanged.
    if inference_mode is not None:
        metadata["inference_mode"] = inference_mode
        if write_test_chain_depth_counts:
            # Must sum to exactly test_predictions.csv's row count (1, the
            # single "t" row written above) -- audit.py cross-checks this.
            metrics["test_chain_depth_counts"] = {"0": 1}
        if write_full_fit_provenance:
            full_fit_model_path = run_dir / "models" / "full_fit.joblib"
            if full_fit_model_exists:
                full_fit_model_path.parent.mkdir(parents=True, exist_ok=True)
                full_fit_model_path.write_bytes(b"fake-model-bytes")
            # fold_model_paths must be non-empty and every entry must exist
            # on disk -- one fake model file per fold_metrics.csv row (2).
            fold_model_paths = []
            for fold_index in range(2):
                fold_model_path = run_dir / "models" / f"fold_{fold_index:02d}.joblib"
                fold_model_path.parent.mkdir(parents=True, exist_ok=True)
                fold_model_path.write_bytes(b"fake-fold-model-bytes")
                fold_model_paths.append(str(fold_model_path))
            # This fixture declares data_mode=synthetic (below), so the
            # independent train_rows/train_max_timestamp re-derivation
            # against a trusted Train.csv is exempt (official-only check) --
            # these two values only need to be individually sane here, not
            # traceable to a real file.
            full_fit_provenance = {
                "mode": "residual",
                "recursive_mode": True,
                "train_rows": 8,
                "train_max_timestamp": "2021-08-01",
                "prediction_source": "full_refit_recursive_rollout",
                "fold_model_paths": fold_model_paths,
                "fold_best_iterations": [42, 57],
                "full_fit_model_path": str(full_fit_model_path),
            }
            (run_dir / "full_fit_provenance.json").write_text(
                json.dumps(full_fit_provenance), encoding="utf-8"
            )
            # FINAL BASE-005 reconciliation, item 4: metadata.json embeds its
            # own copy of full_fit_provenance, identical to the standalone
            # file at write time by construction -- exactly like
            # experiment.py writes both from the same in-memory dict. Kept
            # as a plain dict (not re-parsed from the JSON string) so this
            # stays byte-for-byte the same object graph as what was written
            # to disk.
            metadata["full_fit_provenance"] = full_fit_provenance
        if write_chain_depth_diagnostics:
            # Recomputed via the SAME chain_depth_metrics_table function the
            # producer (and audit.py's item-7 cross-check) uses, from the
            # exact truth/prediction/chain_depth values this fixture wrote
            # into oof_predictions.csv above ([2.0, 4.0] / [1.0, 5.0] /
            # [0, 1]) -- guarantees a genuine, non-coincidental match rather
            # than a hand-typed table that happens to look plausible.
            chain_depth_metrics_table(
                [2.0, 4.0], [1.0, 5.0], pd.Series([0, 1])
            ).to_csv(run_dir / "chain_depth_metrics.csv", index=False)
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (run_dir / "feature_names.json").write_text(
        json.dumps(["TWS_t", "SPEI_01"]), encoding="utf-8"
    )
    (run_dir / "report.md").write_text("# Run report\n", encoding="utf-8")
    return run_dir


def test_audit_accepts_consistent_run(tmp_path):
    run_dir = _write_valid_run(tmp_path)
    audit = audit_run(run_dir, project_root=tmp_path)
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
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["oof_rmse_reproduces"]
    assert not audit.checks["target_excluded_from_features"]


def test_audit_rejects_missing_artifacts(tmp_path):
    audit = audit_run(tmp_path / "missing", project_root=tmp_path)
    assert not audit.passed
    assert "Missing run directory" in audit.errors[0]


def test_audit_rejects_unknown_test_prediction_id(tmp_path):
    """Item 3 (PIPE-002 continuation): an ID in test_predictions.csv that
    SampleSubmission.csv does not have must fail the audit, even though
    every other check would otherwise pass."""
    run_dir = _write_valid_run(tmp_path)
    pd.DataFrame({"ID": ["t", "unknown_extra"], "prediction": [3.0, 9.0]}).to_csv(
        run_dir / "test_predictions.csv", index=False
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["test_predictions_match_sample_submission"]
    assert "unknown_extra" in audit.errors[-1]


def test_audit_rejects_test_predictions_missing_a_required_id(tmp_path):
    """Item 3: SampleSubmission.csv having an ID that test_predictions.csv
    never predicts must fail the audit."""
    run_dir = _write_valid_run(tmp_path, sample_submission_ids=("t", "also_required"))
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["test_predictions_match_sample_submission"]
    assert "also_required" in audit.errors[-1]


def test_audit_rejects_duplicate_test_prediction_id(tmp_path):
    """Item 3: a duplicate ID in test_predictions.csv must fail the audit."""
    run_dir = _write_valid_run(tmp_path)
    pd.DataFrame({"ID": ["t", "t"], "prediction": [3.0, 3.1]}).to_csv(
        run_dir / "test_predictions.csv", index=False
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["prediction_ids_unique"]
    assert not audit.checks["test_predictions_match_sample_submission"]


def test_audit_rejects_null_test_prediction_id(tmp_path):
    """Item 3: a missing/null ID value in test_predictions.csv must fail the
    audit."""
    run_dir = _write_valid_run(tmp_path)
    pd.DataFrame({"ID": [None], "prediction": [3.0]}).to_csv(
        run_dir / "test_predictions.csv", index=False
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["prediction_ids_unique"]
    assert not audit.checks["test_predictions_match_sample_submission"]


def test_audit_passes_when_raw_config_names_differ_from_canonical_artifacts(tmp_path):
    """Item 2 (PIPE-002 continuation): audit_run must require canonical
    ID/Target in persisted artifacts regardless of what the raw config's
    schema.id_column/task.target_column say -- those describe the RAW source
    file's own column names (e.g. real Train's sample_id/target), not the
    persisted-artifact contract, which is always canonical per D-013. Before
    this fix, audit_run derived its expected column names from the config
    and would have wrongly demanded literal sample_id/target columns here.

    The raw naming difference is baked into the fixture from the start
    (rather than edited into resolved_config.yaml afterward, as this test
    previously did) so this stays a clean test of raw-vs-canonical naming
    tolerance and does not also exercise config_hash_matches (GATE-001 item
    2, tested separately below), which now legitimately fails on ANY
    post-hoc edit to resolved_config.yaml -- this one included.
    """
    run_dir = _write_valid_run(tmp_path, raw_id_column="sample_id", raw_target_column="target")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors


def test_audit_rejects_config_hash_mismatch(tmp_path):
    """GATE-001 item 2: if resolved_config.yaml is edited after the run
    completed, audit_run must recompute its hash from the file it actually
    reads and disagree with metadata.json's recorded config_hash -- even for
    an edit unrelated to human_gate or source paths, since every field of
    the persisted config participates in the hash.
    """
    run_dir = _write_valid_run(tmp_path)
    resolved_path = run_dir / "resolved_config.yaml"
    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    resolved["data_config"]["schema"]["id_column"] = "sample_id"
    resolved_path.write_text(yaml.safe_dump(resolved), encoding="utf-8")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["config_hash_matches"]
    assert any("config_hash" in error for error in audit.errors)


# ---------------------------------------------------------------------------
# BASE-005 reconciliation (Phase 3): audit.py must fail closed on missing
# recursive-run evidence, gated exclusively on metadata.json's own
# inference_mode -- and must retain its EXACT prior (permissive) behavior
# for every non-recursive run, which never sets that key at all.
# ---------------------------------------------------------------------------


def test_audit_accepts_non_recursive_run_missing_all_recursive_evidence(tmp_path):
    """A plain run (inference_mode absent, exactly like every run this
    pipeline produced before BASE-005) must keep passing even though it has
    none of full_fit_provenance.json, chain_depth_metrics.csv, or
    metrics.json's test_chain_depth_counts -- "non-recursive runs must
    retain existing behavior" (the mission's explicit Phase 3 instruction).
    """
    run_dir = _write_valid_run(tmp_path, inference_mode=None)
    audit = audit_run(run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
    assert audit.checks["full_fit_provenance_valid"]
    assert audit.checks["chain_depth_diagnostics_valid"]
    assert audit.checks["test_chain_depth_counts_present"]


def test_audit_accepts_recursive_run_with_complete_evidence(tmp_path):
    """The positive control for the three tests below: a recursive run with
    every piece of evidence present must pass, and each new check must
    explicitly report True (not merely "overall passed")."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    audit = audit_run(run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
    assert audit.checks["full_fit_provenance_valid"] is True
    assert audit.checks["chain_depth_diagnostics_valid"] is True
    assert audit.checks["test_chain_depth_counts_present"] is True


def test_audit_rejects_recursive_run_missing_full_fit_provenance(tmp_path):
    """Reproduces the mission's confirmed problem #4: before this
    reconciliation, an ABSENT full_fit_provenance.json always passed
    trivially, even for a recursive run. Must now fail closed."""
    run_dir = _write_valid_run(
        tmp_path, inference_mode="recursive", write_full_fit_provenance=False
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("full_fit_provenance" in error for error in audit.errors)


def test_audit_rejects_recursive_run_whose_full_fit_model_is_missing(tmp_path):
    """Schema-valid full_fit_provenance.json naming a full-fit model that no
    longer exists on disk is not real evidence of a completed full refit
    (the mission's "or point to a missing model" clause)."""
    run_dir = _write_valid_run(
        tmp_path, inference_mode="recursive", full_fit_model_exists=False
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("full_fit_model_path" in error for error in audit.errors)


def test_audit_rejects_recursive_run_missing_chain_depth_diagnostics(tmp_path):
    """Reproduces the mission's confirmed problem #4 for the second piece of
    evidence: before this reconciliation, neither chain-depth CSV existing
    always passed trivially, even for a recursive run."""
    run_dir = _write_valid_run(
        tmp_path, inference_mode="recursive", write_chain_depth_diagnostics=False
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["chain_depth_diagnostics_valid"]
    assert any("chain_depth_metrics.csv" in error for error in audit.errors)


def test_audit_rejects_recursive_run_missing_test_chain_depth_counts(tmp_path):
    """metrics.json must carry non-empty Test chain-depth counts for a
    recursive run -- their absence means the run's own metrics were
    hand-edited or truncated after the fact."""
    run_dir = _write_valid_run(
        tmp_path, inference_mode="recursive", write_test_chain_depth_counts=False
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["test_chain_depth_counts_present"]
    assert any("test_chain_depth_counts" in error for error in audit.errors)


# ---------------------------------------------------------------------------
# BASE-005 v1->v2 migration follow-up: audit.py must independently reject
# each of the 7 specific tampering/corruption scenarios below, one at a
# time, starting from the SAME known-good baseline
# (test_audit_accepts_recursive_run_with_complete_evidence's fixture) so
# each test isolates exactly one broken piece of evidence. Presence-only
# checks (the key exists) are not enough -- these prove the VALUE, not just
# the key, is validated.
# ---------------------------------------------------------------------------


def _mutate_full_fit_provenance(run_dir, **overrides):
    path = run_dir / "full_fit_provenance.json"
    provenance = json.loads(path.read_text(encoding="utf-8"))
    provenance.update(overrides)
    path.write_text(json.dumps(provenance), encoding="utf-8")


def _delete_full_fit_provenance_key(run_dir, key):
    path = run_dir / "full_fit_provenance.json"
    provenance = json.loads(path.read_text(encoding="utf-8"))
    del provenance[key]
    path.write_text(json.dumps(provenance), encoding="utf-8")


def _mutate_full_fit_provenance_and_metadata_copy(run_dir, **overrides):
    """Like _mutate_full_fit_provenance, but ALSO applies the same overrides
    to metadata.json's embedded full_fit_provenance copy, keeping the two in
    agreement. Every OTHER mutation test in this file deliberately edits the
    standalone file ONLY, relying on an earlier full_fit_provenance_valid
    sub-check to fail first and short-circuit before the item-4
    embedded-vs-file agreement check is ever reached (see the module
    docstring note above each such test). This helper is for the opposite
    case: tests that need the run to otherwise stay fully VALID after the
    override (e.g. proving a legitimate non-LightGBM recursive run with an
    empty fold_best_iterations list still passes)."""
    _mutate_full_fit_provenance(run_dir, **overrides)
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["full_fit_provenance"].update(overrides)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")


def test_audit_rejects_recursive_run_missing_fold_model_paths_key(tmp_path):
    """fold_model_paths is required EVIDENCE, not merely a nice-to-have --
    its outright absence (as opposed to an empty list) must fail closed."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    _delete_full_fit_provenance_key(run_dir, "fold_model_paths")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("fold_model_paths" in error for error in audit.errors)


def test_audit_rejects_recursive_run_missing_fold_best_iterations_key(tmp_path):
    """fold_best_iterations is required EVIDENCE (the key), even though its
    LIST may legitimately be empty for a non-LightGBM model family -- only
    the key's outright absence must fail closed."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    _delete_full_fit_provenance_key(run_dir, "fold_best_iterations")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("fold_best_iterations" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_recursive_mode_false(tmp_path):
    """A tampered/stale full_fit_provenance.json can carry every required
    KEY while lying about the VALUE -- recursive_mode=false alongside
    metadata.json's inference_mode=recursive must fail closed, not pass
    merely because the key was present."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    _mutate_full_fit_provenance(run_dir, recursive_mode=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("recursive_mode" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_stale_fold_average_prediction_source(tmp_path):
    """prediction_source must be exactly 'full_refit_recursive_rollout' --
    a value like 'stale_fold_average' (evidence of the OLD, pre-VAL-001
    fold-averaged Test prediction path) must fail closed even though the
    key is present and every other field looks correct."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    _mutate_full_fit_provenance(run_dir, prediction_source="stale_fold_average")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("prediction_source" in error for error in audit.errors)


def _write_official_run_with_real_train(tmp_path, *, train_rows_override=None, train_max_timestamp_override=None):
    """A second, official-mode variant of _write_valid_run's fixture, used
    only by the train_rows/train_max_timestamp cross-check tests below --
    those checks are scoped to data_mode=official (mirrors every other
    "trust the real files" check in audit.py), so they need a REAL trusted
    Train.csv to independently re-derive the truth from, which the shared
    synthetic fixture deliberately does not provide."""

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assignments = pd.DataFrame(
        [
            {"fold": 0, "role": "train", "row_position": 0, "ID": "a"},
            {"fold": 0, "role": "validation", "row_position": 1, "ID": "b"},
        ],
        columns=["fold", "role", "row_position", "ID"],
    )
    assignments.to_csv(run_dir / "fold_assignments.csv", index=False)
    # This fixture is always a recursive run (metadata["inference_mode"] is
    # unconditionally "recursive" below), so -- like _write_valid_run --
    # chain_depth/tws_source are always present, and chain_depth_metrics.csv
    # below is always a genuine recomputation from these same values.
    pd.DataFrame(
        {
            "ID": ["b"],
            "Target": [2.0],
            "prediction": [1.0],
            "fold": [0],
            "chain_depth": [0],
            "tws_source": ["visible"],
        }
    ).to_csv(run_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(
        {"ID": ["t"], "prediction": [3.0], "chain_depth": [0], "tws_source": ["recursive"]}
    ).to_csv(run_dir / "test_predictions.csv", index=False)
    pd.DataFrame(
        {
            "fold": [0],
            "train_rows": [3],
            "validation_rows": [1],
            "rmse": [1.0],
            "bias": [0.0],
            "persistence_rmse": [1.5],
            "improvement": [0.1],
            "train_target_q05": [1.0],
            "train_target_q95": [4.0],
        }
    ).to_csv(run_dir / "fold_metrics.csv", index=False)

    data_dir = tmp_path / "data" / "raw"
    docs_dir = tmp_path / "docs"
    data_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    # The one real dependency this fixture adds over _write_valid_run's: an
    # actual, small Train.csv with a KNOWN true row count (4) and max
    # timestamp (2021-04-01), resolvable from the trusted configs/data.yaml
    # exactly like a real project -- so audit.py's independent
    # re-derivation has real ground truth to compare against. Full
    # official-mode plumbing (signed contract, verification.yaml,
    # human_gate) mirrors test_val001_frozen_split_gate.py's
    # _write_official_project_with_explicit_time exactly, since audit.py's
    # official-path checks require all of it, not just a train file.
    train = pd.DataFrame(
        {
            "ID": ["a", "b", "c", "d"],
            "sample_id": ["a", "b", "c", "d"],
            "time": ["2021-01-01", "2021-02-01", "2021-03-01", "2021-04-01"],
            "TWS_t": [1.0, 2.0, 3.0, 4.0],
            "Target": [1.0, 2.0, 3.0, 4.0],
        }
    )
    test_official = pd.DataFrame(
        {"ID": ["t"], "time": ["2021-05-01"], "TWS_t": [5.0]}
    )
    sample_official = pd.DataFrame({"ID": ["t"], "Target": [0.0]})
    train_path = data_dir / "Train.csv"
    test_path = data_dir / "Test.csv"
    sample_path = data_dir / "SampleSubmission.csv"
    train.to_csv(train_path, index=False)
    test_official.to_csv(test_path, index=False)
    sample_official.to_csv(sample_path, index=False)

    notebook_path = data_dir / "StarterNotebook.ipynb"
    pdf_path = data_dir / "Trustworthiness_Evaluation.pdf"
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
        "reviewed_at": "2026-08-19",
        "contract_sha256": sha256_file(contract_path),
        "notes": "audit.py train_rows/train_max_timestamp regression fixture.",
    }
    (tmp_path / "data" / "verification.yaml").write_text(
        yaml.safe_dump(verification), encoding="utf-8"
    )

    config_dir = tmp_path / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "data.yaml").write_text(
        yaml.safe_dump(
            {
                "data_mode": "official",
                "paths": {
                    "train": "../data/raw/Train.csv",
                    "test": "../data/raw/Test.csv",
                    "sample_submission": "../data/raw/SampleSubmission.csv",
                    "starter_notebook": "../data/raw/StarterNotebook.ipynb",
                    "trustworthiness_document": "../data/raw/Trustworthiness_Evaluation.pdf",
                    "data_contract": "../docs/data_contract.md",
                },
                "human_gate": {
                    "require_verified_contract": True,
                    "verification_file": "../data/verification.yaml",
                    "accepted_status": "verified",
                },
            }
        ),
        encoding="utf-8",
    )
    resolved = {
        "experiment_config": {
            "task": {"target_column": "Target"},
            "inference": {"mode": "recursive"},
        },
        "data_config": {
            "schema": {"id_column": "ID"},
            "paths": {"sample_submission": "../data/raw/SampleSubmission.csv"},
        },
        "data_config_path": str(tmp_path / "configs" / "data.yaml"),
    }
    (run_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved), encoding="utf-8")
    config_hash = hashlib.sha256(
        json.dumps(resolved, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    metrics = {"oof_rmse": 1.0, "test_chain_depth_counts": {"0": 1}}
    full_fit_model_path = run_dir / "models" / "full_fit.joblib"
    full_fit_model_path.parent.mkdir(parents=True, exist_ok=True)
    full_fit_model_path.write_bytes(b"fake-model-bytes")
    fold_model_path = run_dir / "models" / "fold_00.joblib"
    fold_model_path.write_bytes(b"fake-fold-model-bytes")
    full_fit_provenance = {
        "mode": "residual",
        "recursive_mode": True,
        "train_rows": train_rows_override if train_rows_override is not None else 4,
        "train_max_timestamp": (
            train_max_timestamp_override
            if train_max_timestamp_override is not None
            else "2021-04-01"
        ),
        "prediction_source": "full_refit_recursive_rollout",
        "fold_model_paths": [str(fold_model_path)],
        "fold_best_iterations": [1],
        "full_fit_model_path": str(full_fit_model_path),
    }
    metadata = {
        "status": "completed",
        "split_hash": split_signature(assignments),
        "source_hashes": {},
        "verified_source_hashes": {
            "train": sha256_file(train_path),
            "test": sha256_file(test_path),
            "sample_submission": sha256_file(sample_path),
            "starter_notebook": sha256_file(notebook_path),
            "trustworthiness_document": sha256_file(pdf_path),
        },
        "config_hash": config_hash,
        "inference_mode": "recursive",
        # FINAL BASE-005 reconciliation, item 4: embedded copy identical to
        # the standalone file (below) by construction, INCLUDING whatever
        # train_rows_override/train_max_timestamp_override this call applied
        # -- those two tests intend to fail only the trusted-Train.csv
        # cross-check, not the separate embedded-vs-file agreement check.
        "full_fit_provenance": full_fit_provenance,
    }
    (run_dir / "full_fit_provenance.json").write_text(
        json.dumps(full_fit_provenance), encoding="utf-8"
    )
    # Recomputed via the SAME chain_depth_metrics_table function the
    # producer/audit.py both use, from this fixture's own OOF row (truth=2.0,
    # prediction=1.0, chain_depth=0) -- a genuine recomputation match, not a
    # hand-typed coincidence.
    chain_depth_metrics_table([2.0], [1.0], pd.Series([0])).to_csv(
        run_dir / "chain_depth_metrics.csv", index=False
    )
    (run_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (run_dir / "feature_names.json").write_text(json.dumps(["TWS_t"]), encoding="utf-8")
    (run_dir / "report.md").write_text("# Run report\n", encoding="utf-8")
    return run_dir


def test_audit_accepts_official_recursive_run_whose_train_rows_and_timestamp_are_correct(tmp_path):
    """Positive control for the two tests below: correct train_rows (4) and
    train_max_timestamp (2021-04-01), matching the real trusted Train.csv
    this fixture writes, must pass."""
    run_dir = _write_official_run_with_real_train(tmp_path)
    audit = audit_run(run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
    assert audit.checks["full_fit_provenance_valid"] is True


def test_audit_rejects_official_recursive_run_with_incorrect_train_row_count(tmp_path):
    """train_rows=8 does not match the trusted Train.csv's real row count
    (4) -- must fail closed even though the value is individually sane
    (a positive integer)."""
    run_dir = _write_official_run_with_real_train(tmp_path, train_rows_override=8)
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("train_rows" in error for error in audit.errors)


def test_audit_rejects_official_recursive_run_with_incorrect_train_max_timestamp(tmp_path):
    """train_max_timestamp=2021-08-01 does not match the trusted Train.csv's
    real maximum timestamp (2021-04-01) -- must fail closed even though the
    value is individually sane (a parseable date)."""
    run_dir = _write_official_run_with_real_train(
        tmp_path, train_max_timestamp_override="2021-08-01"
    )
    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("train_max_timestamp" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_empty_chain_depth_metrics_csv(tmp_path):
    """A header-only chain_depth_metrics.csv vacuously satisfies "columns
    present" and "every value finite" (both trivially true over zero rows)
    -- must be rejected explicitly for carrying no actual diagnostic
    evidence, not accepted by the absence of a violation."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    pd.DataFrame(columns=["chain_depth", "n", "rmse", "bias"]).to_csv(
        run_dir / "chain_depth_metrics.csv", index=False
    )

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["chain_depth_diagnostics_valid"]
    assert any("empty" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_negative_test_depth_counts(tmp_path):
    """A negative count is malformed evidence regardless of whether the
    total happens to still sum correctly -- must fail closed."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["test_chain_depth_counts"] = {"0": 2, "1": -1}
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["test_chain_depth_counts_present"]
    assert any("malformed" in error or "negative" in error for error in audit.errors)


def test_audit_rejects_recursive_run_whose_test_depth_counts_do_not_sum_to_test_rows(tmp_path):
    """Well-formed, non-negative depth counts that sum to the WRONG total
    (test_predictions.csv has exactly 1 row here, not 2) must still fail --
    internally-consistent-looking evidence is not the same as evidence that
    agrees with what this run actually persisted."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["test_chain_depth_counts"] = {"0": 2}
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["test_chain_depth_counts_present"]
    assert any("sum" in error for error in audit.errors)


# ---------------------------------------------------------------------------
# FINAL BASE-005 reconciliation: independent regression tests proving
# rejection of each of the mission's 7 named tampering/corruption scenarios,
# plus positive controls proving valid non-recursive/non-LightGBM behavior
# is preserved. Each test starts from a known-good fixture and breaks
# exactly one piece of evidence, so a failure here points at one cause.
# ---------------------------------------------------------------------------


def test_audit_rejects_metadata_recursion_downgrade(tmp_path):
    """Closes the mission's named fail-open case: is_recursive_run must be
    an OR of resolved_config.yaml's declared inference.mode and
    metadata.json's inference_mode, not metadata.json alone. A run whose
    resolved_config.yaml says recursive but whose metadata.json has been
    edited to hide that (here: inference_mode deleted outright) must still
    have every recursive-only evidence check ENFORCED, and the disagreement
    between the two sources must itself be reported."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    del metadata["inference_mode"]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["recursive_mode_sources_agree"]
    # The downgrade must not have silently skipped the recursive-only
    # checks -- resolved_config.yaml's own declaration is enough to REQUIRE
    # them, and this fixture's evidence is otherwise fully valid.
    assert audit.checks["chain_depth_diagnostics_valid"]
    assert audit.checks["full_fit_provenance_valid"]
    assert audit.checks["recursive_prediction_columns_valid"]
    assert any("inference_mode" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_fold_model_path_outside_models_dir(tmp_path):
    """A fold_model_paths entry that exists on disk but lives OUTSIDE this
    run's own models/ directory (a different run's model, or any other file
    engineered to exist) is not real per-fold evidence for THIS run, even
    though it "exists"."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    external_model_path = tmp_path / "external_fold_model.joblib"
    external_model_path.write_bytes(b"external-fake-model-bytes")
    provenance = json.loads(
        (run_dir / "full_fit_provenance.json").read_text(encoding="utf-8")
    )
    _mutate_full_fit_provenance(
        run_dir,
        fold_model_paths=[provenance["fold_model_paths"][0], str(external_model_path)],
    )

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("fold_model_paths" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_duplicated_fold_model_paths(tmp_path):
    """Reusing the SAME model file for two different folds is not
    independent per-fold evidence, even though the (single) file genuinely
    exists under models/."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    provenance = json.loads(
        (run_dir / "full_fit_provenance.json").read_text(encoding="utf-8")
    )
    duplicated_path = provenance["fold_model_paths"][0]
    _mutate_full_fit_provenance(run_dir, fold_model_paths=[duplicated_path, duplicated_path])

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("pairwise distinct" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_non_positive_fold_best_iteration(tmp_path):
    """Any fold_best_iterations entry that IS present must be a positive
    integer regardless of model family -- a zero/negative value is never
    acceptable evidence."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    _mutate_full_fit_provenance(run_dir, fold_best_iterations=[42, 0])

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("positive integers" in error for error in audit.errors)


def test_audit_rejects_lightgbm_recursive_run_with_wrong_fold_best_iteration_count(tmp_path):
    """For a lightgbm run specifically, fold_best_iterations must contain
    EXACTLY one positive integer per fold_model_paths entry -- unlike Ridge/
    persistence, LightGBM always reports best_iteration_, so a short list is
    itself suspicious even though every present entry is individually a
    valid positive integer."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    resolved_path = run_dir / "resolved_config.yaml"
    resolved = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    resolved["experiment_config"]["model"] = {"name": "lightgbm"}
    resolved_path.write_text(yaml.safe_dump(resolved), encoding="utf-8")
    # This edit to resolved_config.yaml also makes config_hash_matches fail
    # (any post-hoc edit changes the hash) -- expected and irrelevant here,
    # this test only asserts about full_fit_provenance_valid specifically.
    _mutate_full_fit_provenance(run_dir, fold_best_iterations=[42])  # 2 folds, only 1 entry

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("lightgbm" in error for error in audit.errors)


def test_audit_accepts_recursive_run_with_empty_fold_best_iterations_for_non_lightgbm_model(
    tmp_path,
):
    """Ridge/persistence recursive runs legitimately have an EMPTY
    fold_best_iterations list (only LightGBM reports best_iteration_ at all)
    -- this must still pass, proving the LightGBM-only exact-count
    requirement does not reject valid non-LightGBM recursive runs ("preserve
    valid non-recursive behavior" extends to valid non-LightGBM-recursive
    behavior)."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    _mutate_full_fit_provenance_and_metadata_copy(run_dir, fold_best_iterations=[])

    audit = audit_run(run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
    assert audit.checks["full_fit_provenance_valid"] is True


def test_audit_rejects_recursive_run_with_decoy_chain_depth_filename_instead_of_canonical(
    tmp_path,
):
    """Item 5: experiment.py only ever writes chain_depth_metrics.csv. A
    differently-named file (the OLD, no-longer-written
    test_chain_depth_metrics.csv) must never be accepted as a substitute,
    even when it sits right there with plausible-looking, internally
    well-formed content."""
    run_dir = _write_valid_run(
        tmp_path, inference_mode="recursive", write_chain_depth_diagnostics=False
    )
    pd.DataFrame(
        {"chain_depth": [0, 1], "n": [1, 1], "rmse": [0.5, 0.6], "bias": [0.0, 0.1]}
    ).to_csv(run_dir / "test_chain_depth_metrics.csv", index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["chain_depth_diagnostics_valid"]
    assert any("chain_depth_metrics.csv" in error for error in audit.errors)


def test_audit_rejects_recursive_run_whose_chain_depth_metrics_disagrees_with_recomputation(
    tmp_path,
):
    """Item 7: chain_depth_metrics.csv's own internal well-formedness
    (unique non-negative integer depths, non-negative n, finite non-negative
    rmse, finite bias, n summing to len(oof)) is not the same as evidence it
    was actually DERIVED from oof_predictions.csv -- an independent
    recomputation via the same chain_depth_metrics_table the producer itself
    uses must match it row for row. This decoy table keeps the exact same
    shape as the fixture's real one (n=[1, 1] still summing to len(oof)=2,
    bias unchanged) but lies about depth 0's rmse."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    pd.DataFrame(
        {"chain_depth": [0, 1], "n": [1, 1], "rmse": [99.0, 1.0], "bias": [-1.0, 1.0]}
    ).to_csv(run_dir / "chain_depth_metrics.csv", index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["chain_depth_diagnostics_valid"]
    assert any("does not match a fresh recomputation" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_duplicate_chain_depth_rows(tmp_path):
    """Item 9: chain_depth_metrics.csv rows must have unique depth values --
    chain_depth_metrics_table never produces a duplicate depth bucket, so two
    rows both claiming depth 0 is itself invalid evidence regardless of
    whether "n" still happens to sum correctly."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    pd.DataFrame(
        {"chain_depth": [0, 0], "n": [1, 1], "rmse": [1.0, 1.0], "bias": [0.0, 0.0]}
    ).to_csv(run_dir / "chain_depth_metrics.csv", index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["chain_depth_diagnostics_valid"]
    assert any("invalid chain_depth" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_oof_missing_chain_depth_column(tmp_path):
    """Item 6: oof_predictions.csv must carry its own chain_depth column for
    a recursive run -- its absence must fail closed, not silently degrade
    every downstream recompute check to "cannot verify"."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    oof_path = run_dir / "oof_predictions.csv"
    oof = pd.read_csv(oof_path)
    oof.drop(columns=["chain_depth"]).to_csv(oof_path, index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["recursive_prediction_columns_valid"]
    assert any("chain_depth" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_test_missing_tws_source_column(tmp_path):
    """Item 6, the Test-side/second-column half: test_predictions.csv must
    carry its own tws_source column for a recursive run."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    test_path = run_dir / "test_predictions.csv"
    test_frame = pd.read_csv(test_path)
    test_frame.drop(columns=["tws_source"]).to_csv(test_path, index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["recursive_prediction_columns_valid"]
    assert any("tws_source" in error for error in audit.errors)


def test_audit_rejects_run_with_fold_metrics_missing_required_column(tmp_path):
    """Item 10: fold_metrics.csv's CONTENT was never previously parsed or
    validated -- a file missing one of the nine baseline columns every fold
    record unconditionally carries must fail closed. Uses the default
    (non-recursive) fixture to prove this check applies to EVERY run."""
    run_dir = _write_valid_run(tmp_path)
    fold_metrics_path = run_dir / "fold_metrics.csv"
    frame = pd.read_csv(fold_metrics_path)
    frame.drop(columns=["bias"]).to_csv(fold_metrics_path, index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["fold_metrics_valid"]
    assert any("missing required columns" in error for error in audit.errors)


def test_audit_rejects_run_with_fold_metrics_negative_rmse(tmp_path):
    """Item 10: a negative rmse in fold_metrics.csv is mathematically
    impossible (root-mean-square is never negative) and must fail closed
    even though every required column is present."""
    run_dir = _write_valid_run(tmp_path)
    fold_metrics_path = run_dir / "fold_metrics.csv"
    frame = pd.read_csv(fold_metrics_path)
    frame.loc[0, "rmse"] = -1.0
    frame.to_csv(fold_metrics_path, index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["fold_metrics_valid"]
    assert any("rmse" in error for error in audit.errors)


def test_audit_rejects_run_with_duplicate_fold_numbers_in_fold_metrics(tmp_path):
    """Item 10: fold_metrics.csv's fold column must contain unique values --
    two rows both claiming fold 0 is invalid evidence."""
    run_dir = _write_valid_run(tmp_path)
    fold_metrics_path = run_dir / "fold_metrics.csv"
    frame = pd.read_csv(fold_metrics_path)
    frame.loc[1, "fold"] = 0
    frame.to_csv(fold_metrics_path, index=False)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["fold_metrics_valid"]
    assert any("'fold' column" in error for error in audit.errors)


def test_audit_rejects_recursive_run_with_arbitrary_test_histogram_matching_total(tmp_path):
    """Item 8: a well-formed metrics.json test_chain_depth_counts whose
    total matches test_predictions.csv's row count is still not evidence
    unless it matches the REAL per-row chain_depth values -- an attacker (or
    a stale metrics.json) could redistribute the same total across the wrong
    depth buckets and every earlier check (malformed/duplicate/sum) would
    stay green. Same total (1, matching test_predictions.csv's single row)
    and perfectly well-formed, but attributed to depth 5 -- the real Test
    row's own chain_depth (written by _write_valid_run) is 0."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["test_chain_depth_counts"] = {"5": 1}
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["test_chain_depth_counts_present"]
    assert any("does not match the histogram recomputed" in error for error in audit.errors)


def test_audit_rejects_disagreement_between_embedded_and_file_full_fit_provenance(tmp_path):
    """Item 4: metadata.json embeds its own copy of full_fit_provenance,
    identical to the standalone full_fit_provenance.json at write time by
    construction. If the standalone file is edited afterward without
    updating the embedded copy, that divergence itself must be reported,
    even though the edited file still looks internally well-formed and
    individually sane on its own (data_mode=synthetic here, so the
    trusted-Train.csv cross-check that would otherwise also catch a bad
    train_rows is exempt -- isolating this test to the agreement check
    specifically)."""
    run_dir = _write_valid_run(tmp_path, inference_mode="recursive")
    _mutate_full_fit_provenance(run_dir, train_rows=999999)

    audit = audit_run(run_dir, project_root=tmp_path)
    assert not audit.passed
    assert not audit.checks["full_fit_provenance_valid"]
    assert any("embedded full_fit_provenance disagrees" in error for error in audit.errors)

