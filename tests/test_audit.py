from __future__ import annotations

import hashlib
import json

import pandas as pd
import yaml

from drought_forecast.audit import audit_run, write_audit_report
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
            metrics["test_chain_depth_counts"] = {"0": 3, "1": 2}
        if write_full_fit_provenance:
            full_fit_model_path = run_dir / "models" / "full_fit.joblib"
            if full_fit_model_exists:
                full_fit_model_path.parent.mkdir(parents=True, exist_ok=True)
                full_fit_model_path.write_bytes(b"fake-model-bytes")
            (run_dir / "full_fit_provenance.json").write_text(
                json.dumps(
                    {
                        "mode": "residual",
                        "recursive_mode": True,
                        "train_rows": 8,
                        "train_max_timestamp": "2021-08-01",
                        "prediction_source": "full_refit_recursive_rollout",
                        "fold_model_paths": [],
                        "fold_best_iterations": [],
                        "full_fit_model_path": str(full_fit_model_path),
                    }
                ),
                encoding="utf-8",
            )
        if write_chain_depth_diagnostics:
            pd.DataFrame(
                {"chain_depth": [0, 1], "n": [3, 2], "rmse": [0.5, 0.6], "bias": [0.0, 0.1]}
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

