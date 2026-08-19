"""GATE-001: signed-source immutability enforcement.

Covers two independent guards built on the same evidence:

- ``experiment.py::enforce_source_immutability`` -- a preflight that must
  block an official (human-gated) run before a run directory exists, before
  any artifact is written, before any CSV is loaded, and before anything is
  fit, unless all five officially-approved source files are still
  byte-identical to what a human approved by signing docs/data_contract.md.
  It also refuses to let a config that structurally looks official quietly
  run as "synthetic" merely because ``human_gate.require_verified_contract``
  is false or missing (round 3, item 2).
- ``experiment.py::_load_data`` -- for an official config, atomically hashes
  and parses each of the three CSVs (train/test/sample_submission) from the
  exact same bytes, read from disk exactly once, so a swap-and-restore
  attack between a separate hash check and a separate parse cannot succeed
  (round 3, item 4). This supersedes round 2's mechanism of calling
  ``enforce_source_immutability`` a second time after loading.
- ``audit.py::audit_run``'s ``source_immutability_verified`` check -- an
  independent, post-hoc re-derivation of the same evidence directly from the
  signed contract, which must not trust a run's own recorded
  ``verified_source_hashes`` as approval evidence by itself. Round 3 (items
  1 and 3) moved this re-derivation, including official/synthetic
  classification itself, entirely onto a REQUIRED ``project_root`` argument
  -- a trusted project checkout the caller explicitly vouches for -- so
  nothing about a run's own (untrusted) ``resolved_config.yaml`` can
  influence the classification or where the signed contract/verification
  file/five source files are looked up.

Round 4 hardened three further points independent review reproduced as
bypasses in round 3's design:

- ``audit_run``'s trusted ``project_root/configs/data.yaml`` must exist and
  be readable -- a missing one now fails the audit exactly like an
  unreadable one, instead of being silently treated as "no policy, so
  non-official" (item 1).
- ``experiment.py::enforce_source_immutability`` and ``audit.py::audit_run``
  both classify official/synthetic through the SAME shared
  ``data.classify_data_gate`` function, which fails closed when the gate is
  off but ANY ONE (not only all three) of the official-only paths is still
  configured -- closing a "disable the flag and remove just one path"
  dodge (item 2).
- for an official audit, ``test_predictions_match_sample_submission``
  resolves ``SampleSubmission.csv`` from the TRUSTED ``project_root``, never
  from the run's own ``resolved_config.yaml`` (item 3).

Round 5 replaced round 3/4's "does this look official" heuristic
(``classify_data_gate``/``OFFICIAL_ONLY_PATH_KEYS``) with an explicit,
top-level ``data_config.data_mode`` field:

- ``data_mode`` must be exactly ``"official"`` or ``"synthetic"``; a
  missing or invalid value fails both the preflight and the audit outright
  -- synthetic is never the silent default (item 1).
- an explicit ``"synthetic"`` declaration is honored unconditionally, even
  for a config that is official in every OTHER respect (``human_gate`` true,
  every official path configured) -- the whole point of an explicit
  declaration is that it is authoritative, closing off the "infer from
  paths" question entirely (item 1).
- an explicit ``"official"`` declaration is checked for internal
  consistency -- ``human_gate.require_verified_contract: true`` AND every
  required official path configured -- via one shared function both the
  runner and the audit call (item 2).
- the signed contract and the trusted ``SampleSubmission.csv`` are each
  read exactly once, atomically hashing/parsing the SAME in-memory bytes,
  on the audit side (item 4).

All fixtures here are synthetic (``tmp_path``); nothing touches the real
``data/raw``, ``data/verification.yaml``, or ``docs/data_contract.md``. Every
``audit_run`` call below passes ``project_root=tmp_path``, since each
fixture's own synthetic project tree (built by ``_write_signed_project``) is
the trusted project for that test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import drought_forecast.experiment as experiment_module
from drought_forecast.audit import audit_run
from drought_forecast.data import (
    IMMUTABLE_SOURCE_FILENAMES,
    generate_data_contract,
    read_csv_with_hash,
    read_text_with_hash,
    sha256_file,
)
from drought_forecast.experiment import (
    enforce_source_immutability,
    resolve_experiment_config,
    run_experiment,
)

# Imported from source (rather than re-typed here) so this test file cannot
# silently drift from the real key set/filenames GATE-001 enforces.
FIVE_KEYS = tuple(IMMUTABLE_SOURCE_FILENAMES)


def _write_signed_project(tmp_path, *, verify_hash_before_each_run=True, omit_immutability_section=False):
    """Build a complete, officially-signed synthetic project: five official
    source files, a real contract generated over them (so the Source files
    table is in the exact format the real inspector writes, not a hand-typed
    guess), a data/verification.yaml signed against that contract's real
    hash, and a full data/split/experiment config wired so an unmutated
    project runs end to end through ``run_experiment``.

    Mirrors ``test_experiment_smoke.py``'s ``_write_synthetic_project``,
    extended with the two non-CSV official files, ``human_gate``, and
    ``immutability`` -- none of which any existing test config sets, so no
    existing test's config accidentally becomes "official" here.
    """

    config_dir = tmp_path / "configs"
    raw_dir = tmp_path / "data" / "raw"
    docs_dir = tmp_path / "docs"
    config_dir.mkdir(parents=True)
    raw_dir.mkdir(parents=True)
    docs_dir.mkdir(parents=True)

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
        "notes": "Synthetic GATE-001 test fixture.",
    }
    (tmp_path / "data" / "verification.yaml").write_text(yaml.safe_dump(verification), encoding="utf-8")

    immutability_section = {"raw_files_are_read_only": True, "allow_overwrite_raw": False}
    if not omit_immutability_section:
        immutability_section["verify_hash_before_each_run"] = verify_hash_before_each_run

    data_config = {
        # GATE-001 correction round 5, item 1: an explicit, human-declared
        # data_mode replaces the old classify_data_gate heuristic. This
        # fixture is the "signed official project" fixture, so it always
        # declares "official" -- tests that flip human_gate or remove a path
        # below are exercising item 2's internal-consistency check, not
        # classification itself, which is no longer inferred from either.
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
        "immutability": immutability_section,
        "human_gate": {
            "require_verified_contract": True,
            "verification_file": "../data/verification.yaml",
            "accepted_status": "verified",
        },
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
            "name": "synthetic-gate001",
            "hypothesis_id": "GATE-001",
            "hypothesis": "Signed-source immutability blocks a mutated official run.",
            "acceptance": "A mutated approved file blocks before any run artifact exists.",
            "seed": 1234,
            "max_runtime_minutes": 2,
        },
        "data_config": "data.yaml",
        "split_config": "split.yaml",
        "task": {"formulation": "residual", "target_column": "Target", "reference_column": "TWS_t"},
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
    return experiment_path


def _mutate_csv_value(path):
    """A same-schema, value-only mutation: one numeric cell changes, no
    column is added/removed/renamed."""

    frame = pd.read_csv(path)
    numeric_columns = [
        column for column in frame.columns if pd.api.types.is_numeric_dtype(frame[column]) and column != "ID"
    ]
    column = numeric_columns[0]
    frame.loc[frame.index[0], column] = float(frame.loc[frame.index[0], column]) + 1000.0
    frame.to_csv(path, index=False)


def _mutate_bytes(path):
    path.write_bytes(path.read_bytes() + b"tampered")


def _mutate_contract_and_resign(tmp_path, mutate_fn):
    """Mutate docs/data_contract.md's text and re-sign verification.yaml
    against the mutated text's real hash, so the pre-existing contract-hash
    check (step 1 of enforce_source_immutability) still passes and the
    mutation under test reaches GATE-001's OWN Source-files-table parsing
    step instead of being masked by an earlier, unrelated failure."""

    contract_path = tmp_path / "docs" / "data_contract.md"
    contract_path.write_text(mutate_fn(contract_path.read_text(encoding="utf-8")), encoding="utf-8")
    verification_path = tmp_path / "data" / "verification.yaml"
    verification = yaml.safe_load(verification_path.read_text(encoding="utf-8"))
    verification["contract_sha256"] = sha256_file(contract_path)
    verification_path.write_text(yaml.safe_dump(verification), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Unchanged files pass.
# ---------------------------------------------------------------------------


def test_gate_passes_and_returns_five_hashes_when_nothing_mutated(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    resolved = resolve_experiment_config(experiment_path)

    verified = enforce_source_immutability(resolved)

    assert set(verified) == set(FIVE_KEYS)
    for digest in verified.values():
        assert isinstance(digest, str) and len(digest) == 64
        int(digest, 16)  # well-formed hex


def test_official_run_succeeds_and_audit_confirms_immutability(tmp_path):
    """End-to-end happy path: an unmutated, fully-signed official config
    runs successfully, records all five verified hashes in provenance, and
    an independent audit confirms immutability against the signed contract."""

    experiment_path = _write_signed_project(tmp_path)

    result = run_experiment(experiment_path)

    metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert set(metadata["verified_source_hashes"]) == set(FIVE_KEYS)

    audit = audit_run(result.run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
    assert audit.checks["source_immutability_verified"] is True
    assert audit.checks["config_hash_matches"] is True


# ---------------------------------------------------------------------------
# 2. Value-only Train/Test/Sample mutation fails.
# ---------------------------------------------------------------------------


def test_gate_blocks_when_train_csv_has_a_value_only_mutation(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="Train.csv"):
        enforce_source_immutability(resolved)


def test_gate_blocks_when_test_csv_has_a_value_only_mutation(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    _mutate_csv_value(tmp_path / "data" / "raw" / "Test.csv")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="Test.csv"):
        enforce_source_immutability(resolved)


def test_gate_blocks_when_sample_submission_has_a_value_only_mutation(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    _mutate_csv_value(tmp_path / "data" / "raw" / "SampleSubmission.csv")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="SampleSubmission.csv"):
        enforce_source_immutability(resolved)


# ---------------------------------------------------------------------------
# 3. Notebook/PDF mutation fails.
# ---------------------------------------------------------------------------


def test_gate_blocks_when_starter_notebook_is_mutated(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    _mutate_bytes(tmp_path / "data" / "raw" / "StarterNotebook.ipynb")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="StarterNotebook.ipynb"):
        enforce_source_immutability(resolved)


def test_gate_blocks_when_trustworthiness_pdf_is_mutated(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    _mutate_bytes(tmp_path / "data" / "raw" / "Trustworthiness_Evaluation.pdf")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="Trustworthiness_Evaluation.pdf"):
        enforce_source_immutability(resolved)


# ---------------------------------------------------------------------------
# 4. Missing source path/file fails.
# ---------------------------------------------------------------------------


def test_gate_blocks_when_a_configured_path_is_missing(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    del data_config["paths"]["starter_notebook"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="starter_notebook"):
        enforce_source_immutability(resolved)


def test_gate_blocks_when_a_source_file_does_not_exist(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    (tmp_path / "data" / "raw" / "Trustworthiness_Evaluation.pdf").unlink()
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="does not exist"):
        enforce_source_immutability(resolved)


# ---------------------------------------------------------------------------
# 5. Malformed / missing / duplicate contract hash entry fails.
# ---------------------------------------------------------------------------


def test_gate_blocks_on_malformed_contract_hash(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    train_hash = sha256_file(tmp_path / "data" / "raw" / "Train.csv")
    _mutate_contract_and_resign(
        tmp_path, lambda text: text.replace(f"`{train_hash}`", "`not-a-valid-sha256`")
    )
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="Source files table is invalid"):
        enforce_source_immutability(resolved)


def test_gate_blocks_on_missing_contract_hash_entry(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    _mutate_contract_and_resign(
        tmp_path,
        lambda text: "\n".join(line for line in text.splitlines() if "StarterNotebook.ipynb" not in line),
    )
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="no approved Source files entry"):
        enforce_source_immutability(resolved)


def test_gate_blocks_on_duplicate_contract_table_entry(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    train_hash = sha256_file(tmp_path / "data" / "raw" / "Train.csv")

    def duplicate_train_row(text):
        marker = "| Train.csv | "
        line_start = text.index(marker)
        line_end = text.index("\n", line_start) + 1
        row = text[line_start:line_end]
        return text[:line_end] + row + text[line_end:]

    _mutate_contract_and_resign(tmp_path, duplicate_train_row)
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="Source files table is invalid"):
        enforce_source_immutability(resolved)
    assert train_hash  # sanity: fixture actually had a real hash to duplicate


# ---------------------------------------------------------------------------
# 6. False/missing verification option cannot bypass an official gate.
# ---------------------------------------------------------------------------


def test_gate_cannot_be_bypassed_by_setting_verify_hash_option_false(tmp_path):
    experiment_path = _write_signed_project(tmp_path, verify_hash_before_each_run=False)
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")
    resolved = resolve_experiment_config(experiment_path)
    assert resolved.data["immutability"]["verify_hash_before_each_run"] is False

    with pytest.raises(PermissionError, match="Train.csv"):
        enforce_source_immutability(resolved)


def test_gate_cannot_be_bypassed_by_deleting_the_immutability_section(tmp_path):
    experiment_path = _write_signed_project(tmp_path, omit_immutability_section=True)
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")
    resolved = resolve_experiment_config(experiment_path)
    assert "verify_hash_before_each_run" not in resolved.data["immutability"]

    with pytest.raises(PermissionError, match="Train.csv"):
        enforce_source_immutability(resolved)


# ---------------------------------------------------------------------------
# 7. Failed preflight creates no run directory.
# ---------------------------------------------------------------------------


def test_failed_preflight_creates_no_run_directory(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")

    with pytest.raises(PermissionError):
        run_experiment(experiment_path)

    runs_dir = tmp_path / "artifacts" / "runs"
    assert not runs_dir.exists() or not list(runs_dir.iterdir())


# ---------------------------------------------------------------------------
# 8 & 9. audit_run detects post-run mutation and forged source metadata.
# ---------------------------------------------------------------------------


def test_audit_detects_source_file_mutated_after_the_run_completed(tmp_path):
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("Train.csv" in error for error in audit_after.errors)


def test_audit_detects_forged_source_metadata(tmp_path):
    """A run that never had a real mutation, but whose OWN metadata.json was
    edited to claim a bogus hash for one approved file, must still fail --
    audit_run must derive the approved hash from the signed contract, not
    from the run's self-reported metadata, precisely because a run cannot be
    trusted to have honestly reported approval of itself."""

    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    metadata_path = result.run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["verified_source_hashes"]["train"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("not trusted as approval evidence" in error for error in audit_after.errors)


# ---------------------------------------------------------------------------
# GATE-001 correction round 2: independent review found reproducible audit
# bypasses in the checks above. The tests below are regressions for each.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Item 1: audit_run must independently re-verify data/verification.yaml
# itself (status, reviewer, review date, contract_sha256 against the CURRENT
# contract) before trusting anything the contract's Source files table says.
# ---------------------------------------------------------------------------


def test_audit_detects_contract_text_changed_after_signing_without_resigning(tmp_path):
    """If the signed contract's TEXT changes after signing -- for any
    reason, even one that leaves its Source files table's rows individually
    parseable and internally consistent -- and data/verification.yaml is NOT
    updated to match, audit_run must independently notice
    verification.yaml's contract_sha256 no longer matches the current
    contract. Appending unrelated trailing text does not touch the Source
    files table extraction at all, so every pre-round-2 check here would
    have passed this; only the new verification.yaml cross-check catches it.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    contract_path = tmp_path / "docs" / "data_contract.md"
    contract_path.write_text(
        contract_path.read_text(encoding="utf-8") + "\n<!-- tampered after signing -->\n",
        encoding="utf-8",
    )
    # data/verification.yaml is deliberately left untouched.

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("contract_sha256" in error for error in audit_after.errors)


def test_audit_detects_contract_and_metadata_forged_together_while_verification_unchanged(tmp_path):
    """The core GATE-001 round-2 vulnerability: an attacker mutates Train.csv
    to new content, edits the signed contract's Train.csv row to the NEW
    file's real hash (so the contract "truthfully" describes the mutated
    file), and forges metadata.json's recorded hash to match too -- so the
    contract, the actual current file, and metadata.json all now agree with
    each other. Without independently checking data/verification.yaml's
    contract_sha256 against the CURRENT (edited) contract, nothing else here
    disagrees: pre-round-2 audit_run would have passed this run. Item 1's
    check must still catch it, because verification.yaml itself was never
    re-signed and still names the ORIGINAL contract's hash.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    train_path = tmp_path / "data" / "raw" / "Train.csv"
    old_hash = sha256_file(train_path)
    _mutate_csv_value(train_path)
    new_hash = sha256_file(train_path)
    assert new_hash != old_hash

    contract_path = tmp_path / "docs" / "data_contract.md"
    contract_text = contract_path.read_text(encoding="utf-8")
    assert f"`{old_hash}`" in contract_text
    contract_path.write_text(contract_text.replace(f"`{old_hash}`", f"`{new_hash}`"), encoding="utf-8")
    # data/verification.yaml is deliberately NOT re-signed -- it still names
    # the ORIGINAL (pre-edit) contract's hash.

    metadata_path = result.run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["verified_source_hashes"]["train"] = new_hash
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("contract_sha256" in error for error in audit_after.errors)


# ---------------------------------------------------------------------------
# Item 2: audit_run must recompute the persisted resolved_config.yaml's hash
# and compare it with metadata.config_hash; any edit to the persisted config
# after the run -- human_gate, a source path, or anything else -- must fail.
# ---------------------------------------------------------------------------


def test_audit_detects_persisted_config_hash_tampering(tmp_path):
    """A minimal, unrelated-looking edit to resolved_config.yaml after the
    run (not human_gate, not a source path) must still fail config_hash_matches
    -- proving the check is a general recompute-and-compare over the whole
    file, not a bespoke check for specific fields.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors
    assert audit_before.checks["config_hash_matches"] is True

    config_path = result.run_dir / "resolved_config.yaml"
    resolved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolved["data_config"]["schema"]["baseline_column"] = "TWS_t_tampered"
    config_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert audit_after.checks["config_hash_matches"] is False
    assert any("config_hash" in error for error in audit_after.errors)


# ---------------------------------------------------------------------------
# Item 3: an official run cannot downgrade itself to synthetic by setting or
# changing human_gate.require_verified_contract=false; audit_run classifies
# official-ness fail-closed from paths/recorded hashes too, not the flag alone.
# ---------------------------------------------------------------------------


def test_audit_detects_human_gate_flipped_after_a_run(tmp_path):
    """A run that completed as official (human_gate true, verified_source_hashes
    recorded) must not be able to have its own resolved_config.yaml edited
    afterward to flip human_gate.require_verified_contract to false and
    thereby suppress source_immutability_verified -- even when combined with
    an actual file mutation, which is exactly what a flag flip would be used
    to hide.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    config_path = result.run_dir / "resolved_config.yaml"
    resolved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolved["data_config"]["human_gate"]["require_verified_contract"] = False
    config_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("Train.csv" in error for error in audit_after.errors)
    # The flag flip is itself a resolved_config.yaml edit, independently
    # caught by item 2's check.
    assert audit_after.checks["config_hash_matches"] is False


def test_gate_blocks_official_human_gate_disabled_before_a_run(tmp_path):
    """GATE-001 round 3, item 2 (bypass B): disabling
    human_gate.require_verified_contract in configs/data.yaml BEFORE running
    used to let the run complete via the synthetic/non-official code path
    (no real preflight immutability check, no verified_source_hashes
    recorded, zero hash checking against a mutated Train.csv) even though
    the config still points at all five official source files -- round 2
    could only catch this AFTER the fact, via audit_run's fail-closed
    classification. enforce_source_immutability now refuses to silently
    treat an official-looking config as synthetic and blocks BEFORE any data
    loads, so the run never completes at all -- a strictly earlier and
    stronger guarantee than catching it post-hoc.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["human_gate"]["require_verified_contract"] = False
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")

    with pytest.raises(PermissionError, match="require_verified_contract"):
        run_experiment(experiment_path)

    runs_dir = tmp_path / "artifacts" / "runs"
    assert not runs_dir.exists() or not list(runs_dir.iterdir())


def test_gate_blocks_official_human_gate_disabled_even_without_a_mutation(tmp_path):
    """Companion to the test above: the preflight block fires purely because
    the config structurally looks official with the flag disabled -- it does
    not depend on a file actually being mutated. This isolates the new
    round-3 item-2 check from the pre-existing per-file hash checks, which
    would also block a mutated file even with the flag correctly set."""

    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["human_gate"]["require_verified_contract"] = False
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="require_verified_contract"):
        enforce_source_immutability(resolved)


# ---------------------------------------------------------------------------
# Item 4: exact key-to-filename mapping. Duplicated, swapped, aliased, or
# incorrectly named source paths are rejected in both preflight and audit.
# ---------------------------------------------------------------------------


def test_gate_blocks_on_duplicate_source_paths(tmp_path):
    """Preflight: configuring two keys (train, test) to the SAME underlying
    path must be rejected -- the second key's exact-filename requirement
    ("Test.csv") can never be satisfied by a path literally named
    "Train.csv", regardless of that file's real, validly-approved content.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["paths"]["test"] = data_config["paths"]["train"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="paths.test"):
        enforce_source_immutability(resolved)


def test_gate_blocks_on_swapped_source_paths(tmp_path):
    """Preflight: swapping train/test's configured paths (each still a real,
    validly-approved file, just under the other's key) must be rejected --
    both are validly-approved content, but neither satisfies its OWN key's
    exact-filename requirement.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    train_value = data_config["paths"]["train"]
    data_config["paths"]["train"] = data_config["paths"]["test"]
    data_config["paths"]["test"] = train_value
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="must resolve to a file named"):
        enforce_source_immutability(resolved)


def test_audit_ignores_duplicate_source_paths_edited_into_a_runs_own_persisted_config(tmp_path):
    """GATE-001 round 3 (items 1+3): audit_run now resolves the five official
    source paths from the TRUSTED project_root's own configs/data.yaml, never
    from a run's own resolved_config.yaml -- so editing a COMPLETED run's own
    persisted config (paths.test set equal to paths.train's value) has NO
    EFFECT on the audit's conclusion any more; the run's own path claims are
    no longer part of the trust chain at all. See
    test_audit_detects_duplicate_source_paths_in_trusted_project_root below
    for where this check now actually lives, and
    test_gate_blocks_on_duplicate_source_paths above for the preflight-time
    guarantee that a run can never actually be produced from duplicate paths
    in the first place.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    config_path = result.run_dir / "resolved_config.yaml"
    resolved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolved["data_config"]["paths"]["test"] = resolved["data_config"]["paths"]["train"]
    config_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    # config_hash_matches independently fails (any edit to resolved_config.yaml
    # is caught by that unconditional check), but source_immutability_verified
    # itself is unaffected by this specific edit under the trusted-root design.
    assert not audit_after.passed
    assert audit_after.checks["source_immutability_verified"] is True


def test_audit_detects_duplicate_source_paths_in_trusted_project_root(tmp_path):
    """Audit side of the duplicate-path scenario, relocated to where GATE-001
    round 3 puts the trust boundary: a legitimate run completes normally,
    then the TRUSTED project's own configs/data.yaml (not the run's own
    resolved_config.yaml) is edited so paths.test equals paths.train's
    value. audit_run must independently reject this via the same
    exact-filename requirement, not merely trust that a file exists at the
    configured path.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["paths"]["test"] = data_config["paths"]["train"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("paths.test" in error for error in audit_after.errors)


def test_audit_detects_swapped_source_paths_in_trusted_project_root(tmp_path):
    """Audit side of the swapped-path scenario, relocated to the trusted
    project root (see the duplicate-path test above for why): a legitimate
    run completes normally, then the TRUSTED project's own configs/data.yaml
    is edited to swap paths.train/paths.test. audit_run must independently
    reject this.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    paths = data_config["paths"]
    paths["train"], paths["test"] = paths["test"], paths["train"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("must resolve to a file named" in error for error in audit_after.errors)


# ---------------------------------------------------------------------------
# Item 5: recheck the five hashes after loading and before model fitting,
# closing the modification window between preflight and data loading.
# ---------------------------------------------------------------------------


def test_gate_atomic_load_blocks_a_source_changed_after_preflight(tmp_path, monkeypatch):
    """Successor to round 2's mechanism for this same scenario (a second,
    separate enforce_source_immutability call after _load_data returned):
    round 3 replaces that with an atomic hash-and-parse read inside
    _load_data itself (item 4, see the "Bypass C" section below), which
    subsumes round 2's item-5 guarantee -- closing the window between
    preflight and the CSVs actually being read -- as a side effect, since
    _load_data always hashes the fresh bytes it just read at load time,
    never trusting the preflight call's earlier hash. A source file mutated
    after preflight passes but before _load_data's own (atomic) read of it
    must still be caught, before any feature is built or anything is fit.
    """
    experiment_path = _write_signed_project(tmp_path)
    original_read_csv_with_hash = experiment_module.read_csv_with_hash
    train_path = (tmp_path / "data" / "raw" / "Train.csv").resolve()

    def _read_csv_with_hash_after_mutating(path, **kwargs):
        if Path(path).resolve() == train_path:
            _mutate_csv_value(train_path)
        return original_read_csv_with_hash(path, **kwargs)

    monkeypatch.setattr(experiment_module, "read_csv_with_hash", _read_csv_with_hash_after_mutating)

    with pytest.raises(PermissionError, match="Train.csv"):
        run_experiment(experiment_path)

    runs_dir = tmp_path / "artifacts" / "runs"
    run_dirs = list(runs_dir.iterdir()) if runs_dir.exists() else []
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    # Unlike a preflight failure (no run_dir at all), this check runs inside
    # run_experiment's try block, so run_dir and failure.json exist, but no
    # artifact past the load step (metadata.json, oof_predictions.csv) was
    # ever written -- the run never reached feature building or fitting.
    assert (run_dir / "failure.json").is_file()
    assert not (run_dir / "metadata.json").exists()
    assert not (run_dir / "oof_predictions.csv").exists()


# ---------------------------------------------------------------------------
# GATE-001 correction round 3: independent review reproduced three further
# bypasses. Items 1+3 map to "bypass A" (audit trusted a run's own artifacts
# to decide official/synthetic classification and to locate the signed
# contract/verification/source files); item 2 maps to "bypass B" (preflight
# silently downgraded an official-looking config to synthetic instead of
# failing closed -- see test_gate_blocks_official_human_gate_disabled_before_a_run
# above); item 4 maps to "bypass C" (hashing a CSV and parsing it via two
# separate disk reads left a swap-and-restore window). The tests below cover
# bypass C, then bypass A.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Bypass C (item 4): sha256_file(path) followed by a separate pd.read_csv(path)
# are two independent disk reads of the same file. _load_data must read each
# official CSV's bytes exactly once and derive both the hash check and the
# parsed DataFrame from that single in-memory copy.
# ---------------------------------------------------------------------------


def test_read_csv_with_hash_hashes_and_parses_the_exact_same_bytes(tmp_path):
    """Direct, unit-level proof of read_csv_with_hash's core contract: the
    returned hash is the SHA-256 of the exact bytes that produced the
    returned frame, both derived from one read -- not a hash computed one
    way and a frame parsed another way that could silently drift apart.
    """
    _write_signed_project(tmp_path)
    train_path = tmp_path / "data" / "raw" / "Train.csv"
    direct_frame = pd.read_csv(train_path)

    frame, digest = read_csv_with_hash(train_path)

    assert digest == sha256_file(train_path)
    assert list(frame.columns) == list(direct_frame.columns)
    assert frame.equals(direct_frame)


def test_load_data_reads_official_csv_bytes_exactly_once(tmp_path, monkeypatch):
    """GATE-001 round 3 bypass C (item 4): hashing a file via sha256_file(path)
    and then separately parsing it via pd.read_csv(path) are two independent
    disk reads of the same path -- a swap-and-restore attack can present
    approved bytes to whichever read happens first, different bytes to the
    second, then restore approved bytes before anything later re-checks,
    defeating even a subsequent hash re-check (which only ever sees the
    restored, approved bytes). The only fix that closes this for good is
    reading each official CSV's bytes exactly ONCE and deriving both the
    hash and the parsed DataFrame from that single in-memory copy, so there
    is no second read left for a restore to be timed against. This asserts
    the read-count invariant directly: Train.csv's bytes must be read from
    disk exactly once during _load_data, not twice (hash then parse).
    """
    experiment_path = _write_signed_project(tmp_path)
    resolved = resolve_experiment_config(experiment_path)
    train_path = (tmp_path / "data" / "raw" / "Train.csv").resolve()

    original_read_bytes = Path.read_bytes
    read_counts: dict = {}

    def _counting_read_bytes(self):
        if self.resolve() == train_path:
            read_counts[train_path] = read_counts.get(train_path, 0) + 1
        return original_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _counting_read_bytes)

    data, verified = experiment_module._load_data(resolved)

    assert read_counts.get(train_path) == 1
    assert verified["train"] == sha256_file(train_path)
    assert len(data.train) > 0


def test_load_data_directly_blocks_a_value_only_mutation(tmp_path):
    """The atomic hash-and-parse check inside _load_data independently
    blocks a mutated Train.csv -- not merely the preflight check, which a
    caller might (incorrectly) assume is the only place this is enforced.
    """
    experiment_path = _write_signed_project(tmp_path)
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")
    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(PermissionError, match="Train.csv"):
        experiment_module._load_data(resolved)


# ---------------------------------------------------------------------------
# Bypass A (items 1+3): audit_run used to resolve the signed contract and
# verification file from a run's own (untrusted) resolved_config.yaml, so an
# attacker who could edit a run's own artifacts could redirect those pointers
# to a separate, self-consistent, fabricated contract+verification pair that
# "truthfully" describes an actually-mutated Train.csv. audit_run must
# instead read these paths exclusively from the TRUSTED project_root.
# ---------------------------------------------------------------------------


def test_audit_ignores_redirected_contract_and_verification_paths_in_persisted_config(tmp_path):
    """Reproduces the round-3 review's core audit bypass: the REAL, on-disk
    Train.csv the run actually depended on is mutated after the fact, and
    the run's own resolved_config.yaml is edited to redirect
    data_config.paths.data_contract / data_config.human_gate.verification_file
    at a SEPARATE, self-consistent, attacker-fabricated contract +
    verification pair that "truthfully" describes the mutated Train.csv (and
    the still-real Test/Sample/notebook/pdf) -- with metadata.json's
    recorded hash forged to match too. Every check that only asked "does
    resolved_config.yaml's own pointers agree with themselves" would have
    passed this. audit_run must instead read the canonical contract and
    verification paths from the TRUSTED project_root's own configs/data.yaml
    (items 1 and 3), which this redirect cannot touch, so it still catches
    the real mutation.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    train_path = tmp_path / "data" / "raw" / "Train.csv"
    test_path = tmp_path / "data" / "raw" / "Test.csv"
    sample_path = tmp_path / "data" / "raw" / "SampleSubmission.csv"
    notebook_path = tmp_path / "data" / "raw" / "StarterNotebook.ipynb"
    pdf_path = tmp_path / "data" / "raw" / "Trustworthiness_Evaluation.pdf"

    # The actual attack: the real file the run depended on is mutated.
    _mutate_csv_value(train_path)

    # A fake, self-consistent contract + verification pair that "truthfully"
    # describes the NOW-mutated Train.csv, entirely separate from the real,
    # signed docs/data_contract.md and data/verification.yaml.
    fake_root = tmp_path / "attacker_shadow"
    (fake_root / "docs").mkdir(parents=True)
    (fake_root / "data").mkdir(parents=True)
    fake_contract_path = fake_root / "docs" / "fake_contract.md"
    generate_data_contract(
        train_path,
        test_path,
        sample_path,
        output_path=fake_contract_path,
        starter_notebook_path=notebook_path,
        trustworthiness_document_path=pdf_path,
    )
    fake_verification_path = fake_root / "data" / "fake_verification.yaml"
    fake_verification_path.write_text(
        yaml.safe_dump(
            {
                "status": "verified",
                "reviewer": "attacker",
                "reviewed_at": "2026-08-13",
                "contract_sha256": sha256_file(fake_contract_path),
            }
        ),
        encoding="utf-8",
    )

    # Redirect the RUN's own resolved_config.yaml to the fake pair, and
    # forge metadata's recorded hash to match, as a real attacker would.
    config_path = result.run_dir / "resolved_config.yaml"
    resolved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolved["data_config"]["paths"]["data_contract"] = str(fake_contract_path)
    resolved["data_config"]["human_gate"]["verification_file"] = str(fake_verification_path)
    config_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    metadata_path = result.run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["verified_source_hashes"]["train"] = sha256_file(train_path)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("Train.csv" in error for error in audit_after.errors)


# ---------------------------------------------------------------------------
# GATE-001 correction round 4: independent review reproduced three further
# bypasses in round 3's design. Item 1 (missing trusted policy silently
# passed as synthetic), item 2 (disabling the gate AND removing only one of
# the three official-only paths dodged the round-3 fail-closed check, which
# required all three), item 3 (audit trusted a run's own configured
# SampleSubmission.csv path even for official runs). The tests below cover
# each in turn.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Item 1: a missing OR unreadable project_root/configs/data.yaml must fail
# the audit outright. Synthetic classification must never be inferred from
# an absent trusted policy.
# ---------------------------------------------------------------------------


def test_audit_fails_when_trusted_project_root_has_no_data_config(tmp_path):
    """GATE-001 round 4, item 1: pointing project_root at a directory with no
    configs/data.yaml at all used to default to {} (non-official) and pass
    every official-only check trivially -- including source_immutability_verified
    for a run that was genuinely produced under a real, official, hash-verified
    gate. A trusted root with no readable policy must fail the audit instead
    of being silently treated as proof the run is synthetic.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)

    empty_root = tmp_path / "not_a_real_project_root"
    empty_root.mkdir()

    audit = audit_run(result.run_dir, project_root=empty_root)
    assert not audit.passed
    assert audit.checks["trusted_policy_readable"] is False
    assert any("configs/data.yaml" in error for error in audit.errors)
    # Confirms the failure is really about the missing policy file, not
    # something else entirely -- source_immutability_verified is never even
    # reached (short-circuits before it).
    assert "source_immutability_verified" not in audit.checks


def test_audit_fails_when_trusted_project_root_data_config_is_malformed(tmp_path):
    """Companion to the test above: an UNREADABLE (malformed) trusted
    configs/data.yaml must also fail the audit -- "missing/unreadable" both
    mean the same thing: no explicit, readable policy to classify against.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)

    broken_root = tmp_path / "broken_project_root"
    (broken_root / "configs").mkdir(parents=True)
    (broken_root / "configs" / "data.yaml").write_text("not: valid: yaml: [", encoding="utf-8")

    audit = audit_run(result.run_dir, project_root=broken_root)
    assert not audit.passed
    assert audit.checks["trusted_policy_readable"] is False


# ---------------------------------------------------------------------------
# Item 2: runner and audit share one classification function
# (data.classify_data_gate), which fails closed on ANY ONE official-only
# path still configured while the gate is off -- not only when all three
# are, which round 3's per-side hand-rolled checks required.
# ---------------------------------------------------------------------------


def test_gate_blocks_when_gate_disabled_and_only_one_official_path_removed(tmp_path):
    """GATE-001 round 4, item 2 (the core reproduced bypass): round 3's
    fail-closed preflight check only fired when ALL THREE official-only
    paths (starter_notebook, trustworthiness_document, data_contract) still
    resolved while the flag was off. Disabling the flag AND ALSO removing
    just one of the three (here, starter_notebook) dodged detection
    entirely: enforce_source_immutability silently returned {} and the run
    completed via the synthetic code path -- zero hash verification -- even
    though data_contract and trustworthiness_document still pointed at the
    real official files and Train.csv had been mutated. The fixed check
    fires on ANY ONE official-only path still being configured.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["human_gate"]["require_verified_contract"] = False
    del data_config["paths"]["starter_notebook"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")

    with pytest.raises(PermissionError, match="require_verified_contract"):
        run_experiment(experiment_path)

    runs_dir = tmp_path / "artifacts" / "runs"
    assert not runs_dir.exists() or not list(runs_dir.iterdir())


def test_audit_fails_when_trusted_root_gate_disabled_with_one_official_path_remaining(tmp_path):
    """Audit-side parity for the same shared classification: if the TRUSTED
    project_root's configs/data.yaml has the flag off but still has even one
    official-only path configured, audit_run must not silently classify the
    run as synthetic and skip source_immutability_verified -- the same
    fail-closed signal that blocks the runner, applied post-hoc.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["human_gate"]["require_verified_contract"] = False
    del data_config["paths"]["starter_notebook"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["source_immutability_verified"]
    assert any("require_verified_contract" in error for error in audit_after.errors)


# ---------------------------------------------------------------------------
# Item 3: for an official audit, test_predictions_match_sample_submission
# must resolve SampleSubmission.csv from the TRUSTED project_root, never
# from the run's own resolved_config.yaml.
# ---------------------------------------------------------------------------


def test_audit_ignores_redirected_sample_submission_path_for_official_runs(tmp_path):
    """GATE-001 round 4, item 3: the run's own test_predictions.csv is
    tampered to drop one ID the REAL SampleSubmission.csv actually requires
    -- an incomplete submission. The run's own resolved_config.yaml is then
    edited to redirect data_config.paths.sample_submission at a decoy
    SampleSubmission.csv engineered to match the tampered (incomplete)
    predictions exactly. A check that only asked "does resolved_config.yaml's
    own pointer agree with itself" would pass this. audit_run must instead
    resolve SampleSubmission.csv from the TRUSTED project_root for an
    official run, which this redirect cannot touch, so it still catches the
    real gap.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    test_predictions_path = result.run_dir / "test_predictions.csv"
    test_predictions = pd.read_csv(test_predictions_path)
    dropped_id = str(test_predictions["ID"].iloc[-1])
    tampered = test_predictions.iloc[:-1].copy()
    tampered.to_csv(test_predictions_path, index=False)

    real_sample_path = tmp_path / "data" / "raw" / "SampleSubmission.csv"
    real_sample = pd.read_csv(real_sample_path)
    decoy_dir = tmp_path / "attacker_shadow_sample"
    decoy_dir.mkdir(parents=True)
    decoy_sample_path = decoy_dir / "DecoySampleSubmission.csv"
    decoy = real_sample.loc[real_sample["ID"].astype(str) != dropped_id].copy()
    decoy.to_csv(decoy_sample_path, index=False)
    assert len(decoy) == len(real_sample) - 1  # sanity: decoy really is short one ID

    config_path = result.run_dir / "resolved_config.yaml"
    resolved = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    resolved["data_config"]["paths"]["sample_submission"] = str(decoy_sample_path)
    config_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert not audit_after.checks["test_predictions_match_sample_submission"]
    assert any(dropped_id in error for error in audit_after.errors)


# ---------------------------------------------------------------------------
# GATE-001 correction round 5: replaced round 3/4's "does this look
# official" heuristic (classify_data_gate/OFFICIAL_ONLY_PATH_KEYS) with an
# explicit, top-level data_config.data_mode field. Item 1 (missing/invalid
# mode must fail; an explicit "synthetic" is honored unconditionally, even
# for an otherwise-official-looking config), item 2 (an explicit "official"
# must still be internally consistent), and item 4 (the signed contract and
# the trusted SampleSubmission.csv are each read atomically on the audit
# side) are covered below.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Item 1a: an explicit data_mode: synthetic is authoritative over every
# other signal -- "the complete downgrade" of a config that is official in
# every OTHER respect.
# ---------------------------------------------------------------------------


def test_explicit_synthetic_mode_completely_downgrades_an_official_looking_config(tmp_path):
    """GATE-001 round 5, item 1 (the core new behavior): a config that is
    official in EVERY other respect -- human_gate.require_verified_contract
    true, all six required paths configured and pointing at real,
    previously-signed-off files -- is nonetheless treated as fully synthetic
    once data_mode is explicitly set to "synthetic". This is a deliberate
    reversal of round 3/4's "does this look official" heuristic, which would
    have fail-closed here (classify_data_gate's looks_official signal fires
    on human_gate true alone). An explicit data_mode is now authoritative
    over every other signal, closing off the "infer from paths/flag"
    question entirely. Train.csv is mutated to prove hash verification is
    not merely passing by coincidence -- it is never attempted at all.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    assert data_config["data_mode"] == "official"  # sanity: fixture default
    assert data_config["human_gate"]["require_verified_contract"] is True
    data_config["data_mode"] = "synthetic"
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")
    _mutate_csv_value(tmp_path / "data" / "raw" / "Train.csv")

    resolved = resolve_experiment_config(experiment_path)
    assert enforce_source_immutability(resolved) == {}

    result = run_experiment(experiment_path)
    metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["verified_source_hashes"] == {}

    audit = audit_run(result.run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
    assert audit.checks["source_immutability_verified"] is True


# ---------------------------------------------------------------------------
# Item 1b: missing or invalid data_mode must fail both the preflight and the
# audit -- synthetic is never the silent default.
# ---------------------------------------------------------------------------


def test_gate_blocks_when_data_mode_is_missing(tmp_path):
    """GATE-001 round 5, item 1: a config with no data_mode at all must
    block before a run directory is created -- synthetic must never be the
    silent default for a missing field, even for this fixture, which (aside
    from the removed data_mode) is a fully signed, official-looking config.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    del data_config["data_mode"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    with pytest.raises(PermissionError, match="data_mode"):
        run_experiment(experiment_path)

    runs_dir = tmp_path / "artifacts" / "runs"
    assert not runs_dir.exists() or not list(runs_dir.iterdir())


def test_gate_blocks_when_data_mode_is_invalid(tmp_path):
    """Companion to the test above: an invalid data_mode value (neither
    "official" nor "synthetic") must also block before a run directory is
    created -- "missing or invalid" both mean the same thing: no explicit,
    valid declaration to classify against.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["data_mode"] = "sandbox"
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    with pytest.raises(PermissionError, match="data_mode"):
        run_experiment(experiment_path)

    runs_dir = tmp_path / "artifacts" / "runs"
    assert not runs_dir.exists() or not list(runs_dir.iterdir())


def test_audit_fails_when_trusted_root_data_mode_is_missing(tmp_path):
    """Audit-side parity: a trusted project_root whose configs/data.yaml has
    no data_mode at all must fail the audit outright (data_mode_valid),
    exactly like a missing/unreadable trusted policy file -- even for a run
    that completed legitimately while data_mode was still present and valid.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    audit_before = audit_run(result.run_dir, project_root=tmp_path)
    assert audit_before.passed, audit_before.errors

    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    del data_config["data_mode"]
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    audit_after = audit_run(result.run_dir, project_root=tmp_path)
    assert not audit_after.passed
    assert audit_after.checks["data_mode_valid"] is False
    assert "source_immutability_verified" not in audit_after.checks


# ---------------------------------------------------------------------------
# Item 1c: a fresh fixture that declares ONLY data_mode: synthetic -- no
# human_gate section at all -- must run and audit cleanly end to end.
# ---------------------------------------------------------------------------


def _write_explicit_synthetic_project(tmp_path):
    """Minimal synthetic fixture (GATE-001 round 5, item 6): declares
    data_mode: synthetic explicitly and nothing else GATE-001-related -- no
    human_gate section, no official-only paths -- proving an explicit
    synthetic declaration is sufficient by itself.
    """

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
            "id": "explicit-synthetic-expanding-v1",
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
            "name": "explicit-synthetic-gate001",
            "hypothesis_id": "GATE-001",
            "hypothesis": "An explicit data_mode: synthetic runs end to end with no human_gate at all.",
            "acceptance": "Completes with verified_source_hashes == {} and a clean audit.",
            "seed": 4321,
            "max_runtime_minutes": 2,
        },
        "data_config": "data.yaml",
        "split_config": "split.yaml",
        "task": {"formulation": "residual", "target_column": "Target", "reference_column": "TWS_t"},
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
    return experiment_path


def test_explicit_synthetic_mode_runs_end_to_end_with_no_human_gate_at_all(tmp_path):
    """GATE-001 round 5, item 6: a fresh fixture that declares ONLY
    data_mode: synthetic -- no human_gate section, no official-only paths --
    must run and audit cleanly end to end, with zero hash verification
    attempted (verified_source_hashes == {}).
    """
    experiment_path = _write_explicit_synthetic_project(tmp_path)

    resolved = resolve_experiment_config(experiment_path)
    assert enforce_source_immutability(resolved) == {}

    result = run_experiment(experiment_path)
    metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert metadata["verified_source_hashes"] == {}

    audit = audit_run(result.run_dir, project_root=tmp_path)
    assert audit.passed, audit.errors
    assert audit.checks["source_immutability_verified"] is True


# ---------------------------------------------------------------------------
# Item 4: the signed contract and the trusted SampleSubmission.csv are each
# read exactly once on the audit side, atomically hashing/parsing the SAME
# in-memory bytes.
# ---------------------------------------------------------------------------


def test_read_text_with_hash_hashes_and_decodes_the_exact_same_bytes(tmp_path):
    """Direct, unit-level proof of read_text_with_hash's core contract
    (GATE-001 round 5, item 4), mirroring read_csv_with_hash's own test
    above: the returned hash is the SHA-256 of the exact bytes that
    produced the returned text, both derived from one read -- not a hash
    computed one way and text decoded another way that could silently
    drift apart.
    """
    _write_signed_project(tmp_path)
    contract_path = tmp_path / "docs" / "data_contract.md"
    direct_text = contract_path.read_text(encoding="utf-8")

    text, digest = read_text_with_hash(contract_path)

    assert digest == sha256_file(contract_path)
    assert text == direct_text


def test_audit_reads_trusted_contract_bytes_exactly_once(tmp_path, monkeypatch):
    """GATE-001 round 5, item 4: audit_run must read the signed contract's
    bytes exactly once for an official run -- deriving BOTH its own hash
    (the data/verification.yaml cross-check) and its parsed Source files
    table from that SAME in-memory copy, via read_text_with_hash, rather
    than a separate hash-only read (sha256_file) followed by a separate
    text-only read (the old parse_contract_source_hashes(path), which used
    Path.read_text()). Asserts the read-count invariant directly.

    GATE-001 correction round 6, item 3 ("strengthen tests to count every
    disk open, not only Path.read_bytes"): patches Path.open, not
    Path.read_bytes. sha256_file opens a path directly via Path.open("rb")
    and streams it in chunks -- it never calls Path.read_bytes() at all --
    so a Path.read_bytes()-only patch cannot see a stray sha256_file call
    against this same path; Path.open is the strictly lower-level choke
    point every one of read_text_with_hash/read_csv_with_hash/sha256_file
    ultimately goes through (Path.read_bytes() itself delegates to
    self.open()), so patching it catches all three uniformly.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    contract_path = (tmp_path / "docs" / "data_contract.md").resolve()

    original_open = Path.open
    open_counts: dict = {}

    def _counting_open(self, *args, **kwargs):
        if self.resolve() == contract_path:
            open_counts[contract_path] = open_counts.get(contract_path, 0) + 1
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _counting_open)

    audit = audit_run(result.run_dir, project_root=tmp_path)

    assert audit.passed, audit.errors
    assert open_counts.get(contract_path) == 1


def test_audit_reads_trusted_sample_submission_bytes_exactly_once(tmp_path, monkeypatch):
    """GATE-001 round 5, item 4: audit_run must read the trusted
    SampleSubmission.csv's bytes exactly once for an official run -- reused
    by test_predictions_match_sample_submission, the five-key hash loop's
    "sample_submission" case, AND (GATE-001 correction round 6, item 3) the
    general, best-effort available_source_hashes_match check's own
    "sample_submission" entry, via read_csv_with_hash, rather than each
    independently re-reading (via pd.read_csv or sha256_file) the same file.

    GATE-001 correction round 6, item 3 ("strengthen tests to count every
    disk open, not only Path.read_bytes"): patches Path.open, not
    Path.read_bytes -- catching sha256_file's direct Path.open("rb") calls
    too, which is exactly the gap that let available_source_hashes_match's
    former redundant sha256_file(sample_submission) read go undetected by
    this test before round 6: read_csv_with_hash's Path.read_bytes() call
    was the only one a Path.read_bytes()-only patch could ever see, so a
    second, independent sha256_file read of the identical path was already
    happening -- and already passing this test -- before round 6 closed it.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    sample_submission_path = (tmp_path / "data" / "raw" / "SampleSubmission.csv").resolve()

    original_open = Path.open
    open_counts: dict = {}

    def _counting_open(self, *args, **kwargs):
        if self.resolve() == sample_submission_path:
            open_counts[sample_submission_path] = open_counts.get(sample_submission_path, 0) + 1
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _counting_open)

    audit = audit_run(result.run_dir, project_root=tmp_path)

    assert audit.passed, audit.errors
    assert open_counts.get(sample_submission_path) == 1


# ---------------------------------------------------------------------------
# GATE-001 correction round 6: closed three further gaps independent review
# found in round 5's design.
#
# - _load_data resolved data_mode only AFTER already calling
#   enforce_data_verification unconditionally as its very first statement,
#   so a synthetic config's (irrelevant) human_gate state could still make
#   it raise, or perform real verification work, for a field data_mode:
#   synthetic says is irrelevant (item 1).
# - enforce_source_immutability and _load_data each independently read the
#   signed contract's bytes TWICE (once via enforce_data_verification's own
#   sha256_file, once via a separate parse_contract_source_hashes call) --
#   4 total contract reads across one official run_experiment call. A new
#   shared helper, _verify_and_parse_contract, makes EACH call site's own
#   read atomic (one read_text_with_hash call, deriving both the
#   verification.yaml hash-check and the parsed Source files table from
#   that SAME text), bringing the total down to 2 -- one per call site, by
#   design, never collapsed to 1: the two call sites verify at two
#   genuinely different moments, closing a swap-and-restore window between
#   them a single shared read could not (item 2).
# - audit.py's general, best-effort available_source_hashes_match check
#   independently re-hashed the run's own claimed sample_submission path via
#   sha256_file even when it resolved to the SAME file as the trusted
#   SampleSubmission.csv already read atomically elsewhere in the same
#   audit_run call -- a redundant read the two read-count tests above did
#   not catch before this round, because they patched only
#   Path.read_bytes(), and sha256_file opens a path directly via
#   Path.open("rb") without ever calling Path.read_bytes() (item 3).
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Item 1: _load_data must resolve data_mode FIRST and skip human/contract
# verification completely for synthetic -- not merely happen to pass it
# because an (irrelevant) human_gate/verification.yaml state is separately
# valid.
# ---------------------------------------------------------------------------


def test_load_data_never_inspects_human_gate_for_a_synthetic_config(tmp_path):
    """GATE-001 round 6, item 1: a config declaring data_mode: synthetic but
    carrying a deliberately MALFORMED human_gate (not a mapping at all) must
    still load successfully through _load_data -- proving human_gate is
    never inspected for a synthetic config, rather than merely happening to
    be valid whenever it is inspected.

    Before round 6, _load_data called enforce_data_verification(resolved)
    unconditionally as its very first statement, before data_mode was even
    looked at. enforce_data_verification's first real check is
    `isinstance(resolved.data.get("human_gate", {}), Mapping)`, so this
    exact fixture would have raised TypeError under the old code, even
    though data_mode: synthetic says human_gate is irrelevant.
    test_explicit_synthetic_mode_completely_downgrades_an_official_looking_config
    (round 5) does not catch this gap: it flips data_mode to synthetic but
    leaves human_gate fully valid, so the old unconditional call succeeded
    silently there instead of visibly misbehaving.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    data_config["data_mode"] = "synthetic"
    data_config["human_gate"] = "not-a-mapping"
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    resolved = resolve_experiment_config(experiment_path)

    assert enforce_source_immutability(resolved) == {}

    data, verified = experiment_module._load_data(resolved)

    assert verified == {}
    assert len(data.train) > 0
    assert len(data.test) > 0


def test_load_data_still_enforces_human_gate_for_an_official_config(tmp_path):
    """Companion to the test above, proving item 1's fix is a genuine gate
    on data_mode, not an accidental removal of verification: an OFFICIAL
    config with the SAME malformed human_gate must still raise from
    _load_data, exactly as enforce_data_verification always raised for a
    malformed human_gate.
    """
    experiment_path = _write_signed_project(tmp_path)
    data_config_path = tmp_path / "configs" / "data.yaml"
    data_config = yaml.safe_load(data_config_path.read_text(encoding="utf-8"))
    assert data_config["data_mode"] == "official"  # sanity: fixture default
    data_config["human_gate"] = "not-a-mapping"
    data_config_path.write_text(yaml.safe_dump(data_config), encoding="utf-8")

    resolved = resolve_experiment_config(experiment_path)

    with pytest.raises(TypeError, match="human_gate"):
        experiment_module._load_data(resolved)


# ---------------------------------------------------------------------------
# Item 2: enforce_source_immutability and _load_data must each read the
# signed contract's bytes exactly once per call (via the shared
# _verify_and_parse_contract helper), and a full run_experiment call must
# read it exactly TWICE in total -- never four times, and never collapsed to
# one shared read across both call sites.
# ---------------------------------------------------------------------------


def _count_path_opens(monkeypatch, target_path):
    """Patch Path.open to count real opens of target_path.

    Path.open is the choke point GATE-001 correction round 6, item 3
    established: it catches sha256_file's direct Path.open("rb") calls AND
    read_csv_with_hash's/read_text_with_hash's Path.read_bytes() calls,
    since Path.read_bytes() itself delegates to self.open() internally --
    strictly more thorough than patching Path.read_bytes() alone.
    """

    original_open = Path.open
    open_counts: dict = {}

    def _counting_open(self, *args, **kwargs):
        if self.resolve() == target_path:
            open_counts[target_path] = open_counts.get(target_path, 0) + 1
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _counting_open)
    return open_counts


def test_enforce_source_immutability_reads_contract_bytes_exactly_once(tmp_path, monkeypatch):
    """GATE-001 round 6, item 2: enforce_source_immutability's own contract
    verification (Step 1) must read the signed contract's bytes exactly
    once, via _verify_and_parse_contract's single read_text_with_hash call
    -- never enforce_data_verification's separate sha256_file(path) call
    followed by a separate parse_contract_source_hashes(path) call.
    """
    experiment_path = _write_signed_project(tmp_path)
    resolved = resolve_experiment_config(experiment_path)
    contract_path = (tmp_path / "docs" / "data_contract.md").resolve()
    open_counts = _count_path_opens(monkeypatch, contract_path)

    verified = enforce_source_immutability(resolved)

    assert set(verified) == set(FIVE_KEYS)
    assert open_counts.get(contract_path) == 1


def test_load_data_reads_contract_bytes_exactly_once(tmp_path, monkeypatch):
    """GATE-001 round 6, item 2: _load_data's own contract verification must
    also read the signed contract's bytes exactly once, via the SAME
    _verify_and_parse_contract helper enforce_source_immutability uses --
    called independently here (bypassing enforce_source_immutability
    entirely) to prove _load_data's own read is atomic by itself, not only
    when the preflight happens to run first.
    """
    experiment_path = _write_signed_project(tmp_path)
    resolved = resolve_experiment_config(experiment_path)
    contract_path = (tmp_path / "docs" / "data_contract.md").resolve()
    open_counts = _count_path_opens(monkeypatch, contract_path)

    data, verified = experiment_module._load_data(resolved)

    assert set(verified) == set(FIVE_KEYS)
    assert len(data.train) > 0
    assert open_counts.get(contract_path) == 1


def test_run_experiment_reads_contract_bytes_exactly_twice_total(tmp_path, monkeypatch):
    """GATE-001 round 6, item 2: across one full, unmutated official
    run_experiment call, the signed contract must be read from disk exactly
    TWICE in total -- once by enforce_source_immutability's preflight, once
    by _load_data's atomic load. Never four times (the pre-round-6 count:
    two independent reads at EACH of the two call sites) and never
    collapsed to one shared read across both, which would remove the
    deliberate security property that the two call sites verify the
    contract at two genuinely different moments -- preflight, before a run
    directory exists, and load time, immediately before the bytes are fit
    -- closing a swap-and-restore window between them that a single
    combined read could not.
    """
    experiment_path = _write_signed_project(tmp_path)
    contract_path = (tmp_path / "docs" / "data_contract.md").resolve()
    open_counts = _count_path_opens(monkeypatch, contract_path)

    result = run_experiment(experiment_path)

    metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["status"] == "completed"
    assert open_counts.get(contract_path) == 2


# ---------------------------------------------------------------------------
# Item 3: audit.py's general, best-effort available_source_hashes_match
# check must reuse the trusted SampleSubmission.csv hash already read
# atomically elsewhere in the same audit_run call, when a run's own claimed
# path for that key resolves to the same file -- never a second, independent
# sha256_file read of it -- while still correctly detecting a genuine
# mismatch when one exists.
# ---------------------------------------------------------------------------


def test_audit_available_source_hashes_match_reuses_trusted_sample_submission_hash(tmp_path, monkeypatch):
    """GATE-001 round 6, item 3: for an official run whose own claimed
    sample_submission path resolves to the same file as the trusted
    SampleSubmission.csv, available_source_hashes_match must reuse the hash
    already read atomically above (for
    test_predictions_match_sample_submission and the five-key loop) rather
    than a second, independent sha256_file read of the identical path.
    Asserts the read-count invariant directly, via the same Path.open
    choke point the two read-count tests above use.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    metadata = json.loads((result.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert "sample_submission" in metadata["source_hashes"]
    sample_submission_path = (tmp_path / "data" / "raw" / "SampleSubmission.csv").resolve()
    open_counts = _count_path_opens(monkeypatch, sample_submission_path)

    audit = audit_run(result.run_dir, project_root=tmp_path)

    assert audit.passed, audit.errors
    assert audit.checks["available_source_hashes_match"] is True
    assert open_counts.get(sample_submission_path) == 1


def test_audit_available_source_hashes_match_still_detects_a_real_mismatch(tmp_path):
    """Companion to the test above, proving item 3's reuse is not a
    disguised skip of the check: a run whose OWN metadata.json claims a
    bogus sample_submission hash (the actual on-disk file is unchanged)
    must still fail available_source_hashes_match, exactly as it would
    before the reuse -- the trusted hash is compared against the run's
    self-reported hash either way, only the SOURCE of the "current" hash
    changed (a cached in-memory value instead of a fresh disk read), not the
    comparison itself.
    """
    experiment_path = _write_signed_project(tmp_path)
    result = run_experiment(experiment_path)
    metadata_path = result.run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["source_hashes"]["sample_submission"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    audit = audit_run(result.run_dir, project_root=tmp_path)

    assert not audit.passed
    assert audit.checks["available_source_hashes_match"] is False
    assert any("sample_submission" in error for error in audit.errors)
