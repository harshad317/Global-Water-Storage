from __future__ import annotations

import pytest
import yaml

from drought_forecast.data import sha256_file
from drought_forecast.experiment import ResolvedExperimentConfig, enforce_data_verification


def _resolved(tmp_path, status="unverified"):
    configs = tmp_path / "configs"
    data_dir = tmp_path / "data"
    docs = tmp_path / "docs"
    configs.mkdir()
    data_dir.mkdir()
    docs.mkdir()
    contract = docs / "data_contract.md"
    contract.write_text("# Reviewed contract\n", encoding="utf-8")
    verification = {
        "status": status,
        "reviewer": "human" if status == "verified" else None,
        "reviewed_at": "2026-08-12" if status == "verified" else None,
        "contract_sha256": sha256_file(contract) if status == "verified" else None,
    }
    (data_dir / "verification.yaml").write_text(
        yaml.safe_dump(verification), encoding="utf-8"
    )
    data_config_path = configs / "data.yaml"
    return ResolvedExperimentConfig(
        experiment_path=configs / "experiment.yaml",
        experiment={},
        data_path=data_config_path,
        data={
            "paths": {"data_contract": "../docs/data_contract.md"},
            "human_gate": {
                "require_verified_contract": True,
                "verification_file": "../data/verification.yaml",
                "accepted_status": "verified",
            },
        },
        split_path=configs / "split.yaml",
        split={},
    )


def test_data_gate_rejects_unverified_contract(tmp_path):
    resolved = _resolved(tmp_path, status="unverified")
    with pytest.raises(PermissionError, match="not human-verified"):
        enforce_data_verification(resolved)


def test_data_gate_accepts_matching_human_review(tmp_path):
    resolved = _resolved(tmp_path, status="verified")
    enforce_data_verification(resolved)


def test_data_gate_invalidates_approval_when_contract_changes(tmp_path):
    resolved = _resolved(tmp_path, status="verified")
    contract = tmp_path / "docs" / "data_contract.md"
    contract.write_text("# Changed after review\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="changed after approval"):
        enforce_data_verification(resolved)
