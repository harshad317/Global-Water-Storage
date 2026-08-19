"""Tests for freezing and verifying the VAL-001 primary validation split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from drought_forecast.config import load_yaml
from drought_forecast.split_freeze import (
    ASSIGNMENT_COLUMNS,
    SplitFreezeError,
    assignments_signature,
    build_validation_assignments,
    freeze_primary_split,
    frozen_split_problems,
    geometry_from_split_config,
    load_frozen_assignments,
    verify_frozen_split,
)

REAL_TRAIN_CSV = Path(__file__).resolve().parents[1] / "data" / "raw" / "Train.csv"
REAL_SPLIT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "split_primary.yaml"

# 6 cells x 24 consecutive months (2000-01 .. 2001-12); minimum_train_steps=16
# + validation_steps=4 * n_splits=2 = 24 exactly, so folds partition every
# month with none left over -- mirrors the real frozen split's own exact
# partition (84 + 18*3 = 138) at a much smaller, fast-to-test scale.
_CELLS = [(-10.0, 20.0), (-10.0, 40.0), (10.0, 20.0), (10.0, 40.0), (30.0, -10.0), (30.0, 10.0)]


def _synthetic_train(months: int = 24, shuffle_seed=None) -> pd.DataFrame:
    rows = []
    for month_offset in range(months):
        timestamp = pd.Timestamp("2000-01-01") + pd.DateOffset(months=month_offset)
        for latitude, longitude in _CELLS:
            rows.append(
                {
                    "sample_id": f"{timestamp.strftime('%Y%m%d')}_{latitude:g}_{longitude:g}",
                    "time": timestamp.strftime("%Y-%m-%d"),
                    "lat": latitude,
                    "lon": longitude,
                    "TWS_t": float(month_offset) + latitude / 1000.0,
                    "target": float(month_offset) + 1.0,
                }
            )
    frame = pd.DataFrame(rows)
    if shuffle_seed is not None:
        frame = frame.sample(frac=1.0, random_state=shuffle_seed).reset_index(drop=True)
    return frame


_SYNTHETIC_GEOMETRY = {
    "split": {
        "id": "synthetic_expanding_2fold_v1",
        "strategy": "expanding_time",
        "n_splits": 2,
        "time_column": "time",
        "id_column": "sample_id",
        "validation_steps": 4,
        "minimum_train_steps": 16,
        "gap_steps": 0,
    }
}


def _write_synthetic_project(tmp_path: Path, months: int = 24, shuffle_seed=None):
    train = _synthetic_train(months=months, shuffle_seed=shuffle_seed)
    train_path = tmp_path / "Train.csv"
    train.to_csv(train_path, index=False)
    split_config_path = tmp_path / "split.yaml"
    split_config_path.write_text(yaml.safe_dump(_SYNTHETIC_GEOMETRY), encoding="utf-8")
    return train_path, split_config_path


# ---------------------------------------------------------------------------
# geometry parsing
# ---------------------------------------------------------------------------


def test_geometry_requires_explicit_fields_not_auto() -> None:
    with pytest.raises(SplitFreezeError, match="time_column"):
        geometry_from_split_config(
            {"split": {"id": "x", "n_splits": 2, "time_column": "auto", "validation_steps": 1, "minimum_train_steps": 1}}
        )
    with pytest.raises(SplitFreezeError, match="validation_steps"):
        geometry_from_split_config(
            {"split": {"id": "x", "n_splits": 2, "time_column": "time", "validation_steps": "auto", "minimum_train_steps": 1}}
        )


def test_geometry_matches_the_real_frozen_split_config() -> None:
    if not REAL_SPLIT_CONFIG.is_file():
        pytest.skip("real configs/split_primary.yaml is not present")
    geometry = geometry_from_split_config(load_yaml(REAL_SPLIT_CONFIG))
    assert geometry.split_id == "expanding_time_18origins_3fold_v1"
    assert geometry.n_splits == 3
    assert geometry.validation_steps == 18
    assert geometry.minimum_train_steps == 84
    assert geometry.gap_steps == 0
    assert geometry.time_column == "time"
    assert geometry.id_column == "sample_id"


# ---------------------------------------------------------------------------
# chronology, disjoint IDs, exact fold geometry
# ---------------------------------------------------------------------------


def test_build_validation_assignments_is_chronological_and_disjoint() -> None:
    train = _synthetic_train()
    geometry = geometry_from_split_config(_SYNTHETIC_GEOMETRY)
    assignments, fold_summaries = build_validation_assignments(train, geometry)

    assert list(assignments.columns) == ASSIGNMENT_COLUMNS
    assert len(fold_summaries) == 2
    # 6 cells x 4 validation months x 2 folds = 48 validation rows total.
    assert len(assignments) == 48
    assert assignments["ID"].duplicated().sum() == 0

    for fold, summary in enumerate(fold_summaries):
        assert summary["fold"] == fold
        assert summary["train_through"] < summary["validation_start"]
        fold_rows = assignments.loc[assignments["fold"] == fold]
        assert (fold_rows["validation_time"] >= summary["validation_start"]).all()
        assert (fold_rows["validation_time"] <= summary["validation_end"]).all()

    # Fold 0's validation window ends immediately before fold 1's begins
    # (24 months split 16/4/4 with no gap) -- exercise the exact boundary.
    # Months run 2000-01 (offset 0) .. 2001-12 (offset 23); fold 0 trains on
    # offsets [0, 16) (2000-01 .. 2001-04) and validates on [16, 20)
    # (2001-05 .. 2001-08); fold 1 validates on [20, 24) (2001-09 .. 2001-12).
    assert fold_summaries[0]["validation_end"] == "2001-08-01"
    assert fold_summaries[1]["validation_start"] == "2001-09-01"
    assert fold_summaries[0]["train_through"] == "2001-04-01"


def test_masked_counts_match_direct_per_fold_simulation() -> None:
    """Exercise the specific 1-unmasked + 3-masked-per-cell pattern the
    fixture is designed to produce, and cross-check against the standalone
    availability module used independently in tests/test_availability.py."""

    train = _synthetic_train()
    geometry = geometry_from_split_config(_SYNTHETIC_GEOMETRY)
    assignments, fold_summaries = build_validation_assignments(train, geometry)

    for summary in fold_summaries:
        # Each fold: 6 cells, 4 validation months; only the fold's very first
        # validation month can lack a same-fold predecessor.
        assert summary["masked_rows"] == 6 * 3
        assert summary["visible_rows"] == 6 * 1
        assert summary["masked_rows"] + summary["visible_rows"] == summary["validation_rows"]

    # Fold 1's first validation month must be UNMASKED even though a
    # matching cell exists one month earlier in fold 0 -- proves per-fold
    # scoping, not a global lookup (see test_availability.py for the
    # focused version of this property).
    fold_1_first_month = assignments.loc[
        (assignments["fold"] == 1) & (assignments["validation_time"] == fold_summaries[1]["validation_start"])
    ]
    assert len(fold_1_first_month) == 6
    assert not fold_1_first_month["simulated_tws_t_masked"].any()


# ---------------------------------------------------------------------------
# deterministic freezing / row-order invariance
# ---------------------------------------------------------------------------


def test_freezing_the_same_input_twice_is_byte_identical() -> None:
    train = _synthetic_train()
    geometry = geometry_from_split_config(_SYNTHETIC_GEOMETRY)
    first, _ = build_validation_assignments(train, geometry)
    second, _ = build_validation_assignments(train.copy(), geometry)
    assert assignments_signature(first) == assignments_signature(second)
    pd.testing.assert_frame_equal(first, second)


def test_freeze_is_invariant_to_input_row_order(tmp_path: Path) -> None:
    geometry = geometry_from_split_config(_SYNTHETIC_GEOMETRY)
    ordered = _synthetic_train(shuffle_seed=None)
    shuffled = _synthetic_train(shuffle_seed=13)
    assert not ordered["sample_id"].equals(shuffled["sample_id"])  # sanity: genuinely reordered

    ordered_assignments, _ = build_validation_assignments(ordered, geometry)
    shuffled_assignments, _ = build_validation_assignments(shuffled, geometry)

    assert assignments_signature(ordered_assignments) == assignments_signature(shuffled_assignments)
    pd.testing.assert_frame_equal(ordered_assignments, shuffled_assignments)


def test_freeze_cli_end_to_end_and_refuses_silent_overwrite(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    output_dir = tmp_path / "frozen"

    manifest = freeze_primary_split(
        train_path=train_path,
        split_config_path=split_config_path,
        output_dir=output_dir,
        project_root=tmp_path,
    )
    assert manifest.status == "frozen"
    assert (output_dir / "manifest.yaml").is_file()
    assert (output_dir / "validation_assignments.csv").is_file()
    assert manifest.totals["validation_rows"] == 48
    assert manifest.totals["train_rows"] == len(pd.read_csv(train_path))

    with pytest.raises(FileExistsError):
        freeze_primary_split(
            train_path=train_path,
            split_config_path=split_config_path,
            output_dir=output_dir,
            project_root=tmp_path,
        )

    # force=True legitimately replaces it.
    second = freeze_primary_split(
        train_path=train_path,
        split_config_path=split_config_path,
        output_dir=output_dir,
        project_root=tmp_path,
        force=True,
    )
    assert second.assignment_hash == manifest.assignment_hash


def test_verify_passes_for_a_freshly_frozen_unmodified_artifact(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    output_dir = tmp_path / "frozen"
    freeze_primary_split(
        train_path=train_path,
        split_config_path=split_config_path,
        output_dir=output_dir,
        project_root=tmp_path,
    )
    split_config = load_yaml(split_config_path)
    manifest = verify_frozen_split(output_dir, train_path=train_path, split_config=split_config)
    assert manifest.status == "frozen"

    loaded = load_frozen_assignments(output_dir)
    assert list(loaded.columns) == ASSIGNMENT_COLUMNS
    assert len(loaded) == 48


# ---------------------------------------------------------------------------
# STOP CONDITIONS: missing / provisional / stale / tampered / semantically
# different / cannot be reproduced
# ---------------------------------------------------------------------------


def test_verify_reports_missing_artifact(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    split_config = load_yaml(split_config_path)
    problems = frozen_split_problems(
        tmp_path / "does_not_exist", train_path=train_path, split_config=split_config
    )
    assert any("missing" in problem.lower() for problem in problems)
    with pytest.raises(SplitFreezeError):
        verify_frozen_split(tmp_path / "does_not_exist", train_path=train_path, split_config=split_config)


def test_verify_reports_provisional_status(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    output_dir = tmp_path / "frozen"
    freeze_primary_split(
        train_path=train_path, split_config_path=split_config_path, output_dir=output_dir, project_root=tmp_path
    )
    manifest_path = output_dir / "manifest.yaml"
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    payload["status"] = "draft"
    manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    split_config = load_yaml(split_config_path)
    problems = frozen_split_problems(output_dir, train_path=train_path, split_config=split_config)
    assert any("provisional" in problem.lower() or "draft" in problem.lower() for problem in problems)


def test_verify_reports_stale_artifact_when_train_changes(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    output_dir = tmp_path / "frozen"
    freeze_primary_split(
        train_path=train_path, split_config_path=split_config_path, output_dir=output_dir, project_root=tmp_path
    )

    # Value-only mutation: change one TWS_t cell, same schema/shape.
    train = pd.read_csv(train_path)
    train.loc[0, "TWS_t"] = train.loc[0, "TWS_t"] + 100.0
    train.to_csv(train_path, index=False)

    split_config = load_yaml(split_config_path)
    problems = frozen_split_problems(output_dir, train_path=train_path, split_config=split_config)
    assert any("stale" in problem.lower() or "changed since" in problem.lower() for problem in problems)


def test_verify_reports_tampered_assignments(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    output_dir = tmp_path / "frozen"
    freeze_primary_split(
        train_path=train_path, split_config_path=split_config_path, output_dir=output_dir, project_root=tmp_path
    )

    assignments_path = output_dir / "validation_assignments.csv"
    assignments = pd.read_csv(assignments_path)
    # Flip one boolean value without touching the manifest's recorded hash.
    flip_at = assignments.index[0]
    assignments.loc[flip_at, "simulated_tws_t_masked"] = not bool(
        assignments.loc[flip_at, "simulated_tws_t_masked"]
    )
    assignments.to_csv(assignments_path, index=False)

    split_config = load_yaml(split_config_path)
    problems = frozen_split_problems(output_dir, train_path=train_path, split_config=split_config)
    assert any("tamper" in problem.lower() for problem in problems)


def test_verify_reports_semantically_different_configured_split(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    output_dir = tmp_path / "frozen"
    freeze_primary_split(
        train_path=train_path, split_config_path=split_config_path, output_dir=output_dir, project_root=tmp_path
    )

    different_geometry = yaml.safe_load(split_config_path.read_text(encoding="utf-8"))
    different_geometry["split"]["n_splits"] = 3
    problems = frozen_split_problems(output_dir, train_path=train_path, split_config=different_geometry)
    assert any("semantically different" in problem.lower() for problem in problems)


def test_verify_reports_cannot_reproduce_a_self_consistently_forged_artifact(tmp_path: Path) -> None:
    """A CSV edited AND re-hashed to match (so the tamper check alone would
    pass) must still be caught by live re-derivation from Train + code."""

    train_path, split_config_path = _write_synthetic_project(tmp_path)
    output_dir = tmp_path / "frozen"
    freeze_primary_split(
        train_path=train_path, split_config_path=split_config_path, output_dir=output_dir, project_root=tmp_path
    )

    assignments_path = output_dir / "validation_assignments.csv"
    assignments = pd.read_csv(assignments_path)
    flip_at = assignments.index[0]
    assignments.loc[flip_at, "simulated_tws_t_masked"] = not bool(
        assignments.loc[flip_at, "simulated_tws_t_masked"]
    )
    assignments = assignments.sort_values(["fold", "ID"], kind="mergesort").reset_index(drop=True)
    assignments.to_csv(assignments_path, index=False, lineterminator="\n")

    manifest_path = output_dir / "manifest.yaml"
    payload = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    payload["assignment_hash"] = assignments_signature(assignments)  # forged, self-consistent
    manifest_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    split_config = load_yaml(split_config_path)
    problems = frozen_split_problems(output_dir, train_path=train_path, split_config=split_config)
    assert not any("tamper" in problem.lower() for problem in problems), (
        "the forged hash must pass the tamper check by construction"
    )
    assert any("reproduc" in problem.lower() for problem in problems)


def test_raw_train_file_is_never_modified_by_freezing_or_verifying(tmp_path: Path) -> None:
    train_path, split_config_path = _write_synthetic_project(tmp_path)
    before = train_path.read_bytes()
    output_dir = tmp_path / "frozen"

    freeze_primary_split(
        train_path=train_path, split_config_path=split_config_path, output_dir=output_dir, project_root=tmp_path
    )
    after_freeze = train_path.read_bytes()
    assert after_freeze == before

    split_config = load_yaml(split_config_path)
    verify_frozen_split(output_dir, train_path=train_path, split_config=split_config)
    after_verify = train_path.read_bytes()
    assert after_verify == before


# ---------------------------------------------------------------------------
# Exact real-data geometry (guarded: only runs where data/raw/Train.csv exists)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_TRAIN_CSV.is_file(), reason="real data/raw/Train.csv is not present in this environment")
def test_real_frozen_split_matches_the_mission_fold_table() -> None:
    geometry = geometry_from_split_config(load_yaml(REAL_SPLIT_CONFIG))
    train = pd.read_csv(REAL_TRAIN_CSV, usecols=["sample_id", "time", "lat", "lon", "TWS_t"], low_memory=False)
    assignments, fold_summaries = build_validation_assignments(train, geometry)

    assert len(train) == 2154021
    assert pd.to_datetime(train["time"]).nunique() == 138

    expected = [
        {"train_through": "2009-09-01", "train_rows": 1311187, "validation_start": "2009-10-01", "validation_end": "2011-05-01", "validation_rows": 280836},
        {"train_through": "2011-05-01", "train_rows": 1592023, "validation_start": "2011-08-01", "validation_end": "2013-07-01", "validation_rows": 280936},
        {"train_through": "2013-07-01", "train_rows": 1872959, "validation_start": "2013-11-01", "validation_end": "2015-08-01", "validation_rows": 281062},
    ]
    assert len(fold_summaries) == 3
    for summary, want in zip(fold_summaries, expected):
        assert summary["train_through"] == want["train_through"]
        assert summary["train_rows"] == want["train_rows"]
        assert summary["validation_start"] == want["validation_start"]
        assert summary["validation_end"] == want["validation_end"]
        assert summary["validation_rows"] == want["validation_rows"]

    assert len(assignments) == 280836 + 280936 + 281062 == 842834
    assert assignments["ID"].duplicated().sum() == 0

    # gap_steps=0 evidence: Train's last month is exactly one calendar month
    # before the real Test set's first origin (2015-09), so the boundary
    # this frozen split's last fold ends on (2015-08) has zero artificial gap.
    assert pd.to_datetime(train["time"]).max().strftime("%Y-%m-%d") == "2015-08-01"


# ---------------------------------------------------------------------------
# BASE-005 reconciliation, v2 migration regression: exercise whatever
# artifact configs/split_primary.yaml's frozen_dir ACTUALLY points to right
# now, through the real production call path (resolve_experiment_config +
# enforce_frozen_split, exactly what run_experiment calls before doing
# anything else) -- not a hardcoded directory name. A synthetic fixture using
# a fabricated frozen_dir/manifest can never catch a real, on-disk artifact
# drifting out of the format the current split_freeze.py expects: that
# exact failure mode (frozen_dir pointing at a legacy manifest.json/
# ID-first-column artifact the canonical loader cannot read) shipped
# undetected in this repo's real artifacts/splits/expanding_time_18origins_
# 3fold_v1 until this test was added, precisely because every other test
# freezes its own fixture with the CURRENT code -- it can't reproduce
# "the configured artifact was frozen by an older version of this code".
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_TRAIN_CSV.is_file(), reason="real data/raw/Train.csv is not present in this environment")
def test_the_actually_configured_frozen_split_artifact_verifies_clean() -> None:
    """Regression for the BASE-005 v1->v2 migration: whatever directory
    configs/split_primary.yaml's frozen_dir currently names must be a real,
    canonical-format artifact that verify_frozen_split (and therefore
    enforce_frozen_split, and therefore every official recursive run) can
    actually load -- not a stale/legacy/differently-formatted one."""

    from drought_forecast.experiment import enforce_frozen_split, resolve_experiment_config

    configs_dir = REAL_SPLIT_CONFIG.parent
    candidate_configs = [
        configs_dir / "032_recursive_lgbm_residual.yaml",
        configs_dir / "031_recursive_ridge_residual.yaml",
        configs_dir / "030_recursive_persistence.yaml",
    ]
    experiment_config_path = next((p for p in candidate_configs if p.is_file()), None)
    if experiment_config_path is None:
        pytest.skip("no real BASE-005 experiment config found alongside configs/split_primary.yaml")

    split_section = load_yaml(REAL_SPLIT_CONFIG)["split"]
    frozen_dir = (REAL_SPLIT_CONFIG.parent / str(split_section["frozen_dir"])).resolve()
    # Deliberately NOT a skip: real data/raw/Train.csv is present in this
    # environment (guarded by this test's own module-level skipif), so a
    # missing configured artifact here is a genuine, actionable failure --
    # e.g. configs/split_primary.yaml's frozen_dir was repointed at a new
    # version that was never actually frozen on this machine. Skipping would
    # silently hide exactly that mistake; only the absence of real raw data
    # (checked above, before this line is ever reached) is a legitimate
    # reason to skip this test.
    assert frozen_dir.is_dir(), (
        f"configs/split_primary.yaml's configured frozen_dir {frozen_dir} does not "
        "exist, but real data/raw/Train.csv IS present in this environment -- run "
        "`PYTHONPATH=src python scripts/freeze_split.py freeze --train "
        "data/raw/Train.csv --split-config configs/split_primary.yaml --output "
        f"{frozen_dir} --project-root .` to freeze it, then re-run this test."
    )

    resolved = resolve_experiment_config(experiment_config_path)
    manifest = enforce_frozen_split(resolved)

    assert manifest, "enforce_frozen_split returned no manifest for a declared frozen_dir"
    assert manifest["status"] == "frozen"
    assert manifest["totals"]["validation_rows"] == 842_834
    assert manifest["totals"]["masked_rows"] == 700_620
    assert manifest["totals"]["visible_rows"] == 142_214
    assert manifest["train_hash"] == "97ff1912b35871574a01900c24a792a9a418653e87f01dccc1788c6838d94b1f"

    # Also exercise the artifact-format contract directly: this is exactly
    # the file layout/column order a legacy pre-migration artifact violates.
    manifest_path = frozen_dir / "manifest.yaml"
    assignments_path = frozen_dir / "validation_assignments.csv"
    assert manifest_path.is_file(), f"canonical manifest.yaml missing at {frozen_dir}"
    assert assignments_path.is_file(), f"validation_assignments.csv missing at {frozen_dir}"
    header = pd.read_csv(assignments_path, nrows=0).columns.tolist()
    assert header == ASSIGNMENT_COLUMNS, (
        f"configured artifact's assignment columns {header} do not match the "
        f"canonical fold-first order {ASSIGNMENT_COLUMNS}"
    )
