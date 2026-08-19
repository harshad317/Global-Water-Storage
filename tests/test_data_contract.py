"""Focused regression tests for the DATA-001 inspector correction.

DATA-001 (see TASKS.md) ran ``scripts/inspect_data.py`` against the real
official files and produced the current ``docs/data_contract.md``. Auditing
that run found that the tolerant inspector (``inspect_competition_data``)
silently stopped collecting warnings after the first structural problem, gave
an intentionally test-only column (``TWS_t_masked``) the same generic
treatment as accidental schema drift, and never hashed two of the five
official downloads. Every test below is a regression pin for one of those
findings, built from fixtures shaped like the *real* discovered schema
(``sample_id``/lowercase ``target`` in Train; ``ID`` in Test/Sample;
``TWS_t_masked`` extra-in-test) rather than the idealized ``ID``/``Target``
names used elsewhere in the test suite.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import pytest

from drought_forecast.data import inspect_competition_data, load_competition_data
from drought_forecast.schema import SchemaError


def _real_shaped_frames() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train/Test/Sample fixtures using the exact column names and the
    TWS_t / TWS_t_masked relationship recorded in docs/data_contract.md."""

    def spei(n: int, offset: float = 0.0):
        return {f"SPEI_{h}_t": [0.1 * i + offset for i in range(n)] for h in ("01", "03", "06", "12")}

    train = pd.DataFrame(
        {
            "sample_id": [f"tr_{i}" for i in range(4)],
            "time": ["2002-05-01", "2002-06-01", "2002-07-01", "2002-08-01"],
            "lat": [10.5, 11.5, 12.5, 13.5],
            "lon": [20.5, 21.5, 22.5, 23.5],
            "TWS_t": [1.0, 2.0, 3.0, 4.0],
            **spei(4),
            "SOIL_MOISTURE_t": [0.3, 0.31, 0.32, 0.33],
            "month_sin": [0.1, 0.2, 0.3, 0.4],
            "month_cos": [0.9, 0.8, 0.7, 0.6],
            "target": [1.1, 2.1, 3.1, 4.1],
        }
    )
    test = pd.DataFrame(
        {
            "ID": [f"te_{i}" for i in range(4)],
            "time": ["2015-09-01", "2015-10-01", "2015-11-01", "2015-12-01"],
            "lat": [10.5, 11.5, 12.5, 13.5],
            "lon": [20.5, 21.5, 22.5, 23.5],
            "TWS_t": [1.5, None, 3.5, None],
            **spei(4, offset=0.5),
            "SOIL_MOISTURE_t": [0.34, 0.35, 0.36, 0.37],
            "month_sin": [0.5, 0.6, 0.7, 0.8],
            "month_cos": [0.5, 0.4, 0.3, 0.2],
            "TWS_t_masked": [False, True, False, True],
        }
    )
    sample = pd.DataFrame({"ID": test["ID"].to_numpy(), "Target": [0] * 4})
    return train, test, sample


def _write_csvs(tmp_path: Path, train, test, sample) -> Tuple[Path, Path, Path]:
    train_path = tmp_path / "Train.csv"
    test_path = tmp_path / "Test.csv"
    sample_path = tmp_path / "SampleSubmission.csv"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    sample.to_csv(sample_path, index=False)
    return train_path, test_path, sample_path


def test_inspector_collects_independent_problems_in_one_pass(tmp_path: Path) -> None:
    """Before this fix: injecting a second, unrelated problem (a duplicate
    Sample-submission ID) alongside the existing TWS_t_masked mismatch added
    ZERO new warnings, because ``validate_competition_data`` raised on the
    first problem and ``inspect_competition_data`` only kept that one
    message. Both problems must now be visible in the same run."""

    train, test, sample = _real_shaped_frames()
    sample = sample.copy()
    sample.loc[1, "ID"] = sample.loc[0, "ID"]  # second, independent problem
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    has_feature_mismatch = any("TWS_t_masked" in w and "not present in Train" in w for w in result.warnings)
    has_duplicate = any("duplicate IDs" in w for w in result.warnings)
    assert has_feature_mismatch, result.warnings
    assert has_duplicate, result.warnings


def test_inspector_flags_test_only_masking_column_distinctly(tmp_path: Path) -> None:
    """TWS_t_masked must not be lumped anonymously into a generic
    "columns differ" message, and its Role in the rendered per-file table
    must be visually distinct from an ordinary input column."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    assert any(
        "TWS_t_masked" in w and "masking indicator" in w and "human decision" in w
        for w in result.warnings
    ), result.warnings
    assert "Test-only flag (needs availability review)" in result.markdown
    # The exact TWS_t / TWS_t_masked relationship in this fixture matches
    # perfectly, so it should be reported as an informational note, not a
    # REVIEW warning.
    assert "TWS_t_masked" in result.markdown and "exactly matches" in result.markdown
    assert not any("does NOT exactly match" in w for w in result.warnings)


def test_inspector_warns_when_masking_flag_disagrees_with_missingness(tmp_path: Path) -> None:
    """If a *_masked-style column does not actually line up with its base
    column's missingness, that disagreement is itself worth a human's
    attention -- the flag can't be trusted as documentation."""

    train, test, sample = _real_shaped_frames()
    test = test.copy()
    # Break the relationship: row 0 is flagged masked but TWS_t is present.
    test.loc[0, "TWS_t_masked"] = True
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    assert any(
        "TWS_t_masked" in w and "does NOT exactly match" in w for w in result.warnings
    ), result.warnings


def test_inspector_hashes_all_five_official_files(tmp_path: Path) -> None:
    """StarterNotebook.ipynb and Trustworthiness_Evaluation.pdf are two of
    the competition's five official downloads; both must appear with a
    SHA-256 hash in the rendered Source files table, matching the
    provenance already given to Train/Test/SampleSubmission."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)
    notebook_path = tmp_path / "StarterNotebook.ipynb"
    pdf_path = tmp_path / "Trustworthiness_Evaluation.pdf"
    notebook_path.write_text('{"cells": []}\n', encoding="utf-8")
    pdf_path.write_bytes(b"%PDF-1.4 fake-for-test")

    result = inspect_competition_data(
        train_path,
        test_path,
        sample_path,
        starter_notebook_path=notebook_path,
        trustworthiness_document_path=pdf_path,
    )

    source_section = result.markdown.split("## Source files")[1].split("## ")[0]
    for name in (
        "Train.csv",
        "Test.csv",
        "SampleSubmission.csv",
        "StarterNotebook.ipynb",
        "Trustworthiness_Evaluation.pdf",
    ):
        assert name in source_section, source_section
    assert "MISSING" not in source_section
    # Each of the five files gets its own backtick-quoted SHA-256 literal.
    assert source_section.count("`") == 10, source_section


def test_inspector_reports_missing_official_file_as_warning(tmp_path: Path) -> None:
    """A configured-but-absent official file must not be silently dropped
    from the contract -- it should surface as a REVIEW warning."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)
    missing_pdf = tmp_path / "Trustworthiness_Evaluation.pdf"  # never created

    result = inspect_competition_data(
        train_path, test_path, sample_path, trustworthiness_document_path=missing_pdf
    )

    assert any("Trustworthiness_Evaluation.pdf" in w and "not found" in w for w in result.warnings)
    assert "`MISSING`" in result.markdown


def test_inspector_reports_id_relationship_facts_independently(tmp_path: Path) -> None:
    """Test/Sample ID set equality is already enforced, but empirically it
    never used to run once the TWS_t_masked mismatch fired first. It must
    now be evaluated regardless, and row-order agreement -- never checked
    before -- must be reported as an informational fact (order is
    contractually irrelevant, so it is never a REVIEW warning)."""

    train, test, sample = _real_shaped_frames()
    reordered_sample = sample.iloc[::-1].reset_index(drop=True)
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, reordered_sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    assert "different ID order" in result.markdown
    assert not any("order" in w.lower() for w in result.warnings)

    # Now break set equality (an extra sample ID) and confirm it is reported
    # as a real problem alongside the pre-existing TWS_t_masked mismatch.
    broken_sample = sample.copy()
    broken_sample.loc[len(broken_sample)] = {"ID": "not_in_test", "Target": 0}
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, broken_sample)
    result = inspect_competition_data(train_path, test_path, sample_path)
    assert any("Sample/test ID sets differ" in w for w in result.warnings), result.warnings
    assert any("TWS_t_masked" in w for w in result.warnings), result.warnings


def test_inspector_surfaces_example_id_values(tmp_path: Path) -> None:
    """The real ID string convention (finding: is it YYYYMM, YYYYMMDD, or
    something else entirely?) cannot be answered by guessing in code -- the
    contract must show literal example values so a human can look."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    assert "Example ID values" in result.markdown
    assert "`tr_0`" in result.markdown
    assert "`te_0`" in result.markdown
    assert "id role -> `sample_id`" in result.markdown
    assert "id role -> `ID`" in result.markdown


def test_inspector_reports_id_encoded_geometry_agreement(tmp_path: Path) -> None:
    """A real-data audit confirmed every Train/Test ID encodes
    YYYYMMDD_lat_lon and that the encoded values agree with the frame's own
    explicit time/lat/lon columns. That agreement is now actually checked
    and reported, not merely assumed."""

    train = pd.DataFrame(
        {
            "sample_id": ["20020501_10.5_20.5", "20020601_11.5_21.5"],
            "time": ["2002-05-01", "2002-06-01"],
            "lat": [10.5, 11.5],
            "lon": [20.5, 21.5],
            "TWS_t": [1.0, 2.0],
            "target": [1.1, 2.1],
        }
    )
    test = pd.DataFrame(
        {
            "ID": ["20150901_10.5_20.5", "20151001_11.5_21.5"],
            "time": ["2015-09-01", "2015-10-01"],
            "lat": [10.5, 11.5],
            "lon": [20.5, 21.5],
            "TWS_t": [1.5, 2.5],
        }
    )
    sample = pd.DataFrame({"ID": test["ID"].to_numpy(), "Target": [0, 0]})
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    assert "ID-encoded date/lat/lon exactly agree" in result.markdown
    assert not any("ID-encoded date/lat/lon disagree" in w for w in result.warnings)


def test_inspector_warns_when_id_encoded_geometry_disagrees(tmp_path: Path) -> None:
    """If the ID-encoded latitude does not match the explicit lat column, a
    human needs to know before trusting either source."""

    train = pd.DataFrame(
        {
            "sample_id": ["20020501_10.5_20.5"],
            "time": ["2002-05-01"],
            "lat": [10.5],
            "lon": [20.5],
            "TWS_t": [1.0],
            "target": [1.1],
        }
    )
    test = pd.DataFrame(
        {
            # ID says latitude 45.0 (a valid latitude on its own) but the
            # explicit lat column says 11.5 -- a real disagreement that must
            # be surfaced, not silently ignored. (Deliberately still within
            # [-90, 90] so parse_composite_id succeeds and the disagreement
            # actually reaches the cross-check instead of being rejected
            # earlier as an out-of-range coordinate.)
            "ID": ["20150901_45.0_20.5"],
            "time": ["2015-09-01"],
            "lat": [11.5],
            "lon": [20.5],
            "TWS_t": [1.5],
        }
    )
    sample = pd.DataFrame({"ID": test["ID"].to_numpy(), "Target": [0]})
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    assert any(
        "ID-encoded date/lat/lon disagree" in w and "latitude=1" in w
        for w in result.warnings
    ), result.warnings


def test_render_contract_distinguishes_sample_placeholder_from_training_target(
    tmp_path: Path,
) -> None:
    """Before this fix, SampleSubmission's placeholder Target column and
    Train's real training target were both rendered with the identical
    'Target (training only)' role, which is actively misleading for
    SampleSubmission -- its Target column is a dummy output-format column,
    never a training label."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(train_path, test_path, sample_path)

    train_section = result.markdown.split("## Train schema")[1].split("## ")[0]
    sample_section = result.markdown.split("## Sample submission schema")[1].split("## ")[0]
    assert "Target (training only)" in train_section
    assert "Target (training only)" not in sample_section
    assert "Target placeholder" in sample_section


def test_render_contract_marks_declared_test_only_column_distinctly(
    tmp_path: Path,
) -> None:
    """Once TWS_t_masked is declared via expected_test_only_columns, its Role
    must say so explicitly instead of the generic 'needs availability
    review' wording used for an undeclared, unreviewed column, and the
    generic feature-mismatch REVIEW warning must be gone (not merely
    relabeled)."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    result = inspect_competition_data(
        train_path, test_path, sample_path, expected_test_only_columns=["TWS_t_masked"]
    )

    test_section = result.markdown.split("## Test schema")[1].split("## ")[0]
    assert "Test-only metadata (declared safe" in test_section
    assert "Test-only flag (needs availability review)" not in test_section
    assert "declared test-only metadata" in result.markdown
    assert not any("TWS_t_masked" in w and "not present in Train" in w for w in result.warnings)


def test_data_contract_exposes_all_five_files_via_supplementary_files_field(
    tmp_path: Path,
) -> None:
    """Regression pin: DataContract.files only ever held the three CSVs, so
    len(contract.files) undercounted the five official downloads even though
    all five were hashed and rendered. scripts/inspect_data.py's 'Files
    inspected' count sums files + supplementary_files, so this field must
    actually be populated, not just rendered into markdown."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)
    notebook_path = tmp_path / "StarterNotebook.ipynb"
    pdf_path = tmp_path / "Trustworthiness_Evaluation.pdf"
    notebook_path.write_text('{"cells": []}\n', encoding="utf-8")
    pdf_path.write_bytes(b"%PDF-1.4 fake-for-test")

    result = inspect_competition_data(
        train_path,
        test_path,
        sample_path,
        starter_notebook_path=notebook_path,
        trustworthiness_document_path=pdf_path,
    )

    assert len(result.files) == 3
    assert len(result.supplementary_files) == 2
    assert len(result.files) + len(result.supplementary_files) == 5
    supplementary_labels = {item.label for item in result.supplementary_files}
    assert supplementary_labels == {"Starter notebook", "Trustworthiness document"}
    assert all(item.exists and item.sha256 is not None for item in result.supplementary_files)


def test_strict_loader_accepts_official_schema_when_masked_column_is_declared_safe(
    tmp_path: Path,
) -> None:
    """Once TWS_t_masked is declared as expected test-only metadata (per
    StarterNotebook.ipynb and configs/data.yaml's
    schema.expected_test_only_columns), the strict loader must accept the
    official-shaped schema instead of refusing to load, and the resolved
    schema must exclude TWS_t_masked from feature_columns for every frame."""

    train, test, sample = _real_shaped_frames()
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    data = load_competition_data(
        train_path,
        test_path,
        sample_path,
        expected_test_only_columns=["TWS_t_masked"],
    )

    assert data.train_schema.id_column == "sample_id"
    assert data.train_schema.target_column == "target"
    assert data.test_schema.id_column == "ID"
    assert "TWS_t_masked" not in data.train_schema.feature_columns
    assert "TWS_t_masked" not in data.test_schema.feature_columns

    # Without the declaration, the loader must still refuse -- confirming
    # the acceptance above is caused by the explicit declaration, not a
    # silent widening of what the loader accepts by default.
    with pytest.raises(SchemaError, match="TWS_t_masked"):
        load_competition_data(train_path, test_path, sample_path)


def test_strict_loader_still_rejects_undeclared_extra_test_columns(tmp_path: Path) -> None:
    """Declaring TWS_t_masked safe must not widen the gate for any other,
    undeclared extra-in-test column -- the allowlist must stay precise."""

    train, test, sample = _real_shaped_frames()
    test = test.copy()
    test["surprise_extra_column"] = 1
    train_path, test_path, sample_path = _write_csvs(tmp_path, train, test, sample)

    with pytest.raises(SchemaError) as excinfo:
        load_competition_data(
            train_path, test_path, sample_path, expected_test_only_columns=["TWS_t_masked"]
        )

    message = str(excinfo.value)
    assert "surprise_extra_column" in message
    assert "TWS_t_masked" not in message
