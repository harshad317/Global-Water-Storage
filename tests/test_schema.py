from pathlib import Path

import pandas as pd
import pytest

from drought_forecast.data import inspect_competition_data
from drought_forecast.schema import (
    SchemaError,
    extract_spatiotemporal,
    infer_schema,
    parse_composite_id,
    parse_composite_ids,
    validate_train_test_schema,
)


def test_parse_composite_id_extracts_calendar_and_coordinates() -> None:
    parsed = parse_composite_id("20240215_-12.5_130.25")

    assert parsed.timestamp == pd.Timestamp("2024-02-15")
    assert parsed.year == 2024
    assert parsed.month == 2
    assert parsed.day == 15
    assert parsed.latitude == pytest.approx(-12.5)
    assert parsed.longitude == pytest.approx(130.25)


@pytest.mark.parametrize(
    "value",
    [
        "20241301_0_0",  # invalid month (13)
        "20240230_0_0",  # invalid day (2024 is a leap year; Feb has 29 days)
        "20240101_91_0",  # invalid latitude
        "20240101_0_181",  # invalid longitude
        "2024-01-01_0_0",  # malformed period (not eight bare digits)
        None,
    ],
)
def test_parse_composite_id_rejects_malformed_values(value: object) -> None:
    with pytest.raises(SchemaError):
        parse_composite_id(value)


def test_parse_composite_ids_preserves_series_index() -> None:
    values = pd.Series(
        ["20230115_10_-20", "20230210_11_-21"], index=pd.Index([7, 9], name="row")
    )
    parsed = parse_composite_ids(values)

    assert parsed.index.tolist() == [7, 9]
    assert parsed["month"].tolist() == [1, 2]
    assert parsed["day"].tolist() == [15, 10]


def test_schema_prefers_explicit_spatiotemporal_columns() -> None:
    frame = pd.DataFrame(
        {
            "ID": ["not_composite"],
            "date": ["2023-06-15"],
            "lat": [18.2],
            "lon": [77.4],
            "TWS_t": [4.0],
            "Target": [4.2],
        }
    )
    schema = infer_schema(frame, require_target=True)
    space_time = extract_spatiotemporal(frame, schema)

    assert schema.target_column == "Target"
    assert schema.tws_column == "TWS_t"
    assert space_time.loc[0, "timestamp"] == pd.Timestamp("2023-06-15")
    assert space_time.loc[0, "latitude"] == pytest.approx(18.2)


def test_train_test_schema_rejects_duplicate_ids() -> None:
    train = pd.DataFrame(
        {
            "ID": ["20230101_0_0", "20230101_0_0"],
            "TWS_t": [1.0, 2.0],
            "Target": [1.1, 2.1],
        }
    )
    test = pd.DataFrame({"ID": ["20230201_0_0"], "TWS_t": [1.5]})

    with pytest.raises(SchemaError, match="duplicate"):
        validate_train_test_schema(train, test)


def test_validate_train_test_schema_accepts_declared_test_only_column() -> None:
    """Without a declaration, an extra-in-test column is still rejected --
    the default-safe behavior must not silently widen. With the declaration
    (the new ``expected_test_only_columns`` parameter), it must pass."""

    train = pd.DataFrame({"ID": ["20240101_0_0"], "TWS_t": [1.0], "Target": [1.1]})
    test = pd.DataFrame(
        {"ID": ["20240201_0_0"], "TWS_t": [1.5], "TWS_t_masked": [False]}
    )

    with pytest.raises(SchemaError, match="TWS_t_masked"):
        validate_train_test_schema(train, test)

    validate_train_test_schema(train, test, expected_test_only_columns=["TWS_t_masked"])


def test_infer_schema_exclude_columns_removes_declared_test_only_metadata() -> None:
    frame = pd.DataFrame(
        {
            "ID": ["20240115_0_0"],
            "TWS_t": [1.0],
            "TWS_t_masked": [False],
        }
    )

    schema = infer_schema(frame, exclude_columns=["TWS_t_masked"])

    assert "TWS_t_masked" not in schema.feature_columns
    assert "TWS_t" in schema.feature_columns

    # Case-insensitive, and harmless when the named column is absent from
    # this particular frame (e.g. when Train never carries the flag).
    schema_case_insensitive = infer_schema(frame, exclude_columns=["tws_t_masked"])
    assert "TWS_t_masked" not in schema_case_insensitive.feature_columns
    schema_absent = infer_schema(frame, exclude_columns=["some_other_column"])
    assert "TWS_t_masked" in schema_absent.feature_columns


def test_inspection_writes_markdown_contract(tmp_path: Path) -> None:
    train = pd.DataFrame(
        {
            "ID": ["20230101_0_0", "20230201_0_0"],
            "TWS_t": [1.0, 1.1],
            "Target": [1.1, 1.2],
        }
    )
    test = pd.DataFrame({"ID": ["20230301_0_0"], "TWS_t": [1.2]})
    sample = pd.DataFrame({"ID": ["20230301_0_0"], "Target": [0.0]})
    train_path = tmp_path / "Train.csv"
    test_path = tmp_path / "Test.csv"
    sample_path = tmp_path / "SampleSubmission.csv"
    output_path = tmp_path / "data_contract.md"
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    sample.to_csv(sample_path, index=False)

    result = inspect_competition_data(train_path, test_path, sample_path, output_path)

    assert output_path.read_text(encoding="utf-8") == result.markdown
    assert "# Data contract" in result.markdown
    assert "STATUS: UNVERIFIED" in result.markdown
    assert "Human verification gate" in result.markdown
    assert "SHA-256" in result.markdown
    assert "TWS_t" in result.markdown


def test_infer_schema_resolves_real_official_column_names() -> None:
    """DATA-001 found Train uses ``sample_id``/lowercase ``target`` while
    Test/Sample use ``ID``/``Target``. Every other fixture in this file uses
    the idealized ``ID``/``Target`` names, so none of them actually exercise
    the alias fallback that the real official files depend on. Pin it here
    with column names copied verbatim from ``docs/data_contract.md``.
    """

    train = pd.DataFrame(
        {
            "sample_id": ["tr_0", "tr_1"],
            "time": ["2002-05-01", "2002-06-01"],
            "lat": [10.5, 11.5],
            "lon": [20.5, 21.5],
            "TWS_t": [1.0, 2.0],
            "target": [1.1, 2.1],
        }
    )
    test = pd.DataFrame(
        {
            "ID": ["te_0"],
            "time": ["2015-09-01"],
            "lat": [10.5],
            "lon": [20.5],
            "TWS_t": [1.5],
        }
    )

    train_schema = infer_schema(train, require_target=True)
    test_schema = infer_schema(test)

    assert train_schema.id_column == "sample_id"
    assert train_schema.target_column == "target"
    assert test_schema.id_column == "ID"
    assert test_schema.target_column is None

    # And the strict train/test compatibility check must not choke on the
    # naming difference itself -- only on real structural problems.
    validate_train_test_schema(train, test)


@pytest.mark.parametrize(
    "value, expected_year, expected_month, expected_day",
    [
        ("20020501_-12.5_130.25", 2002, 5, 1),
        ("20240115_0_0", 2024, 1, 15),
    ],
)
def test_parse_composite_id_accepts_confirmed_eight_digit_yyyymmdd(
    value: str, expected_year: int, expected_month: int, expected_day: int
) -> None:
    """A real-data audit (see the module docstring and STATE.md) confirmed
    every Train/Test ID uses eight-digit ``YYYYMMDD_latitude_longitude`` --
    this is no longer an unverified guess, so the composite-ID parser must
    accept it and extract the correct calendar date.
    """

    parsed = parse_composite_id(value)

    assert parsed.year == expected_year
    assert parsed.month == expected_month
    assert parsed.day == expected_day


def test_inspection_supports_but_does_not_auto_verify_separate_labels(
    tmp_path: Path,
) -> None:
    train = pd.DataFrame({"ID": ["20230101_0_0"], "TWS_t": [1.0]})
    test = pd.DataFrame({"ID": ["20230201_0_0"], "TWS_t": [1.2]})
    sample = pd.DataFrame({"ID": ["20230201_0_0"], "Target": [0.0]})
    labels = pd.DataFrame({"ID": ["20230101_0_0"], "Target": [1.1]})
    paths = {}
    for name, frame in (
        ("train", train),
        ("test", test),
        ("sample", sample),
        ("labels", labels),
    ):
        path = tmp_path / f"{name}.csv"
        frame.to_csv(path, index=False)
        paths[name] = path

    result = inspect_competition_data(
        paths["train"],
        paths["test"],
        paths["sample"],
        labels_path=paths["labels"],
    )

    assert "Labels schema" in result.markdown
    assert any("separate labels" in warning.lower() for warning in result.warnings)
    assert "MODELLING GATE CLOSED" in result.markdown
