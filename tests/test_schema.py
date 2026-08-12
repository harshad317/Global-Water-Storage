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
    parsed = parse_composite_id("202402_-12.5_130.25")

    assert parsed.timestamp == pd.Timestamp("2024-02-01")
    assert parsed.year == 2024
    assert parsed.month == 2
    assert parsed.latitude == pytest.approx(-12.5)
    assert parsed.longitude == pytest.approx(130.25)


@pytest.mark.parametrize(
    "value",
    ["202413_0_0", "202401_91_0", "202401_0_181", "2024-01_0_0", None],
)
def test_parse_composite_id_rejects_malformed_values(value: object) -> None:
    with pytest.raises(SchemaError):
        parse_composite_id(value)


def test_parse_composite_ids_preserves_series_index() -> None:
    values = pd.Series(
        ["202301_10_-20", "202302_11_-21"], index=pd.Index([7, 9], name="row")
    )
    parsed = parse_composite_ids(values)

    assert parsed.index.tolist() == [7, 9]
    assert parsed["month"].tolist() == [1, 2]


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
            "ID": ["202301_0_0", "202301_0_0"],
            "TWS_t": [1.0, 2.0],
            "Target": [1.1, 2.1],
        }
    )
    test = pd.DataFrame({"ID": ["202302_0_0"], "TWS_t": [1.5]})

    with pytest.raises(SchemaError, match="duplicate"):
        validate_train_test_schema(train, test)


def test_inspection_writes_markdown_contract(tmp_path: Path) -> None:
    train = pd.DataFrame(
        {
            "ID": ["202301_0_0", "202302_0_0"],
            "TWS_t": [1.0, 1.1],
            "Target": [1.1, 1.2],
        }
    )
    test = pd.DataFrame({"ID": ["202303_0_0"], "TWS_t": [1.2]})
    sample = pd.DataFrame({"ID": ["202303_0_0"], "Target": [0.0]})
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


def test_inspection_supports_but_does_not_auto_verify_separate_labels(
    tmp_path: Path,
) -> None:
    train = pd.DataFrame({"ID": ["202301_0_0"], "TWS_t": [1.0]})
    test = pd.DataFrame({"ID": ["202302_0_0"], "TWS_t": [1.2]})
    sample = pd.DataFrame({"ID": ["202302_0_0"], "Target": [0.0]})
    labels = pd.DataFrame({"ID": ["202301_0_0"], "Target": [1.1]})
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
