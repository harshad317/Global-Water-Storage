from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drought_forecast.submission import (
    SubmissionValidationError,
    build_submission,
    validate_submission,
    write_submission,
)


def _sample() -> pd.DataFrame:
    return pd.DataFrame({"ID": ["id-1", "id-2", "id-3"], "Target": [0.0, 0.0, 0.0]})


def test_build_submission_aligns_shuffled_predictions_by_id() -> None:
    predictions = pd.DataFrame(
        {"ID": ["id-3", "id-1", "id-2"], "prediction": [30.0, 10.0, 20.0]}
    )

    submission = build_submission(predictions, _sample())

    assert submission["ID"].tolist() == ["id-1", "id-2", "id-3"]
    assert submission["Target"].tolist() == [10.0, 20.0, 30.0]


@pytest.mark.parametrize(
    "predictions",
    [
        pd.DataFrame({"ID": ["id-1", "id-2"], "prediction": [1.0, 2.0]}),
        pd.DataFrame(
            {"ID": ["id-1", "id-1", "id-3"], "prediction": [1.0, 2.0, 3.0]}
        ),
        pd.DataFrame(
            {"ID": ["id-1", "id-2", "id-3"], "prediction": [1.0, np.nan, 3.0]}
        ),
    ],
)
def test_build_submission_rejects_missing_duplicate_or_nan_predictions(
    predictions: pd.DataFrame,
) -> None:
    with pytest.raises(SubmissionValidationError):
        build_submission(predictions, _sample())


def test_positional_prediction_array_is_not_accepted() -> None:
    with pytest.raises(TypeError):
        build_submission(np.array([1.0, 2.0, 3.0]), _sample())


def test_validator_rejects_wrong_columns_and_order() -> None:
    wrong = pd.DataFrame({"Target": [1.0, 2.0, 3.0], "ID": ["id-1", "id-2", "id-3"]})

    with pytest.raises(SubmissionValidationError, match="columns"):
        validate_submission(wrong, _sample())


def test_write_submission_round_trips_validated_csv(tmp_path: Path) -> None:
    predictions = pd.DataFrame(
        {"ID": ["id-2", "id-3", "id-1"], "prediction": [2.0, 3.0, 1.0]}
    )
    destination = tmp_path / "submission.csv"

    returned = write_submission(predictions, _sample(), destination)

    assert returned == destination.resolve()
    validate_submission(pd.read_csv(destination), _sample())

