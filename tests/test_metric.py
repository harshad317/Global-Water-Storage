import numpy as np
import pandas as pd
import pytest

from drought_forecast.metrics import aligned_rmse, evaluate_forecast, grouped_metrics, rmse


def test_rmse_matches_manual_definition_exactly() -> None:
    truth = np.array([0.0, 2.0, 4.0])
    prediction = np.array([0.0, 1.0, 7.0])

    assert rmse(truth, prediction) == pytest.approx(np.sqrt(10.0 / 3.0))


def test_rmse_rejects_nonfinite_and_mismatched_inputs() -> None:
    with pytest.raises(ValueError, match="lengths differ"):
        rmse([1.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        rmse([1.0, np.nan], [1.0, 2.0])


def test_evaluate_forecast_reports_gain_over_persistence() -> None:
    result = evaluate_forecast(
        [1.0, 3.0], [1.0, 3.0], persistence_prediction=[0.0, 2.0]
    )

    assert result["rmse"] == 0.0
    assert result["persistence_rmse"] == 1.0
    assert result["rmse_improvement_percent"] == 100.0


def test_aligned_rmse_joins_shuffled_predictions_by_id() -> None:
    truth = pd.DataFrame({"ID": ["a", "b"], "Target": [1.0, 4.0]})
    predictions = pd.DataFrame({"ID": ["b", "a"], "prediction": [4.0, 1.0]})

    assert aligned_rmse(truth, predictions) == 0.0


def test_grouped_metrics_reports_each_slice() -> None:
    frame = pd.DataFrame({"month": [1, 1, 2]})
    result = grouped_metrics(frame, [1.0, 2.0, 3.0], [1.0, 4.0, 2.0], by=["month"])

    assert result["month"].tolist() == [1, 2]
    assert result["n"].tolist() == [2.0, 1.0]

