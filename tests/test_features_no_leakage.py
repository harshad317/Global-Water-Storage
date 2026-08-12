import numpy as np
import pandas as pd
import pandas.testing as pdt

from drought_forecast.features import DeterministicFeatureBuilder, build_features


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["202301_-10_20", "202307_15_-40"],
            "TWS_t": [10.0, 12.0],
            "SOIL_MOISTURE_t": [0.2, 0.4],
            "SPEI_1": [-1.0, 0.5],
            "SPEI_12": [-0.2, 0.1],
            "Target": [11.0, 13.0],
        }
    )


def test_target_is_excluded_and_cannot_change_features() -> None:
    original = _training_frame()
    changed = original.copy()
    changed["Target"] = [999999.0, -999999.0]

    first = build_features(original)
    second = build_features(changed)

    assert "Target" not in first.columns
    pdt.assert_frame_equal(first, second)


def test_features_are_identical_when_target_is_absent() -> None:
    train = _training_frame()
    without_target = train.drop(columns="Target")

    pdt.assert_frame_equal(build_features(train), build_features(without_target))


def test_expected_calendar_spatial_and_interaction_features() -> None:
    features = build_features(_training_frame(), spatial_block_degrees=10.0)

    assert features["year"].tolist() == [2023, 2023]
    assert features["month"].tolist() == [1, 7]
    np.testing.assert_allclose(features["month_sin"], [0.0, 0.0], atol=1e-12)
    assert "spatial_lat_bin" in features
    assert "tws_x_soil_moisture" in features
    assert "spei_contrast_spei_1_minus_spei_12" in features


def test_sklearn_builder_freezes_feature_order_across_train_and_test() -> None:
    train = _training_frame()
    test = train.drop(columns="Target").iloc[::-1].reset_index(drop=True)
    builder = DeterministicFeatureBuilder().fit(train)

    transformed = builder.transform(test)

    assert transformed.columns.tolist() == builder.get_feature_names_out().tolist()
    assert transformed.shape[1] == builder.n_features_in_

