import numpy as np
import pandas as pd
import pandas.testing as pdt

from drought_forecast.features import DeterministicFeatureBuilder, build_features
from drought_forecast.schema import infer_schema


def _training_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": ["20230101_-10_20", "20230715_15_-40"],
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


def test_tws_soil_interaction_excluded_when_either_source_is_excluded() -> None:
    """PIPE-002 item 1: ``tws_x_soil_moisture``/``soil_moisture_minus_tws``
    must only be generated when BOTH ``TWS_t`` and ``SOIL_MOISTURE_t`` are
    themselves allowed features. ``infer_schema`` resolves
    ``tws_column``/``soil_moisture_column`` independently of
    ``exclude_columns`` -- they are structural role lookups, not allowlist
    membership tests -- so without this gate an excluded column could still
    shape a derived feature's *value* even while correctly staying absent as
    a raw passthrough column.
    """

    frame = _training_frame()
    schema = infer_schema(frame, exclude_columns=["TWS_t"])

    features = build_features(frame, schema=schema)

    assert "TWS_t" not in features.columns
    assert "tws_x_soil_moisture" not in features.columns
    assert "soil_moisture_minus_tws" not in features.columns
    assert "SOIL_MOISTURE_t" in features.columns  # the non-excluded source stays


def test_spei_contrast_excluded_when_a_contributing_source_is_excluded() -> None:
    """PIPE-002 item 2: ``spei_contrast_*`` must only be built from SPEI
    columns that are themselves allowed features -- excluding the
    longest-horizon SPEI here removes it from the contrast-selection pool
    entirely, instead of it remaining the chosen ``longest`` value in an
    unfiltered pool.
    """

    frame = _training_frame()
    schema = infer_schema(frame, exclude_columns=["SPEI_12"])

    features = build_features(frame, schema=schema)

    assert "SPEI_12" not in features.columns
    assert not any(str(column).startswith("spei_contrast_") for column in features.columns)
    assert "SPEI_1" in features.columns  # the non-excluded source stays


def test_excluded_source_values_cannot_influence_derived_features() -> None:
    """PIPE-002 item 3: a stronger, direct proof that an excluded column
    cannot influence ANY derived feature's value -- not just that its own
    name is absent from the output. Changing ``TWS_t``'s raw values must
    leave ``build_features``'s entire output byte-identical once ``TWS_t``
    is excluded, mirroring
    ``test_target_is_excluded_and_cannot_change_features``'s pattern.
    """

    frame = _training_frame()
    changed = frame.copy()
    changed["TWS_t"] = [999999.0, -999999.0]
    schema = infer_schema(frame, exclude_columns=["TWS_t"])

    first = build_features(frame, schema=schema)
    second = build_features(changed, schema=schema)

    pdt.assert_frame_equal(first, second)


def test_build_features_excludes_declared_test_only_columns_via_schema() -> None:
    """PIPE-001: ``DatasetSchema.feature_columns`` is now the authoritative
    allowlist for ``build_features``'s raw source columns. A column excluded
    from it -- e.g. one declared via configs/data.yaml's
    ``schema.expected_test_only_columns`` (such as the real ``TWS_t_masked``)
    -- must never reach the output, even though it is boolean/numeric and
    would otherwise look exactly like an ordinary feature.
    """

    frame = _training_frame().drop(columns="Target")
    frame["TWS_t_masked"] = [False, True]
    schema = infer_schema(frame, exclude_columns=["TWS_t_masked"])
    assert "TWS_t_masked" not in schema.feature_columns  # sanity-check the premise

    features = build_features(frame, schema=schema)

    assert "TWS_t_masked" not in features.columns
    assert "TWS_t" in features.columns


def _training_frame_with_explicit_columns() -> pd.DataFrame:
    """Official-shaped: explicit ``time``/``lat``/``lon`` columns, rather than
    ``_training_frame``'s composite-ID-only shape -- needed to exercise the
    calendar/spatial exclusion gate at all, since a value produced via
    composite-ID decomposition (no explicit source column) is never gated.
    """

    return pd.DataFrame(
        {
            "ID": ["a0001", "a0002", "a0003"],
            "time": ["2023-01-01", "2023-07-15", "2023-11-01"],
            "lat": [-10.0, 15.0, 40.0],
            "lon": [20.0, -40.0, 100.0],
            "TWS_t": [10.0, 12.0, 14.0],
            "SOIL_MOISTURE_t": [0.2, 0.4, 0.5],
            "SPEI_1": [-1.0, 0.5, 0.2],
            "SPEI_12": [-0.2, 0.1, 0.3],
            "Target": [11.0, 13.0, 15.0],
        }
    )


def test_calendar_and_spatial_features_unaffected_when_nothing_excluded() -> None:
    """PIPE-002 continuation, item 1: with an explicit time/lat/lon schema
    and no exclusions -- the real official shape -- every calendar and
    spatial derived column is produced exactly as before this change.
    """

    frame = _training_frame_with_explicit_columns()
    schema = infer_schema(frame)

    features = build_features(frame, schema=schema)

    for column in (
        "year", "month", "month_index", "month_sin", "month_cos",
        "latitude", "longitude", "latitude_sin", "latitude_cos",
        "longitude_sin", "longitude_cos", "spatial_lat_bin", "spatial_lon_bin",
    ):
        assert column in features.columns


def test_calendar_features_excluded_when_time_source_is_excluded() -> None:
    """PIPE-002 continuation, item 1: year/month/month_index/month_sin/
    month_cos must not be produced when the explicit time source column is
    excluded. Latitude/longitude, which do not depend on the time source,
    stay unaffected -- this is a precise, per-role gate."""

    frame = _training_frame_with_explicit_columns()
    schema = infer_schema(frame, exclude_columns=["time"])

    features = build_features(frame, schema=schema)

    assert "time" not in features.columns
    for column in ("year", "month", "month_index", "month_sin", "month_cos"):
        assert column not in features.columns
    assert "latitude" in features.columns
    assert "longitude" in features.columns


def test_latitude_derivatives_excluded_when_latitude_source_is_excluded() -> None:
    """PIPE-002 continuation, item 1: latitude's raw, spherical
    (latitude_sin/latitude_cos), and spatial-bin (spatial_lat_bin)
    derivatives must not be produced when the explicit latitude source
    column is excluded. Longitude and calendar, resolved independently,
    stay unaffected."""

    frame = _training_frame_with_explicit_columns()
    schema = infer_schema(frame, exclude_columns=["lat"])

    features = build_features(frame, schema=schema)

    assert "lat" not in features.columns
    for column in ("latitude", "latitude_sin", "latitude_cos", "spatial_lat_bin"):
        assert column not in features.columns
    assert "longitude" in features.columns
    assert "longitude_sin" in features.columns
    assert "spatial_lon_bin" in features.columns
    assert "year" in features.columns


def test_longitude_derivatives_excluded_when_longitude_source_is_excluded() -> None:
    """PIPE-002 continuation, item 1: longitude's raw, spherical, and
    spatial-bin derivatives must not be produced when the explicit longitude
    source column is excluded."""

    frame = _training_frame_with_explicit_columns()
    schema = infer_schema(frame, exclude_columns=["lon"])

    features = build_features(frame, schema=schema)

    assert "lon" not in features.columns
    for column in ("longitude", "longitude_sin", "longitude_cos", "spatial_lon_bin"):
        assert column not in features.columns
    assert "latitude" in features.columns
    assert "spatial_lat_bin" in features.columns


def test_excluded_spatiotemporal_values_cannot_influence_output() -> None:
    """PIPE-002 continuation, item 1: a stronger, direct proof mirroring
    ``test_excluded_source_values_cannot_influence_derived_features`` --
    changing excluded time/lat/lon raw values must leave build_features'
    entire output byte-identical, not merely absent-by-name.
    """

    frame = _training_frame_with_explicit_columns()
    changed = frame.copy()
    changed["time"] = ["1999-05-05", "2000-06-06", "2001-07-07"]
    changed["lat"] = [1.0, 2.0, 3.0]
    changed["lon"] = [4.0, 5.0, 6.0]
    schema = infer_schema(frame, exclude_columns=["time", "lat", "lon"])

    first = build_features(frame, schema=schema)
    second = build_features(changed, schema=schema)

    pdt.assert_frame_equal(first, second)

