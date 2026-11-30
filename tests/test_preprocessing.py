"""Independent examples for training-only imputation, encoding and scaling."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from bike_forecast.features import HISTORICAL_FEATURES
from bike_forecast.preprocessing import FeaturePreprocessor


@pytest.fixture
def training_features():
    frame = pd.DataFrame({
        "hour": [0, 1, 0, 1],
        "weekday": [0, 1, 0, 1],
        "month": [1, 1, 2, 2],
        "holiday": [0, 0, 1, 0],
        "workingday": [0, 1, 0, 1],
    })
    for name in HISTORICAL_FEATURES:
        frame[name] = [0.0, 10.0, 20.0, 30.0]
    return frame


def test_medians_scaling_and_missing_flags_preserve_observed_zero(training_features):
    training_features.loc[1, "cnt_lag_1h"] = np.nan
    processor = FeaturePreprocessor().fit(training_features)
    assert processor.medians_["cnt_lag_1h"] == 20
    filled = np.array([0.0, 20.0, 20.0, 30.0])
    result = processor.transform(training_features)
    np.testing.assert_allclose(result[:, 0], (filled - filled.mean()) / filled.std())
    flag_index = processor.feature_names_.index("cnt_lag_1h_missing")
    np.testing.assert_array_equal(result[:, flag_index], [0, 1, 0, 0])
    assert len([name for name in processor.feature_names_ if name.endswith("_missing")]) == 7


def test_transform_does_not_change_training_state(training_features):
    processor = FeaturePreprocessor().fit(training_features)
    medians = processor.medians_.copy()
    means = processor.scaler_.mean_.copy()
    scales = processor.scaler_.scale_.copy()
    categories = [values.copy() for values in processor.encoder_.categories_]
    names = processor.feature_names_.copy()
    later = training_features.iloc[[0]].copy()
    later.loc[:, HISTORICAL_FEATURES] = 100000.0
    later["cnt_lag_24h"] = np.nan
    processor.transform(later)
    pd.testing.assert_series_equal(processor.medians_, medians)
    np.testing.assert_array_equal(processor.scaler_.mean_, means)
    np.testing.assert_array_equal(processor.scaler_.scale_, scales)
    for actual, expected in zip(processor.encoder_.categories_, categories):
        np.testing.assert_array_equal(actual, expected)
    assert processor.feature_names_ == names
    result = processor.transform(later)
    expected = (medians["cnt_lag_24h"] - means[1]) / scales[1]
    assert result[0, 1] == pytest.approx(expected)
    assert result[0, names.index("cnt_lag_24h_missing")] == 1


def test_constant_columns_and_unknown_categories(training_features):
    training_features["temp_lag_1h"] = 0.5
    processor = FeaturePreprocessor().fit(training_features)
    position = list(HISTORICAL_FEATURES).index("temp_lag_1h")
    assert processor.scaler_.scale_[position] == 1
    later = training_features.iloc[[0]].copy()
    later[["hour", "weekday", "month"]] = [23, 6, 12]
    result = processor.transform(later)
    categorical_positions = [i for i, name in enumerate(processor.feature_names_)
                             if name.startswith(("hour_", "weekday_", "month_"))]
    np.testing.assert_array_equal(result[0, categorical_positions], 0)
    assert result[0, position] == 0
    assert result[0, processor.feature_names_.index("holiday")] == 0


def test_column_order_and_extra_outcomes_do_not_change_inputs(training_features):
    processor = FeaturePreprocessor().fit(training_features)
    reordered = training_features.loc[:, training_features.columns[::-1]].copy()
    reordered["cnt"] = 99999
    reordered["registered"] = 99999
    np.testing.assert_array_equal(processor.transform(reordered), processor.transform(training_features))
    assert len(processor.feature_names_) == processor.transform(reordered).shape[1]
    assert len(set(processor.feature_names_)) == len(processor.feature_names_)


def test_no_training_median_is_a_clear_error(training_features):
    training_features["hum_lag_1h"] = np.nan
    with pytest.raises(ValueError, match="No observed training values.*hum_lag_1h"):
        FeaturePreprocessor().fit(training_features)


@pytest.mark.parametrize("column,value", [
    ("cnt_lag_1h", np.inf),
    ("windspeed_lag_1h", -np.inf),
    ("hour", 24),
    ("weekday", 0.5),
    ("month", 0),
    ("holiday", np.nan),
    ("workingday", 2),
])
def test_invalid_feature_values_are_rejected(training_features, column, value):
    processor = FeaturePreprocessor().fit(training_features)
    invalid = training_features.astype(float)
    invalid.loc[0, column] = value
    with pytest.raises(ValueError):
        processor.transform(invalid)


def test_schema_and_fit_boundary_errors(training_features):
    with pytest.raises(NotFittedError):
        FeaturePreprocessor().transform(training_features)
    with pytest.raises(ValueError, match="Missing required.*cnt_lag_1h"):
        FeaturePreprocessor().fit(training_features.drop(columns="cnt_lag_1h"))
    with pytest.raises(ValueError, match="At least one"):
        FeaturePreprocessor().fit(training_features.iloc[:0])
    with pytest.raises(ValueError, match="unique"):
        FeaturePreprocessor().fit(pd.concat([training_features, training_features[["hour"]]], axis=1))
