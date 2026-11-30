"""Check predictive distributions using independent small numerical examples."""

import numpy as np
import pandas as pd
import pytest

from bike_forecast.uncertainty import INTERVAL_COLUMNS, prediction_intervals


def test_poisson_mean_two_has_documented_central_integer_quantiles():
    prediction = pd.DataFrame({"raw_mean": [2.0], "point_forecast": [2.0], "poisson_mean": [2.0]})
    original = prediction.copy(deep=True)
    result = prediction_intervals("poisson", prediction)
    np.testing.assert_array_equal(result.loc[0, list(INTERVAL_COLUMNS)].to_numpy(), [0, 4, 0, 5])
    pd.testing.assert_frame_equal(prediction, original)


def test_bayesian_lecturer_example_preserves_variance_components_and_index():
    prediction = pd.DataFrame({
        "raw_mean": [4.0], "point_forecast": [4.0],
        "noise_variance": [1.0], "coefficient_variance": [2.0], "total_variance": [3.0],
    }, index=pd.DatetimeIndex(["2012-08-01 08:00"], name="timestamp"))
    result = prediction_intervals("bayesian", prediction)
    np.testing.assert_allclose(result[["lower_80", "upper_80"]].iloc[0], [1.78, 6.22], atol=0.005)
    np.testing.assert_allclose(result[["lower_95", "upper_95"]].iloc[0], [0.605, 7.395], atol=0.005)
    pd.testing.assert_frame_equal(result[prediction.columns], prediction)


def test_gaussian_intervals_use_raw_negative_mean_not_clipped_point():
    prediction = pd.DataFrame({"raw_mean": [-3.0], "point_forecast": [0.0],
                               "total_variance": [4.0], "coefficient_variance": [0.0]})
    result = prediction_intervals("bayesian", prediction)
    for label in ("80", "95"):
        assert (result.at[0, f"lower_{label}"] + result.at[0, f"upper_{label}"]) / 2 == pytest.approx(-3)
        assert result.at[0, f"lower_{label}"] < 0
    assert result.at[0, "upper_80"] < 0
    assert result.at[0, "point_forecast"] == 0


@pytest.mark.parametrize("model_name", ["seasonal_baseline", "ridge", "lasso"])
def test_point_only_methods_explicitly_have_no_intervals(model_name):
    prediction = pd.DataFrame({"raw_mean": [2.5, 3.0], "point_forecast": [2.5, 3.0]})
    result = prediction_intervals(model_name, prediction)
    assert result[list(INTERVAL_COLUMNS)].isna().all().all()
    pd.testing.assert_frame_equal(result[prediction.columns], prediction)


@pytest.mark.parametrize("bad_mean", [0, -1, np.nan, np.inf])
def test_invalid_poisson_parameters_are_rejected(bad_mean):
    with pytest.raises(ValueError):
        prediction_intervals("poisson", pd.DataFrame({"poisson_mean": [bad_mean]}))


@pytest.mark.parametrize("field,value", [
    ("raw_mean", np.nan), ("raw_mean", np.inf),
    ("total_variance", -1), ("total_variance", 0), ("total_variance", np.inf),
    ("noise_variance", 0), ("noise_variance", -1),
    ("coefficient_variance", -1), ("coefficient_variance", np.nan),
])
def test_invalid_bayesian_parameters_are_rejected(field, value):
    prediction = pd.DataFrame({"raw_mean": [4.0], "noise_variance": [1.0],
                               "coefficient_variance": [2.0], "total_variance": [3.0]})
    prediction[field] = value
    with pytest.raises(ValueError):
        prediction_intervals("bayesian", prediction)


def test_missing_parameters_unknown_model_and_empty_rows_are_clear_errors():
    prediction = pd.DataFrame({"raw_mean": [2.0]})
    with pytest.raises(ValueError, match="Missing predictive parameter: poisson_mean"):
        prediction_intervals("poisson", prediction)
    with pytest.raises(ValueError, match="Missing predictive parameter: total_variance"):
        prediction_intervals("bayesian", prediction)
    with pytest.raises(ValueError, match="Unknown model"):
        prediction_intervals("unrecognized", prediction)
    with pytest.raises(ValueError, match="nonempty"):
        prediction_intervals("ridge", prediction.iloc[:0])
