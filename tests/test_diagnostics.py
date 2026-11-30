from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from bike_forecast.diagnostics import error_inputs, largest_errors, summarize_test
from bike_forecast.features import CALENDAR_FEATURES, HISTORICAL_FEATURES
from bike_forecast.prediction import MODEL_ORDER


@pytest.fixture
def forecasts():
    timestamps = pd.to_datetime(["2012-08-01 00:00", "2012-08-01 01:00", "2012-08-02 01:00"])
    actual = np.array([1, 2, 5])
    frames = []
    for name in MODEL_ORDER:
        predicted = {"ridge": actual, "poisson": [1, 2, 4], "bayesian": [2, 1, 7]}.get(name, actual + 1)
        frame = pd.DataFrame({
            "timestamp": timestamps, "period": "test", "model": name,
            "hour": timestamps.hour, "weekday": 3, "month": 8, "holiday": 0,
            "workingday": [1, 1, 0], "raw_mean": predicted, "point_forecast": predicted,
            "actual_count": actual, "signed_residual": actual - predicted,
            "absolute_error": np.abs(actual - predicted),
            "lower_80": [1, 3, 4], "upper_80": [1, 4, 6],
            "lower_95": [0, 1, 3], "upper_95": [2, 3, 8],
            "poisson_mean": predicted if name == "poisson" else np.nan,
        })
        frames.append(frame)
    validation = frames[-1].iloc[[0]].copy()
    validation["period"] = "validation"
    validation[["actual_count", "absolute_error", "signed_residual"]] = 100000
    return pd.concat([*frames, validation], ignore_index=True)


@pytest.fixture
def config():
    return {"default_model": "bayesian", "selected_settings": {
        name: {"fit_seconds": i + 0.25} for i, name in enumerate(MODEL_ORDER)
    }}


def test_full_test_metrics_keep_saved_default_and_unavailable_outputs(forecasts, config):
    metrics, _, _ = summarize_test(forecasts, config)
    assert metrics["model"].tolist() == list(MODEL_ORDER)
    assert metrics["n_test"].eq(3).all()
    assert metrics["period"].eq("test").all()
    assert metrics.loc[metrics["is_default"], "model"].tolist() == ["bayesian"]
    scores = metrics.set_index("model")
    assert scores.loc["ridge", "mae"] == 0
    assert scores.loc["bayesian", "mae"] == pytest.approx(4 / 3)
    assert scores.loc["bayesian", "rmse"] == pytest.approx(np.sqrt(2))
    assert scores.loc["bayesian", "training_time_seconds"] == 4.25
    expected_loss = -poisson.logpmf([1, 2, 5], [1, 2, 4]).mean()
    assert scores.loc["poisson", "mean_negative_log_probability"] == pytest.approx(expected_loss)
    assert scores.loc[["seasonal_baseline", "ridge", "lasso", "bayesian"], "mean_negative_log_probability"].isna().all()
    assert scores.loc[["seasonal_baseline", "ridge", "lasso"], ["coverage_80", "mean_width_95"]].isna().all().all()


def test_interval_groups_use_inclusive_bounds_own_counts_and_empty_groups(forecasts, config):
    metrics, coverage, _ = summarize_test(forecasts, config)
    assert len(coverage) == 108
    assert set(coverage["nominal_level"]) == {0.8, 0.95}
    for name in ("poisson", "bayesian"):
        overall = coverage.loc[(coverage["model"] == name) & (coverage["nominal_level"] == 0.8) & (coverage["group_by"] == "overall")].iloc[0]
        assert overall["group_value"] == ""
        assert overall["n"] == 3
        assert overall["coverage"] == pytest.approx(2 / 3)
        assert overall["mean_width"] == 1
        score = metrics.set_index("model").loc[name]
        assert score["coverage_80"] == overall["coverage"]
        assert score["coverage_95"] == 1
        assert score["mean_width_95"] == 3
    subset = coverage.loc[(coverage["model"] == "bayesian") & (coverage["nominal_level"] == 0.8)]
    hours = subset.loc[subset["group_by"] == "hour"].set_index("group_value")
    assert len(hours) == 24 and hours["n"].sum() == 3
    assert hours.loc[0, "coverage"] == 1
    assert hours.loc[1, "n"] == 2 and hours.loc[1, "coverage"] == 0.5
    assert hours.loc[2, "n"] == 0
    assert pd.isna(hours.loc[2, "coverage"]) and pd.isna(hours.loc[2, "mean_width"])
    working = subset.loc[subset["group_by"] == "workingday"].set_index("group_value")
    assert working["n"].to_dict() == {0: 1, 1: 2}
    assert working["coverage"].to_dict() == {0: 1, 1: 0.5}


def test_negative_gaussian_endpoints_and_signed_residuals_are_preserved(forecasts, config):
    forecasts.loc[(forecasts["model"] == "bayesian") & (forecasts["period"] == "test"), "lower_95"] = -10
    metrics, _, residuals = summarize_test(forecasts, config)
    assert metrics.set_index("model").loc["bayesian", "mean_width_95"] == pytest.approx(43 / 3)
    assert len(residuals) == 24
    assert residuals["model"].eq("bayesian").all()
    hours = residuals.set_index("hour")
    assert hours.loc[0, "mean_signed_residual"] == -1
    assert hours.loc[1, "mean_signed_residual"] == -0.5
    assert hours.loc[1, "n"] == 2
    assert hours.loc[2, "n"] == 0 and pd.isna(hours.loc[2, "mean_signed_residual"])


def test_largest_errors_filter_test_use_default_and_break_ties_by_time(forecasts):
    errors = largest_errors(forecasts.sample(frac=1, random_state=4), "bayesian", n=2)
    assert errors["rank"].tolist() == [1, 2]
    assert errors["timestamp"].tolist() == [pd.Timestamp("2012-08-02 01:00"), pd.Timestamp("2012-08-01 00:00")]
    assert errors["absolute_error"].tolist() == [2, 1]
    assert set(forecasts.columns).issubset(errors.columns)
    assert errors["model"].eq("bayesian").all()
    assert len(largest_errors(forecasts, "bayesian")) == 3
    for n in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            largest_errors(forecasts, "bayesian", n)


@pytest.mark.parametrize("mutation", ["missing_model", "missing_hour", "duplicate", "different_outcome", "bad_hour"])
def test_invalid_or_incomparable_test_rows_fail_clearly(forecasts, config, mutation):
    rows = forecasts.copy()
    if mutation == "missing_model":
        rows = rows.loc[rows["model"] != "ridge"]
    elif mutation == "missing_hour":
        rows = rows.drop(rows.loc[rows["model"] == "ridge"].index[0])
    elif mutation == "duplicate":
        rows = pd.concat([rows, rows.iloc[[0]]])
    elif mutation == "different_outcome":
        rows.loc[rows["model"] == "ridge", "actual_count"] = 99
    else:
        rows.loc[0, "hour"] = 24
    with pytest.raises(ValueError):
        summarize_test(rows, config)


def test_empty_test_period_is_not_a_zero_score(forecasts, config):
    validation = forecasts.loc[forecasts["period"] == "validation"]
    with pytest.raises(ValueError, match="No observed test"):
        summarize_test(validation, config)
    with pytest.raises(ValueError, match="No observed test"):
        largest_errors(validation, "bayesian")


def test_error_inputs_trace_all_values_and_distinguish_unused_baseline_context():
    timestamps = pd.date_range("2012-07-24", periods=180, freq="h", name="timestamp")
    observations = pd.DataFrame({
        "cnt": np.arange(len(timestamps)), "temp": 0.4, "hum": 0.5,
        "windspeed": 0.2, "holiday": 0, "workingday": 1,
    }, index=timestamps)
    target = timestamps[-1]
    observations.loc[target - pd.Timedelta(hours=24), "cnt"] = 0
    observations = observations.drop(target - pd.Timedelta(hours=1))
    errors = pd.DataFrame({"timestamp": [target, target], "model": ["bayesian", "seasonal_baseline"]})
    preprocessor = SimpleNamespace(medians_=pd.Series(dict.fromkeys(HISTORICAL_FEATURES, 120.0)))
    details = error_inputs(observations, errors, preprocessor)
    assert len(details) == 24
    for _, group in details.groupby("model"):
        assert group["feature"].tolist() == CALENDAR_FEATURES + HISTORICAL_FEATURES
    bayesian = details.loc[details["model"] == "bayesian"].set_index("feature")
    assert bayesian["used_by_model"].all()
    assert bayesian.loc["cnt_lag_1h", "missing"]
    assert bayesian.loc["cnt_lag_1h", "replacement"] == bayesian.loc["cnt_lag_1h", "value"] == 120
    assert not bayesian.loc["cnt_lag_24h", "missing"]
    assert bayesian.loc["cnt_lag_24h", "value"] == 0
    assert pd.isna(bayesian.loc["cnt_lag_24h", "replacement"])
    history = bayesian.loc[HISTORICAL_FEATURES]
    assert (history["source_end"] < target).all()
    assert bayesian.loc["cnt_mean_24h", "source_start"] == target - pd.Timedelta(hours=24)
    assert bayesian.loc["cnt_mean_24h", "source_kind"] == "window"
    calendar = bayesian.loc[CALENDAR_FEATURES]
    assert calendar["source_start"].eq(target).all()
    assert calendar["source_kind"].eq("calendar").all()
    assert not calendar["missing"].any()
    baseline = details.loc[details["model"] == "seasonal_baseline"]
    assert baseline.loc[baseline["used_by_model"], "feature"].tolist() == ["hour", "workingday"]
    changed = observations.copy()
    changed.loc[target, ["cnt", "temp", "hum", "windspeed"]] = 999
    pd.testing.assert_frame_equal(error_inputs(changed, errors, preprocessor), details)
    assert error_inputs(observations, errors.iloc[:0], preprocessor).empty
