import numpy as np
import pandas as pd
import pytest

from bike_forecast.features import (
    CALENDAR_FEATURES, HISTORICAL_FEATURES, build_features, input_details,
)


def observations(index):
    index = pd.DatetimeIndex(index, name="timestamp")
    return pd.DataFrame({
        "cnt": np.arange(1, len(index) + 1, dtype=float),
        "temp": 0.4, "hum": 0.5, "windspeed": 0.2,
        "holiday": 0, "workingday": 1,
        "instant": np.arange(len(index)), "casual": 1, "registered": 2,
    }, index=index)


def test_exact_lags_do_not_skip_missing_hour_and_zero_is_observed():
    data = observations(pd.to_datetime([
        "2011-01-02 04:00", "2011-01-02 06:00", "2011-01-02 07:00",
    ]))
    data.loc["2011-01-02 06:00", "cnt"] = 0
    features = build_features(data)
    assert pd.isna(features.loc["2011-01-02 06:00", "cnt_lag_1h"])
    assert features.loc["2011-01-02 07:00", "cnt_lag_1h"] == 0
    assert features.loc["2011-01-02 07:00", "weekday"] == 0
    assert features.columns.tolist() == CALENDAR_FEATURES + HISTORICAL_FEATURES


def test_complete_previous_day_mean_and_lag_provenance():
    data = observations(pd.date_range("2011-01-01", periods=25, freq="h"))
    target = data.index[-1]
    features = build_features(data, pd.DatetimeIndex([target]))
    assert features.iloc[0]["cnt_mean_24h"] == 12.5
    assert features.iloc[0]["cnt_lag_24h"] == 1
    incomplete = data.drop(data.index[10])
    assert pd.isna(build_features(incomplete, pd.DatetimeIndex([target])).iloc[0]["cnt_mean_24h"])
    medians = dict.fromkeys(HISTORICAL_FEATURES, 120)
    details = input_details(incomplete, target, medians).set_index("feature")
    mean = details.loc["cnt_mean_24h"]
    assert mean["source_start"] == target - pd.Timedelta(hours=24)
    assert mean["source_end"] == target - pd.Timedelta(hours=1)
    assert mean["missing"]
    assert pd.isna(mean["raw_value"])
    assert mean["replacement"] == mean["value"] == 120
    assert pd.isna(details.loc["cnt_lag_1h", "replacement"])
    assert not details.loc["cnt_lag_1h", "missing"]


def test_previous_week_and_cross_period_sources_are_exact():
    data = observations(pd.date_range("2012-04-24", "2012-05-01", freq="h"))
    target = pd.Timestamp("2012-05-01")
    row = build_features(data, pd.DatetimeIndex([target])).iloc[0]
    assert row["cnt_lag_168h"] == data.loc["2012-04-24", "cnt"].iloc[0]
    assert row["cnt_lag_24h"] == data.loc[pd.Timestamp("2012-04-30"), "cnt"]
    assert row["cnt_lag_1h"] == data.loc[pd.Timestamp("2012-04-30 23:00"), "cnt"]


def test_target_and_future_outcomes_cannot_change_features():
    data = observations(pd.date_range("2012-08-01", periods=200, freq="h"))
    target = data.index[180]
    before = build_features(data, pd.DatetimeIndex([target]))
    changed = data.copy()
    forbidden = ["cnt", "temp", "hum", "windspeed", "casual", "registered", "instant"]
    changed.loc[target:, forbidden] = -123456
    pd.testing.assert_frame_equal(build_features(changed, pd.DatetimeIndex([target])), before)
    changed.loc[target - pd.Timedelta(hours=1), "cnt"] = 999
    after = build_features(changed, pd.DatetimeIndex([target]))
    assert after.iloc[0]["cnt_lag_1h"] == 999
    assert after.iloc[0]["cnt_mean_24h"] != before.iloc[0]["cnt_mean_24h"]


def test_single_hour_matches_batch_with_source_order_and_target_order_independent():
    data = observations(pd.date_range("2012-08-01", periods=180, freq="h"))
    batch = build_features(data.iloc[::-1])
    for target in (data.index[1], data.index[-1]):
        single = build_features(data, pd.DatetimeIndex([target]))
        pd.testing.assert_frame_equal(single, batch.loc[[target]])


def test_zero_provenance_never_uses_median():
    data = observations(pd.date_range("2012-08-01", periods=2, freq="h"))
    data.iloc[0, data.columns.get_loc("cnt")] = 0
    details = input_details(data, data.index[1], dict.fromkeys(HISTORICAL_FEATURES, 120))
    lag = details.set_index("feature").loc["cnt_lag_1h"]
    assert lag["raw_value"] == lag["value"] == 0
    assert not lag["missing"]
    assert pd.isna(lag["replacement"])


def test_unobserved_target_is_not_a_fabricated_forecast():
    data = observations(pd.date_range("2012-08-01", periods=2, freq="h"))
    with pytest.raises(ValueError, match="Every target must be an observed timestamp"):
        build_features(data, pd.DatetimeIndex(["2012-08-02"]))


def test_duplicate_source_timestamps_fail_clearly():
    data = observations(pd.DatetimeIndex(["2012-08-01", "2012-08-01"]))
    with pytest.raises(ValueError, match="unique DatetimeIndex"):
        build_features(data)
