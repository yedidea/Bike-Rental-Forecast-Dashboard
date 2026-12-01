from datetime import date

import pandas as pd
import pytest

from bike_forecast.ui.compare import filter_forecasts
from bike_forecast.ui.overview import filter_observations, hourly_counts, hourly_patterns


def test_overview_date_filter_includes_last_day_and_preserves_source():
    index = pd.to_datetime(["2012-01-01 23:00", "2012-01-02 00:00", "2012-01-02 23:00", "2012-01-03 00:00"])
    data = pd.DataFrame({"cnt": [1, 0, 3, 4], "workingday": [0, 1, 1, 1]}, index=index)
    before = data.copy()
    selected = filter_observations(data, date(2012, 1, 2), date(2012, 1, 2))
    assert selected.index.tolist() == index[1:3].tolist()
    assert selected["cnt"].tolist() == [0, 3]
    selected.iloc[0, 0] = 999
    pd.testing.assert_frame_equal(data, before)


def test_hourly_timeline_keeps_missing_timestamps_and_observed_zero_distinct():
    index = pd.to_datetime(["2012-01-02 04:00", "2012-01-02 06:00"])
    data = pd.DataFrame({"cnt": [0, 3]}, index=index)
    timeline = hourly_counts(data, "2012-01-02", "2012-01-02")
    assert len(timeline) == 24
    assert timeline.isna().sum() == 22
    assert timeline.loc["2012-01-02 04:00"] == 0
    assert pd.isna(timeline.loc["2012-01-02 05:00"])
    assert timeline.loc["2012-01-02 06:00"] == 3


def test_hourly_patterns_compute_observed_group_sizes_and_empty_means():
    data = pd.DataFrame({"cnt": [0, 10, 6], "workingday": [0, 0, 1]},
                        index=pd.to_datetime(["2012-01-01 08:00", "2012-01-07 08:00", "2012-01-02 08:00"]))
    groups = hourly_patterns(data).set_index(["hour", "workingday"])
    assert len(groups) == 48
    assert groups.loc[(8, 0), "mean_count"] == 5
    assert groups.loc[(8, 0), "n"] == 2
    assert groups.loc[(8, 1), "mean_count"] == 6
    assert groups.loc[(8, 1), "n"] == 1
    assert groups.loc[(9, 1), "n"] == 0
    assert pd.isna(groups.loc[(9, 1), "mean_count"])
    empty = hourly_patterns(data.iloc[:0])
    assert empty["n"].eq(0).all()
    assert empty["mean_count"].isna().all()


def test_compare_exports_exact_model_test_date_rows_without_altering_saved_values():
    predictions = pd.DataFrame({
        "timestamp": pd.to_datetime(["2012-08-02 00:00", "2012-08-01 23:00", "2012-08-01 00:00",
                                     "2012-08-01 12:00", "2012-08-01 12:00"]),
        "period": ["test", "test", "test", "test", "validation"],
        "model": ["ridge", "ridge", "ridge", "lasso", "ridge"],
        "point_forecast": [5.1, 3.123456789, 0.0, 2.0, 1.0],
        "actual_count": [5, 3, 0, 2, 1],
    })
    before = predictions.copy()
    selected = filter_forecasts(predictions, "ridge", "2012-08-01", "2012-08-01")
    assert selected.index.tolist() == [2, 1]
    assert selected["point_forecast"].tolist() == [0.0, 3.123456789]
    assert selected["model"].eq("ridge").all()
    assert selected["period"].eq("test").all()
    assert filter_forecasts(predictions, "poisson", "2012-08-01", "2012-08-01").empty
    pd.testing.assert_frame_equal(predictions, before)


def test_date_helpers_reject_reversed_ranges_and_unknown_models():
    data = pd.DataFrame({"cnt": [1]}, index=pd.to_datetime(["2012-08-01"]))
    with pytest.raises(ValueError, match="From date"):
        filter_observations(data, "2012-08-02", "2012-08-01")
    with pytest.raises(ValueError, match="From date"):
        filter_forecasts(pd.DataFrame(), "ridge", "2012-08-02", "2012-08-01")
    with pytest.raises(ValueError, match="five saved"):
        filter_forecasts(pd.DataFrame(), "unknown", "2012-08-01", "2012-08-01")
