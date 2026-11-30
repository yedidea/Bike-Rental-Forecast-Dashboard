import numpy as np
import pandas as pd
import pytest

from bike_forecast.data import read_and_audit, split_periods


def source_row(timestamp, count=5, **changes):
    timestamp = pd.Timestamp(timestamp)
    row = {
        "dteday": timestamp.strftime("%Y-%m-%d"), "hr": timestamp.hour,
        "cnt": count, "holiday": 0, "workingday": 1,
        "temp": 0.4, "hum": 0.5, "windspeed": 0.2,
    }
    return row | changes


def write_source(tmp_path, rows):
    path = tmp_path / "hour.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def metric(audit, name, scope="full"):
    return audit.loc[(audit["scope"] == scope) & (audit["metric"] == name), "count"].item()


def test_splits_include_last_day_and_exclude_next_period_start():
    index = pd.to_datetime([
        "2010-12-31 23:00", "2011-01-01", "2012-04-30 23:00",
        "2012-05-01", "2012-07-31 23:00", "2012-08-01",
        "2012-12-31 23:00", "2013-01-01",
    ], format="mixed")
    observed = pd.DataFrame({"cnt": range(len(index))}, index=index)
    periods = split_periods(observed)
    assert periods["training"].index.tolist() == index[1:3].tolist()
    assert periods["validation"].index.tolist() == index[3:5].tolist()
    assert periods["test"].index.tolist() == index[5:7].tolist()


def test_audit_preserves_zero_missing_hours_and_original_file(tmp_path):
    path = write_source(tmp_path, [
        source_row("2011-01-02 06:00", 2),
        source_row("2011-01-02 04:00", 0),
    ])
    original = path.read_bytes()
    result = read_and_audit(path)
    assert path.read_bytes() == original
    assert result.observations.index.is_monotonic_increasing
    assert result.observations["cnt"].tolist() == [0, 2]
    assert pd.Timestamp("2011-01-02 05:00") not in result.observations.index
    assert metric(result.audit, "source_timestamps_ordered") == 0
    assert metric(result.audit, "expected_hours") == 3
    assert metric(result.audit, "missing_hours") == 1
    assert metric(result.audit, "observed_zero_counts") == 1
    assert metric(result.audit, "expected_hours", "training") == 11664


def test_duplicate_resolution_and_exclusion_accounting(tmp_path):
    same = source_row("2012-05-01 00:00")
    rows = [
        same, same.copy(),
        source_row("2012-05-01 01:00", 8), source_row("2012-05-01 01:00", 9),
        source_row("2012-05-01 02:00", -1),
        source_row("2012-05-01 03:00", 2.5),
        source_row("2012-05-01 04:00", np.inf),
        source_row("2012-05-01 05:00", 0),
        source_row("2012-05-01 06:00", dteday="not-a-date"),
        source_row("2012-05-01 07:00", hr=24),
    ]
    result = read_and_audit(write_source(tmp_path, rows))
    assert result.observations["cnt"].tolist() == [5, 0]
    assert metric(result.audit, "duplicate_timestamp_groups") == 2
    assert metric(result.audit, "excluded_identical_duplicate_rows") == 1
    assert metric(result.audit, "excluded_conflicting_duplicate_rows") == 2
    assert metric(result.audit, "excluded_invalid_target_rows") == 3
    assert metric(result.audit, "excluded_invalid_timestamp_rows") == 2
    assert metric(result.audit, "excluded_rows") == len(rows) - len(result.observations)
    assert metric(result.audit, "excluded_rows", "validation") == 6
    assert metric(result.audit, "invalid_timestamp_rows", "unassigned") == 2


def test_conflict_does_not_silently_choose_valid_target(tmp_path):
    rows = [source_row("2011-01-01", 5), source_row("2011-01-01", -2)]
    result = read_and_audit(write_source(tmp_path, rows))
    assert result.observations.empty
    assert metric(result.audit, "excluded_conflicting_duplicate_rows") == 2
    assert metric(result.audit, "missing_hours") == 1


def test_duplicate_observations_ignore_row_identifiers(tmp_path):
    rows = [
        source_row("2012-05-01", instant=1, row_id="original", index=10),
        source_row("2012-05-01", instant=2, row_id="copy", index=11),
        source_row("2012-05-01 01:00", 0, instant=3, row_id="next", index=12),
    ]
    result = read_and_audit(write_source(tmp_path, rows))
    assert result.observations["cnt"].tolist() == [5, 0]
    assert result.observations["instant"].tolist() == [1, 3]
    assert result.observations.iloc[0]["row_id"] == "original"
    assert metric(result.audit, "duplicate_timestamp_groups") == 1
    assert metric(result.audit, "conflicting_timestamp_groups") == 0
    assert metric(result.audit, "excluded_identical_duplicate_rows") == 1
    assert metric(result.audit, "excluded_conflicting_duplicate_rows") == 0
    for scope in ("full", "validation"):
        assert metric(result.audit, "source_rows", scope) == (
            metric(result.audit, "observed_hours", scope)
            + metric(result.audit, "excluded_rows", scope)
        )


@pytest.mark.parametrize("field, first, second", [
    ("cnt", 5, 6), ("temp", 0.4, 0.5), ("hum", 0.5, 0.6),
    ("windspeed", 0.2, 0.3), ("holiday", 0, 1), ("workingday", 1, 0),
    ("season", 2, 3), ("yr", 1, 0), ("mnth", 5, 6), ("weekday", 2, 3),
    ("weathersit", 1, 2), ("atemp", 0.4, 0.5),
    ("casual", 2, 3), ("registered", 3, 2),
])
def test_meaningful_observation_conflicts_exclude_entire_timestamp(tmp_path, field, first, second):
    rows = [
        source_row("2012-05-01", instant=1, **{field: first}),
        source_row("2012-05-01", instant=2, **{field: second}),
        source_row("2012-05-01", instant=3, **{field: first}),
        source_row("2012-05-01 01:00", 0, instant=4, **{field: first}),
    ]
    result = read_and_audit(write_source(tmp_path, rows))
    assert result.observations.index.tolist() == [pd.Timestamp("2012-05-01 01:00")]
    assert metric(result.audit, "conflicting_timestamp_groups") == 1
    assert metric(result.audit, "excluded_conflicting_duplicate_rows") == 3
    assert metric(result.audit, "excluded_identical_duplicate_rows") == 0
    assert metric(result.audit, "missing_hours") == 1
    for scope in ("full", "validation"):
        assert metric(result.audit, "source_rows", scope) == (
            metric(result.audit, "observed_hours", scope)
            + metric(result.audit, "excluded_rows", scope)
        )


@pytest.mark.parametrize("hour", [-1, 0.5, 24, np.inf, "bad"])
def test_invalid_hours_are_excluded_instead_of_normalized(tmp_path, hour):
    result = read_and_audit(write_source(tmp_path, [source_row("2011-01-01", hr=hour)]))
    assert result.observations.empty
    assert metric(result.audit, "excluded_invalid_timestamp_rows") == 1


def test_invalid_weather_becomes_missing_without_removing_target(tmp_path):
    rows = [source_row("2011-01-01", temp=np.inf, hum="bad", windspeed=-1)]
    result = read_and_audit(write_source(tmp_path, rows))
    assert len(result.observations) == 1
    assert result.observations[["temp", "hum", "windspeed"]].isna().all().all()
    assert metric(result.audit, "missing_or_invalid_temp_rows") == 1


def test_invalid_calendar_fails_clearly(tmp_path):
    path = write_source(tmp_path, [source_row("2011-01-01", holiday=2)])
    with pytest.raises(ValueError, match="Invalid binary calendar field holiday"):
        read_and_audit(path)


def test_missing_required_column_fails_clearly(tmp_path):
    row = source_row("2011-01-01")
    del row["hum"]
    with pytest.raises(ValueError, match="Missing required source columns.*hum"):
        read_and_audit(write_source(tmp_path, [row]))
