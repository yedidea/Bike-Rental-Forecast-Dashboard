"""Read the hourly source without inventing observations or changing the CSV."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# End boundaries are exclusive, so the last hour of each specified day is included.
PERIODS = {
    "training": ("2011-01-01", "2012-05-01"),
    "validation": ("2012-05-01", "2012-08-01"),
    "test": ("2012-08-01", "2013-01-01"),
}
REQUIRED_COLUMNS = {
    "dteday", "hr", "cnt", "holiday", "workingday", "temp", "hum", "windspeed"
}
# UCI hour.csv observation schema; dteday/hr form the timestamp key. The source
# row identifier instant and any extra import metadata do not define an observation.
OBSERVATION_COLUMNS = (
    "season", "yr", "mnth", "holiday", "weekday", "workingday",
    "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt",
)


@dataclass
class AuditResult:
    observations: pd.DataFrame
    audit: pd.DataFrame


def split_periods(observations: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Assign observed targets to the lecturer's fixed chronological periods."""
    return {
        name: observations.loc[(observations.index >= start) & (observations.index < end)].copy()
        for name, (start, end) in PERIODS.items()
    }


def read_and_audit(path: str | Path) -> AuditResult:
    """Retain valid, unambiguous observations and explain every exclusion.

    Conflicts are checked before filtering targets: a valid row cannot silently
    win against a conflicting invalid row at the same timestamp.
    Equivalence compares the UCI observation fields present in the source;
    identifiers and extra metadata are preserved but do not create conflicts.
    """
    source = pd.read_csv(path)
    missing_columns = REQUIRED_COLUMNS.difference(source.columns)
    if missing_columns:
        raise ValueError(f"Missing required source columns: {sorted(missing_columns)}")

    day_text = source["dteday"].astype("string")
    dates = pd.to_datetime(
        day_text.where(day_text.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)),
        format="%Y-%m-%d", errors="coerce",
    )
    hours = pd.to_numeric(source["hr"], errors="coerce")
    valid_hours = hours.between(0, 23) & hours.eq(hours.round())
    timestamps = dates + pd.to_timedelta(hours.where(valid_hours, 0), unit="h")
    timestamps = timestamps.where(valid_hours)
    counts = pd.to_numeric(source["cnt"], errors="coerce")
    valid_counts = (
        np.isfinite(counts) & counts.ge(0) & counts.eq(counts.round())
        & counts.lt(2**63)
    )

    reasons = pd.Series("", index=source.index, dtype="string")
    reasons.loc[timestamps.isna()] = "invalid_timestamp"
    duplicate_groups = 0
    conflict_groups = 0
    observation_columns = [column for column in OBSERVATION_COLUMNS if column in source.columns]
    for _, indices in timestamps.dropna().groupby(timestamps.dropna(), sort=False).groups.items():
        if len(indices) < 2:
            continue
        duplicate_groups += 1
        if len(source.loc[indices, observation_columns].drop_duplicates()) == 1:
            reasons.loc[indices[1:]] = "identical_duplicate"
        else:
            conflict_groups += 1
            reasons.loc[indices] = "conflicting_duplicate"
    reasons.loc[reasons.eq("") & ~valid_counts] = "invalid_target"

    retained = reasons.eq("")
    observations = source.loc[retained].copy()
    observations.index = pd.DatetimeIndex(timestamps.loc[retained], name="timestamp")
    observations["cnt"] = counts.loc[retained].to_numpy(dtype=np.int64)
    observations["hr"] = hours.loc[retained].to_numpy(dtype=np.int64)
    observations = observations.sort_index()

    records = []

    def record(scope: str, metric: str, count: int, detail: str = "") -> None:
        records.append({"scope": scope, "metric": metric, "count": int(count), "detail": detail})

    record("full", "source_rows", len(source))
    record("full", "source_timestamps_ordered", timestamps.dropna().is_monotonic_increasing,
           "1 means nondecreasing; retained observations are sorted chronologically")
    record("full", "duplicate_timestamp_groups", duplicate_groups,
           "Compared UCI observation fields: " + ", ".join(observation_columns))
    record("full", "conflicting_timestamp_groups", conflict_groups)
    record("full", "invalid_target_rows", (~valid_counts).sum(),
           "Finding includes rows excluded first for timestamp/duplicate reasons")

    for reason in ("invalid_timestamp", "invalid_target", "identical_duplicate", "conflicting_duplicate"):
        excluded = reasons.eq(reason)
        row_numbers = ",".join(str(index + 2) for index in source.index[excluded])
        record("full", f"excluded_{reason}_rows", excluded.sum(), f"CSV line numbers: {row_numbers}")
    record("full", "excluded_rows", (~retained).sum(), "Each excluded source row has exactly one reason")

    # Invalid weather is missing history, not a reason to discard an observed target.
    for column in ("temp", "hum", "windspeed"):
        numeric = pd.to_numeric(observations[column], errors="coerce")
        invalid = ~np.isfinite(numeric) | ~numeric.between(0, 1)
        record("full", f"missing_or_invalid_{column}_rows", invalid.sum(),
               "Retained row; unavailable/nonfinite/out-of-[0,1] normalized predictor becomes missing")
        observations[column] = numeric.mask(invalid)
    for column in ("holiday", "workingday"):
        numeric = pd.to_numeric(observations[column], errors="coerce")
        if not numeric.isin([0, 1]).all():
            bad = observations.index[~numeric.isin([0, 1])].astype(str).tolist()
            raise ValueError(f"Invalid binary calendar field {column} at {bad[:5]}")
        observations[column] = numeric.astype(np.int64)

    valid_times = timestamps.dropna()
    expected_full = (
        pd.date_range(valid_times.min(), valid_times.max(), freq="h")
        if len(valid_times) else pd.DatetimeIndex([])
    )
    record("full", "expected_hours", len(expected_full), "Inclusive span of parseable source timestamps")
    record("full", "observed_hours", len(observations))
    record("full", "missing_hours", len(expected_full.difference(observations.index)),
           "Missing targets remain absent; excluded timestamps count as missing")
    record("full", "observed_zero_counts", observations["cnt"].eq(0).sum())

    for name, (start, end) in PERIODS.items():
        source_in_period = timestamps.ge(start) & timestamps.lt(end)
        period = observations.loc[(observations.index >= start) & (observations.index < end)]
        calendar = pd.date_range(start, end, freq="h", inclusive="left")
        record(name, "source_rows", source_in_period.sum())
        record(name, "expected_hours", len(calendar), f"[{start}, {end})")
        record(name, "observed_hours", len(period))
        record(name, "missing_hours", len(calendar.difference(period.index)))
        record(name, "excluded_rows", (source_in_period & ~retained).sum())
        for reason in ("invalid_target", "identical_duplicate", "conflicting_duplicate"):
            record(name, f"excluded_{reason}_rows", (source_in_period & reasons.eq(reason)).sum())
    in_any_period = timestamps.ge(PERIODS["training"][0]) & timestamps.lt(PERIODS["test"][1])
    record("unassigned", "invalid_timestamp_rows", timestamps.isna().sum(),
           "Invalid timestamps cannot reliably be assigned to a chronological period")
    record("outside_periods", "observed_hours", (retained & ~in_any_period).sum(),
           "Retained in source history; not fitted or scored in the prescribed periods")
    return AuditResult(observations, pd.DataFrame(records))
