"""Construct known calendar inputs and exact completed-hour history."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


CALENDAR_FEATURES = ["hour", "weekday", "month", "holiday", "workingday"]
HISTORICAL_FEATURES = [
    "cnt_lag_1h", "cnt_lag_24h", "cnt_lag_168h", "cnt_mean_24h",
    "temp_lag_1h", "hum_lag_1h", "windspeed_lag_1h",
]
LAG_SOURCES = {
    "cnt_lag_1h": ("cnt", 1),
    "cnt_lag_24h": ("cnt", 24),
    "cnt_lag_168h": ("cnt", 168),
    "temp_lag_1h": ("temp", 1),
    "hum_lag_1h": ("hum", 1),
    "windspeed_lag_1h": ("windspeed", 1),
}


def build_features(
    observations: pd.DataFrame, targets: pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Build raw inputs, without passing target outcomes to a predictor.

    Targets must be observed hours so their known holiday/working-day flags are
    available. Missing history remains NaN until training-fitted preprocessing.
    """
    if not isinstance(observations.index, pd.DatetimeIndex) or not observations.index.is_unique:
        raise ValueError("Observations must have a unique DatetimeIndex")
    if observations.index.tz is not None or observations.index.hasnans:
        raise ValueError("Observation timestamps must be valid, timezone-naive source hours")
    if not observations.index.equals(observations.index.floor("h")):
        raise ValueError("Observation timestamps must be aligned to whole hours")
    targets = observations.index if targets is None else pd.DatetimeIndex(targets)
    if not targets.isin(observations.index).all():
        raise ValueError("Every target must be an observed timestamp")
    targets = targets.rename("timestamp")
    calendar = observations.loc[targets, ["holiday", "workingday"]]
    if not calendar.isin([0, 1]).all().all():
        raise ValueError("Target holiday and workingday must be binary 0/1 values")
    features = pd.DataFrame(index=targets)
    features["hour"] = targets.hour
    features["weekday"] = (targets.day_of_week + 1) % 7
    features["month"] = targets.month
    features[["holiday", "workingday"]] = calendar.to_numpy(dtype=int)

    for feature, (column, lag) in LAG_SOURCES.items():
        values = pd.to_numeric(
            observations[column].reindex(targets - pd.Timedelta(hours=lag)), errors="coerce",
        ).to_numpy(dtype=float)
        features[feature] = np.where(np.isfinite(values), values, np.nan)

    # Each column names an exact earlier hour; an absent timestamp is never a zero.
    window = np.column_stack([
        pd.to_numeric(
            observations["cnt"].reindex(targets - pd.Timedelta(hours=lag)), errors="coerce",
        ).to_numpy(dtype=float)
        for lag in range(1, 25)
    ])
    complete = np.isfinite(window).all(axis=1)
    features["cnt_mean_24h"] = np.where(complete, window.mean(axis=1), np.nan)
    return features[CALENDAR_FEATURES + HISTORICAL_FEATURES]


def input_details(
    observations: pd.DataFrame, target: pd.Timestamp | str,
    medians: Mapping[str, float] | pd.Series,
) -> pd.DataFrame:
    """Return seven traceable raw history values and their saved replacements."""
    target = pd.Timestamp(target)
    raw = build_features(observations, pd.DatetimeIndex([target])).iloc[0]
    rows = []
    for feature in HISTORICAL_FEATURES:
        if feature == "cnt_mean_24h":
            start, end = target - pd.Timedelta(hours=24), target - pd.Timedelta(hours=1)
        else:
            _, lag = LAG_SOURCES[feature]
            start = end = target - pd.Timedelta(hours=lag)
        missing = bool(pd.isna(raw[feature]))
        replacement = float(medians[feature]) if missing else np.nan
        if missing and not np.isfinite(replacement):
            raise ValueError(f"No finite training median is available for {feature}")
        rows.append({
            "feature": feature, "raw_value": raw[feature],
            "source_start": start, "source_end": end, "missing": missing,
            "replacement": replacement, "value": replacement if missing else raw[feature],
        })
    return pd.DataFrame(rows)
