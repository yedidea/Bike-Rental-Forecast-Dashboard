"""Shared small chronological dataset and fitted models for workflow checks."""

import numpy as np
import pandas as pd
import pytest

from bike_forecast.training import train_and_save


@pytest.fixture(scope="session")
def trained_run(tmp_path_factory):
    """Provide enough training history for every lag and separate later periods."""
    directory = tmp_path_factory.mktemp("trained_run")
    timestamps = pd.date_range("2012-04-17", "2012-05-02 23:00", freq="h").append(
        pd.date_range("2012-08-01", periods=4, freq="h")
    )
    rng = np.random.default_rng(2026)
    workingday = (timestamps.day_of_week < 5).astype(int)
    source = pd.DataFrame({
        "dteday": timestamps.strftime("%Y-%m-%d"),
        "hr": timestamps.hour,
        "holiday": np.zeros(len(timestamps), dtype=int),
        "workingday": workingday,
        "cnt": rng.poisson(20 + 2 * timestamps.hour + 15 * workingday),
        "temp": rng.uniform(0.2, 0.8, len(timestamps)),
        "hum": rng.uniform(0.2, 0.9, len(timestamps)),
        "windspeed": rng.uniform(0.05, 0.4, len(timestamps)),
    })
    path = directory / "hour.csv"
    source.to_csv(path, index=False)
    output = directory / "artifacts"
    bundle = train_and_save(path, output)
    return path, output, bundle
