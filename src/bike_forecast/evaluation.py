"""Outcome-based validation, kept outside feature construction and prediction."""

import numpy as np


def mean_absolute_error(actual, predicted) -> float:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("MAE requires nonempty, equally sized one-dimensional arrays.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("MAE requires finite observations and predictions.")
    return float(np.mean(np.abs(actual - predicted)))
