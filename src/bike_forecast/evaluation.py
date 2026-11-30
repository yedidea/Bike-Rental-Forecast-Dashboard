"""Outcome-based scores, kept outside feature construction and prediction."""

import numpy as np
from scipy.stats import poisson


def _finite_vectors(*values) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.asarray(value, dtype=float) for value in values)
    if any(array.ndim != 1 or array.size == 0 for array in arrays):
        raise ValueError("Scores require nonempty one-dimensional arrays.")
    if any(array.shape != arrays[0].shape for array in arrays):
        raise ValueError("Score arrays must have equal lengths.")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("Score arrays must contain only finite values.")
    return arrays


def _validate_counts(actual: np.ndarray) -> None:
    if (actual < 0).any() or (actual != np.floor(actual)).any():
        raise ValueError("Actual outcomes must be nonnegative integer rental counts.")


def _validate_endpoints(lower: np.ndarray, upper: np.ndarray) -> None:
    if (lower > upper).any():
        raise ValueError("Lower interval endpoints must not exceed upper endpoints.")


def mean_absolute_error(actual, predicted) -> float:
    """Average absolute count error, without rounding point forecasts."""
    actual, predicted = _finite_vectors(actual, predicted)
    _validate_counts(actual)
    return float(np.mean(np.abs(actual - predicted)))


def root_mean_squared_error(actual, predicted) -> float:
    """Square root of the average squared count error."""
    actual, predicted = _finite_vectors(actual, predicted)
    _validate_counts(actual)
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def interval_coverage(actual, lower, upper) -> float:
    """Fraction of recorded outcomes inside inclusive saved endpoints."""
    actual, lower, upper = _finite_vectors(actual, lower, upper)
    _validate_counts(actual)
    _validate_endpoints(lower, upper)
    return float(np.mean((lower <= actual) & (actual <= upper)))


def mean_interval_width(lower, upper) -> float:
    """Average upper-minus-lower width, preserving negative Gaussian bounds."""
    lower, upper = _finite_vectors(lower, upper)
    _validate_endpoints(lower, upper)
    return float(np.mean(upper - lower))


def poisson_negative_log_probability(actual, means) -> np.ndarray:
    """Per-hour natural-log loss from the Poisson law, evaluated in log space."""
    actual, means = _finite_vectors(actual, means)
    _validate_counts(actual)
    if (means <= 0).any():
        raise ValueError("Poisson means must be strictly positive.")
    loss = -poisson.logpmf(actual, means)
    if not np.isfinite(loss).all():
        raise ValueError("Counts and means produced nonfinite Poisson log probabilities.")
    return loss
