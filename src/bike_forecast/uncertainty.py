"""Central prediction intervals derived only from saved predictive parameters."""

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson


INTERVAL_COLUMNS = ("lower_80", "upper_80", "lower_95", "upper_95")
POINT_ONLY_MODELS = {"seasonal_baseline", "ridge", "lasso"}


def _parameter(prediction: pd.DataFrame, name: str) -> np.ndarray:
    if name not in prediction:
        raise ValueError(f"Missing predictive parameter: {name}")
    values = prediction[name].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Predictive parameter {name} must be finite.")
    return values


def prediction_intervals(model_name: str, prediction: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with central 80%/95% intervals, or NaN if unavailable.

    Bayesian intervals retain the raw Gaussian center and negative endpoints.
    Total variance must be positive because this model includes strictly positive
    observation noise. Zero coefficient uncertainty is allowed.
    """
    if model_name not in POINT_ONLY_MODELS | {"poisson", "bayesian"}:
        raise ValueError(f"Unknown model: {model_name}")
    if not isinstance(prediction, pd.DataFrame):
        raise TypeError("Predictions must be a pandas DataFrame.")
    if prediction.empty or not prediction.columns.is_unique:
        raise ValueError("Predictions must be nonempty with unique column names.")
    result = prediction.copy()
    result[list(INTERVAL_COLUMNS)] = np.nan
    if model_name in POINT_ONLY_MODELS:
        return result

    if model_name == "poisson":
        means = _parameter(prediction, "poisson_mean")
        if (means <= 0).any():
            raise ValueError("Poisson means must be strictly positive.")
    else:
        means = _parameter(prediction, "raw_mean")
        variance = _parameter(prediction, "total_variance")
        if (variance <= 0).any():
            raise ValueError("Bayesian total variance must be strictly positive.")
        if "noise_variance" in prediction and (_parameter(prediction, "noise_variance") <= 0).any():
            raise ValueError("Bayesian noise variance must be strictly positive.")
        if "coefficient_variance" in prediction and (_parameter(prediction, "coefficient_variance") < 0).any():
            raise ValueError("Bayesian coefficient variance must be nonnegative.")

    for label, tail in (("80", 0.1), ("95", 0.025)):
        if model_name == "poisson":
            lower, upper = poisson.ppf(tail, means), poisson.ppf(1 - tail, means)
        else:
            half_width = norm.ppf(1 - tail) * np.sqrt(variance)
            lower, upper = means - half_width, means + half_width
        if not np.isfinite(lower).all() or not np.isfinite(upper).all():
            raise ValueError("Predictive parameters produced nonfinite interval endpoints.")
        result[f"lower_{label}"] = lower
        result[f"upper_{label}"] = upper
    return result
