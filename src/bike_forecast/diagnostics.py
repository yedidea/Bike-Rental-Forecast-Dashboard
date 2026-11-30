"""Summarize frozen test forecasts and preserve inspectable error evidence."""

import numpy as np
import pandas as pd

from .evaluation import (
    interval_coverage,
    mean_absolute_error,
    mean_interval_width,
    poisson_negative_log_probability,
    root_mean_squared_error,
)
from .features import CALENDAR_FEATURES, build_features, input_details
from .prediction import MODEL_ORDER


INTERVAL_MODELS = ("poisson", "bayesian")
INPUT_DETAIL_COLUMNS = [
    "timestamp", "model", "feature", "raw_value", "source_start", "source_end",
    "source_kind", "missing", "replacement", "value", "used_by_model",
]


def _test_rows(predictions):
    required = {"timestamp", "period", "model"}
    if not required.issubset(predictions.columns):
        raise ValueError("Predictions require timestamp, period and model columns.")
    test = predictions.loc[predictions["period"].eq("test")].copy()
    if test.empty:
        raise ValueError("No observed test forecasts are available.")
    test["timestamp"] = pd.to_datetime(test["timestamp"], errors="raise")
    if test["timestamp"].isna().any() or test.duplicated(["model", "timestamp"]).any():
        raise ValueError("Test forecasts need valid, unique timestamps per model.")
    return test


def _interval_summary(rows, level):
    if rows.empty:
        return {"n": 0, "coverage": np.nan, "mean_width": np.nan}
    lower, upper = rows[f"lower_{level}"], rows[f"upper_{level}"]
    return {
        "n": len(rows),
        "coverage": interval_coverage(rows["actual_count"], lower, upper),
        "mean_width": mean_interval_width(lower, upper),
    }


def summarize_test(predictions: pd.DataFrame, config: dict):
    """Return full-test scores, grouped interval audits and default residuals."""
    test = _test_rows(predictions)
    if set(test["model"]) != set(MODEL_ORDER):
        raise ValueError("Test comparison requires all five forecasting methods.")
    default = config["default_model"]
    if default not in MODEL_ORDER:
        raise ValueError("The saved default must be one of the five forecasting methods.")
    if not test["hour"].isin(range(24)).all() or not test["workingday"].isin([0, 1]).all():
        raise ValueError("Test calendar groups require hour 0–23 and workingday 0/1.")
    reference = test.loc[test["model"].eq(MODEL_ORDER[0])].set_index("timestamp").sort_index()
    metrics, coverage = [], []
    for name in MODEL_ORDER:
        rows = test.loc[test["model"].eq(name)].sort_values("timestamp")
        indexed = rows.set_index("timestamp")
        if not indexed.index.equals(reference.index):
            raise ValueError("All models must score the same observed test hours.")
        if not np.array_equal(indexed["actual_count"], reference["actual_count"]):
            raise ValueError("Test outcomes must agree across models at each timestamp.")
        metric = {
            "model": name, "period": "test", "n_test": len(rows),
            "mae": mean_absolute_error(rows["actual_count"], rows["point_forecast"]),
            "rmse": root_mean_squared_error(rows["actual_count"], rows["point_forecast"]),
            "training_time_seconds": config["selected_settings"][name]["fit_seconds"],
            "is_default": name == default,
            "mean_negative_log_probability": np.nan,
            "coverage_80": np.nan, "mean_width_80": np.nan,
            "coverage_95": np.nan, "mean_width_95": np.nan,
        }
        if name == "poisson":
            losses = poisson_negative_log_probability(rows["actual_count"], rows["poisson_mean"])
            metric["mean_negative_log_probability"] = float(np.mean(losses))
        if name in INTERVAL_MODELS:
            groups = [("overall", "", rows)]
            groups += [("hour", hour, rows.loc[rows["hour"].eq(hour)]) for hour in range(24)]
            groups += [("workingday", value, rows.loc[rows["workingday"].eq(value)]) for value in (0, 1)]
            for level in (80, 95):
                for group_by, group_value, group in groups:
                    summary = _interval_summary(group, level)
                    coverage.append({
                        "model": name, "period": "test", "nominal_level": level / 100,
                        "group_by": group_by, "group_value": group_value, **summary,
                    })
                    if group_by == "overall":
                        metric[f"coverage_{level}"] = summary["coverage"]
                        metric[f"mean_width_{level}"] = summary["mean_width"]
        metrics.append(metric)

    default_rows = test.loc[test["model"].eq(default)]
    residuals = []
    for hour in range(24):
        group = default_rows.loc[default_rows["hour"].eq(hour)]
        residuals.append({
            "model": default, "period": "test", "hour": hour, "n": len(group),
            "mean_signed_residual": float(group["signed_residual"].mean()) if len(group) else np.nan,
        })
    return pd.DataFrame(metrics), pd.DataFrame(coverage), pd.DataFrame(residuals)


def largest_errors(predictions: pd.DataFrame, default_model: str, n: int = 10):
    """Rank default-model test errors, breaking equal absolute errors by time."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError("n must be a positive integer.")
    if default_model not in MODEL_ORDER:
        raise ValueError("Unknown default model.")
    test = _test_rows(predictions)
    errors = test.loc[test["model"].eq(default_model)]
    if errors.empty:
        raise ValueError("No test forecasts exist for the saved default model.")
    if not np.isfinite(errors["absolute_error"]).all() or (errors["absolute_error"] < 0).any():
        raise ValueError("Absolute errors must be finite and nonnegative.")
    errors = errors.sort_values(["absolute_error", "timestamp"], ascending=[False, True]).head(n).copy()
    errors.insert(0, "rank", np.arange(1, len(errors) + 1))
    return errors.reset_index(drop=True)


def error_inputs(observations: pd.DataFrame, errors: pd.DataFrame, preprocessor):
    """Preserve calendar origin and seven historical sources for each error."""
    if errors.empty:
        return pd.DataFrame(columns=INPUT_DETAIL_COLUMNS)
    targets = pd.DatetimeIndex(errors["timestamp"])
    raw_features = build_features(observations, targets)
    details = []
    for error, (_, raw) in zip(errors.itertuples(index=False), raw_features.iterrows(), strict=True):
        target, model = pd.Timestamp(error.timestamp), error.model
        if model not in MODEL_ORDER:
            raise ValueError(f"Unknown model: {model}")
        for feature in CALENDAR_FEATURES:
            details.append({
                "timestamp": target, "model": model, "feature": feature,
                "raw_value": raw[feature], "source_start": target, "source_end": target,
                "source_kind": "calendar", "missing": False, "replacement": np.nan,
                "value": raw[feature],
                "used_by_model": model != "seasonal_baseline" or feature in ("hour", "workingday"),
            })
        for history in input_details(observations, target, preprocessor.medians_).to_dict("records"):
            details.append({
                "timestamp": target, "model": model, **history,
                "source_kind": "window" if history["feature"] == "cnt_mean_24h" else "observation",
                "used_by_model": model != "seasonal_baseline",
            })
    return pd.DataFrame(details, columns=INPUT_DETAIL_COLUMNS)
