"""Fit on Training, select on Validation, and save the frozen Phase 1 models."""

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, PoissonRegressor, Ridge
from threadpoolctl import threadpool_limits

from .data import PERIODS, read_and_audit, split_periods
from .evaluation import mean_absolute_error
from .features import HISTORICAL_FEATURES, build_features
from .models import BayesianLinearRegression, SeasonalBaseline, estimate_noise_variance
from .prediction import MODEL_ORDER, ForecastBundle, predict_model
from .preprocessing import FeaturePreprocessor


ALPHA_GRIDS = {
    "ridge": (1e-4, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0),
    # Descending penalties let each Lasso fit start from the preceding solution.
    "lasso": (100.0, 10.0, 1.0, 0.1, 0.01, 0.001, 1e-4, 1e-5),
    "poisson": (1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0, 10.0),
    "bayesian": (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 0.001, 0.01, 0.1, 1.0),
}
NONZERO_TOLERANCE = 1e-8


def select_configurations(results):
    """Exact ties: smaller alpha within a method, then the agreed model priority."""
    required = {"model", "alpha", "validation_mae", "n_validation"}
    if not required.issubset(results.columns) or results.empty:
        raise ValueError("Missing validation selection results.")
    if set(results["model"]) != set(MODEL_ORDER):
        raise ValueError("Selection requires all five methods.")
    if not np.isfinite(results["validation_mae"]).all() or (results["validation_mae"] < 0).any():
        raise ValueError("Validation MAE must be finite and nonnegative.")
    if results["n_validation"].nunique() != 1 or (results["n_validation"] <= 0).any():
        raise ValueError("All candidates must score the same nonempty validation hours.")
    selected = {}
    for name in MODEL_ORDER:
        candidates = results.loc[results["model"] == name]
        selected[name] = candidates.sort_values(
            ["validation_mae", "alpha"], kind="stable", na_position="first"
        ).index[0]
    default = min(MODEL_ORDER, key=lambda name: results.loc[selected[name], "validation_mae"])
    return selected, default


def _make_model(name, alpha, noise_variance):
    if name == "ridge":
        return Ridge(alpha=alpha, solver="cholesky")
    if name == "lasso":
        return Lasso(alpha=alpha, max_iter=50_000, tol=1e-5, selection="cyclic", warm_start=True)
    if name == "poisson":
        return PoissonRegressor(alpha=alpha, max_iter=5_000, tol=1e-8)
    if name == "bayesian":
        return BayesianLinearRegression(alpha=alpha, noise_variance=noise_variance)
    raise ValueError(f"Unknown regression method: {name}")


def train_and_save(data_path, output_directory) -> ForecastBundle:
    """Never score Final Test or refit on Validation; refuse to overwrite a saved run."""
    output = Path(output_directory)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    audited = read_and_audit(data_path)
    periods = split_periods(audited.observations)
    if periods["training"].empty or periods["validation"].empty:
        raise ValueError("Training and validation must each contain observed targets.")
    # Later records cannot enter any fit, transformation or validation forecast.
    history = audited.observations.loc[
        audited.observations.index < pd.Timestamp(PERIODS["test"][0])
    ]
    train_features = build_features(history, periods["training"].index)
    validation_features = build_features(history, periods["validation"].index)
    y_train = periods["training"]["cnt"].to_numpy(dtype=float)
    preprocessing_start = perf_counter()
    preprocessor = FeaturePreprocessor().fit(train_features)
    x_train = preprocessor.transform(train_features)
    x_validation = preprocessor.transform(validation_features)
    preprocessing_seconds = perf_counter() - preprocessing_start

    results, fitted, lasso_coefficients = [], {}, []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        noise_start = perf_counter()
        noise_variance = estimate_noise_variance(x_train, y_train)
        noise_estimation_seconds = perf_counter() - noise_start
        for name in MODEL_ORDER:
            print(f"Fitting {name} on {len(y_train)} training hours...", flush=True)
            previous_model = None
            for alpha in (None,) if name == "seasonal_baseline" else ALPHA_GRIDS[name]:
                if name == "lasso" and previous_model is not None:
                    # Keep each fitted candidate independent for selection and persistence.
                    model = deepcopy(previous_model).set_params(alpha=alpha)
                else:
                    model = SeasonalBaseline() if alpha is None else _make_model(name, alpha, noise_variance)
                fit_start = perf_counter()
                model.fit(train_features if alpha is None else x_train, y_train)
                fit_seconds = perf_counter() - fit_start
                previous_model = model
                predictions = predict_model(name, model, validation_features, x_validation)
                # The outcome joins only after the forecast has been computed.
                mae = mean_absolute_error(periods["validation"]["cnt"], predictions["point_forecast"])
                candidate_id = len(results)
                fitted[candidate_id] = model
                results.append({
                    "model": name,
                    "alpha": alpha,
                    "noise_variance": noise_variance if name == "bayesian" else None,
                    "n_training": len(y_train),
                    "n_validation": len(predictions),
                    "validation_mae": mae,
                    "fit_seconds": fit_seconds,
                    "nonzero_coefficients": int(np.sum(np.abs(model.coef_) > NONZERO_TOLERANCE))
                    if name == "lasso" else None,
                })
                if name == "lasso":
                    for feature, coefficient in zip(
                        ["intercept", *preprocessor.feature_names_],
                        [model.intercept_, *model.coef_], strict=True,
                    ):
                        lasso_coefficients.append({
                            "alpha": alpha, "feature": feature, "coefficient": float(coefficient)
                        })

    results = pd.DataFrame(results)
    selected, default = select_configurations(results)
    results["selected"] = results.index.isin(selected.values())
    results["default"] = results["selected"] & results["model"].eq(default)
    models = {name: fitted[candidate_id] for name, candidate_id in selected.items()}
    selected_settings = {}
    for name, candidate_id in selected.items():
        row = results.loc[candidate_id]
        selected_settings[name] = {
            "alpha": None if pd.isna(row["alpha"]) else float(row["alpha"]),
            "validation_mae": float(row["validation_mae"]),
            "fit_seconds": float(row["fit_seconds"]),
        }
        if name == "bayesian":
            selected_settings[name]["noise_variance"] = noise_variance

    config = {
        "schema_version": 1,
        "phase": 1,
        "frozen": True,
        "dataset": {"file": Path(data_path).name},
        "periods": {name: {"start_inclusive": start, "end_exclusive": end}
                    for name, (start, end) in PERIODS.items()},
        "observed_counts": {name: len(frame) for name, frame in periods.items()},
        "default_model": default,
        "default_tie_priority": list(MODEL_ORDER),
        "candidate_tie_rule": "lowest alpha on an exact MAE tie",
        "selection_metric": "validation MAE on unrounded, zero-clipped linear point forecasts",
        "candidate_grids": ALPHA_GRIDS,
        "selected_settings": selected_settings,
        "preprocessor_reference": "models/preprocessor.joblib",
        "model_references": {name: f"models/{name}.joblib" for name in MODEL_ORDER},
        "preprocessing": {
            "feature_names": list(preprocessor.feature_names_),
            "medians": {key: float(value) for key, value in preprocessor.medians_.items()},
            "scaler_mean": preprocessor.scaler_.mean_.tolist(),
            "scaler_scale": preprocessor.scaler_.scale_.tolist(),
            "categories": [values.tolist() for values in preprocessor.encoder_.categories_],
            "categorical_columns": ["hour", "weekday", "month"],
            "scaled_columns": list(HISTORICAL_FEATURES),
            "unknown_categories": "all-zero one-hot block",
            "constant_columns": "StandardScaler scale=1",
            "all_missing_training_predictor": "error: no training median exists",
            "missing_flags": "seven binary flags determined before imputation",
        },
        "feature_rules": {
            "weekday": "Sunday=0",
            "history": "exact timestamp lookup; no target-hour count or weather",
            "mean_window": "t-24 through t-1, all 24 observations required",
            "weather_units": "original normalized UCI units",
            "excluded_predictors": ["instant", "cnt", "casual", "registered", "target-hour weather"],
        },
        "bayesian_noise_estimation": "training OLS RSS/(n-rank), floor 1e-8; intercept in design",
        "bayesian_prior": "zero mean Gaussian, precision alpha on every coefficient including intercept",
        "solver_settings": {"ridge": {"solver": "cholesky"},
                            "lasso": {"max_iter": 50000, "tol": 1e-5, "selection": "cyclic", "warm_start": True},
                            "poisson": {"max_iter": 5000, "tol": 1e-8}},
        "coefficient_nonzero_tolerance": NONZERO_TOLERANCE,
        "prediction_tolerance": {"rtol": 1e-10, "atol": 1e-8},
        "timing": {
            "definition": "perf_counter around each estimator.fit, one numerical thread; excludes preprocessing, selection and copying; Lasso uses the preceding training-only fit as its warm start and excludes that predecessor's fit time",
            "shared_preprocessing_seconds": preprocessing_seconds,
            "bayesian_noise_estimation_seconds": noise_estimation_seconds,
        },
        "environment": {"python": platform.python_version(),
                        **{name: version(name) for name in (
                            "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl")}},
    }
    bundle = ForecastBundle(preprocessor, models, config)
    prediction_frames = []
    for name in MODEL_ORDER:
        predictions = bundle.predict(validation_features, name)
        predictions.index.name = "timestamp"
        predictions.insert(0, "period", "validation")
        predictions.insert(1, "model", name)
        predictions["actual_count"] = periods["validation"]["cnt"]
        predictions["signed_residual"] = predictions["actual_count"] - predictions["point_forecast"]
        predictions["absolute_error"] = predictions["signed_residual"].abs()
        prediction_frames.append(predictions)

    (output / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, output / config["preprocessor_reference"])
    for name, model in models.items():
        joblib.dump(model, output / config["model_references"][name])
    audited.audit.to_csv(output / "data_audit.csv", index=False)
    results.to_csv(output / "validation_results.csv", index=False)
    pd.concat(prediction_frames).to_csv(output / "validation_predictions.csv")
    coefficients = pd.DataFrame(lasso_coefficients)
    coefficients["selected"] = coefficients["alpha"].eq(selected_settings["lasso"]["alpha"])
    coefficients.to_csv(output / "lasso_coefficients.csv", index=False)
    (output / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/hour.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase1"))
    args = parser.parse_args()
    bundle = train_and_save(args.data, args.output)
    print(f"Saved Phase 1 artifacts to {args.output}. Default: {bundle.config['default_model']}")


if __name__ == "__main__":
    main()
