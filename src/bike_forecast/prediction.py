"""Apply fitted models without accepting outcomes or updating learned state."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import build_features, input_details
from .preprocessing import FeaturePreprocessor


MODEL_ORDER = ("seasonal_baseline", "ridge", "lasso", "poisson", "bayesian")
CLIPPED_MODELS = {"ridge", "lasso", "bayesian"}


def predict_model(name, model, raw_features, transformed=None) -> pd.DataFrame:
    """Retain the raw distribution mean separately from the scored point value."""
    if name not in MODEL_ORDER:
        raise ValueError(f"Unknown model: {name}")
    inputs = raw_features if name == "seasonal_baseline" else transformed
    if inputs is None:
        raise ValueError("Regression prediction requires saved transformed inputs.")
    raw_mean = np.asarray(model.predict(inputs), dtype=float)
    if raw_mean.shape != (len(raw_features),) or not np.isfinite(raw_mean).all():
        raise ValueError("Model returned invalid predictive means.")
    points = np.maximum(raw_mean, 0) if name in CLIPPED_MODELS else raw_mean.copy()
    predictions = pd.DataFrame(
        {"raw_mean": raw_mean, "point_forecast": points}, index=raw_features.index
    )
    if name == "poisson":
        if (raw_mean <= 0).any():
            raise ValueError("Poisson predictive means must be positive.")
        predictions["poisson_mean"] = raw_mean
    elif name == "bayesian":
        for key, value in model.predictive_variance(inputs).items():
            predictions[key] = value
    return predictions


@dataclass
class ForecastBundle:
    preprocessor: FeaturePreprocessor
    models: dict
    config: dict

    def predict(self, raw_features, model_name=None) -> pd.DataFrame:
        name = model_name or self.config["default_model"]
        if name not in self.models:
            raise ValueError(f"Unknown model: {name}")
        transformed = None if name == "seasonal_baseline" else self.preprocessor.transform(raw_features)
        return predict_model(name, self.models[name], raw_features, transformed)

    def forecast_hour(self, observations, target, model_name=None):
        """Return a forecast and input provenance; the target outcome is not returned."""
        features = build_features(observations, pd.DatetimeIndex([target]))
        return self.predict(features, model_name), input_details(
            observations, target, self.preprocessor.medians_
        )


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bundle(directory) -> ForecastBundle:
    """Load only trusted project artifacts: joblib can execute code when loading."""
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config["schema_version"] != 1 or config["phase"] != 1:
        raise ValueError("Unsupported artifact configuration.")
    for relative, expected in config["artifact_sha256"].items():
        if file_sha256(directory / relative) != expected:
            raise ValueError(f"Saved artifact checksum mismatch: {relative}")
    preprocessor = joblib.load(directory / config["preprocessor_reference"])
    models = {
        name: joblib.load(directory / reference)
        for name, reference in config["model_references"].items()
    }
    if list(preprocessor.feature_names_) != config["preprocessing"]["feature_names"]:
        raise ValueError("Saved feature ordering disagrees with config.json.")
    return ForecastBundle(preprocessor, models, config)
