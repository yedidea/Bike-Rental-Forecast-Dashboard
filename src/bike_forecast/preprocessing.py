"""Training-fitted transformation shared by the four regression methods."""

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from bike_forecast.features import CALENDAR_FEATURES, HISTORICAL_FEATURES


CATEGORICAL_FEATURES = ["hour", "weekday", "month"]
BINARY_FEATURES = ["holiday", "workingday"]


def _split_inputs(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate raw values and select columns in the prescribed order."""
    if not isinstance(features, pd.DataFrame):
        raise TypeError("Features must be a pandas DataFrame.")
    if features.empty:
        raise ValueError("At least one feature row is required.")
    if not features.columns.is_unique:
        raise ValueError("Feature column names must be unique.")
    required = list(CALENDAR_FEATURES) + list(HISTORICAL_FEATURES)
    missing = [name for name in required if name not in features]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")
    history = features.loc[:, list(HISTORICAL_FEATURES)].astype(float)
    if np.isinf(history.to_numpy()).any():
        raise ValueError("Historical inputs must be finite or NaN for missing values.")
    calendar = features.loc[:, list(CALENDAR_FEATURES)].astype(float)
    if not np.isfinite(calendar.to_numpy()).all():
        raise ValueError("Calendar inputs must be finite and available.")
    bounds = {"hour": (0, 23), "weekday": (0, 6), "month": (1, 12),
              "holiday": (0, 1), "workingday": (0, 1)}
    for name, (low, high) in bounds.items():
        values = calendar[name]
        if not (values.between(low, high) & (values == np.floor(values))).all():
            raise ValueError(f"{name} must contain integers between {low} and {high}.")
    return history, calendar.astype(int)


class FeaturePreprocessor:
    """Median-fill and scale history, then encode calendar and append flags.

    Output order is seven scaled historical values, training-fitted one-hot
    hour/weekday/month columns, two unchanged binary calendar values, and seven
    missing flags. Unknown valid categories receive an all-zero encoding.
    StandardScaler uses scale 1 for constant columns. A historical column with
    no observed training values is rejected because it has no training median.
    """

    def fit(self, features: pd.DataFrame) -> "FeaturePreprocessor":
        """Learn replacements, categories and scaling from training rows only."""
        history, calendar = _split_inputs(features)
        medians = history.median()
        unavailable = medians.index[medians.isna()].tolist()
        if unavailable:
            raise ValueError(f"No observed training values for historical inputs: {unavailable}")
        scaler = StandardScaler().fit(history.fillna(medians))
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoder.fit(calendar[CATEGORICAL_FEATURES])
        self.medians_ = medians
        self.scaler_ = scaler
        self.encoder_ = encoder
        self.feature_names_ = (
            list(HISTORICAL_FEATURES)
            + encoder.get_feature_names_out(CATEGORICAL_FEATURES).tolist()
            + BINARY_FEATURES
            + [f"{name}_missing" for name in HISTORICAL_FEATURES]
        )
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        """Apply saved state without learning anything from the supplied rows."""
        if not hasattr(self, "medians_"):
            raise NotFittedError("Fit preprocessing on training features before transforming.")
        history, calendar = _split_inputs(features)
        return np.column_stack([
            self.scaler_.transform(history.fillna(self.medians_)),
            self.encoder_.transform(calendar[CATEGORICAL_FEATURES]),
            calendar[BINARY_FEATURES].to_numpy(dtype=float),
            history.isna().to_numpy(dtype=float),
        ])

    def fit_transform(self, features: pd.DataFrame) -> np.ndarray:
        """Fit once and transform the same training rows."""
        return self.fit(features).transform(features)
