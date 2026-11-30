"""Training-only seasonal lookup and the specified Gaussian Bayesian model."""

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from sklearn.exceptions import NotFittedError


def _matrix(X):
    matrix = np.asarray(X, dtype=float)
    if matrix.ndim != 2 or len(matrix) == 0 or not np.isfinite(matrix).all():
        raise ValueError("X must be a nonempty, finite two-dimensional matrix.")
    return matrix


def _targets(y, n_rows):
    values = np.asarray(y, dtype=float)
    if (
        values.shape != (n_rows,)
        or not np.isfinite(values).all()
        or (values < 0).any()
        or (values != np.floor(values)).any()
    ):
        raise ValueError("y must contain one finite nonnegative integer count per row.")
    return values


def _calendar(raw_features):
    calendar = raw_features.loc[:, ["hour", "workingday"]]
    if len(calendar) == 0 or not calendar["hour"].isin(range(24)).all():
        raise ValueError("hour must contain integers from 0 through 23.")
    if not calendar["workingday"].isin([0, 1]).all():
        raise ValueError("workingday must contain 0 or 1.")
    return calendar


class SeasonalBaseline:
    """Mean training count by hour/workingday, with the global mean as fallback."""

    def fit(self, raw_features, y):
        calendar = _calendar(raw_features)
        values = _targets(y, len(calendar))
        groups = calendar.assign(cnt=values).groupby(["hour", "workingday"])["cnt"]
        self.group_means_ = groups.mean()
        self.group_counts_ = groups.count()
        self.overall_mean_ = float(values.mean())
        return self

    def predict(self, raw_features):
        if not hasattr(self, "overall_mean_"):
            raise NotFittedError("Fit the seasonal baseline before predicting.")
        keys = pd.MultiIndex.from_frame(_calendar(raw_features))
        return self.group_means_.reindex(keys).fillna(self.overall_mean_).to_numpy()


def estimate_noise_variance(X, y):
    """Estimate training OLS residual variance using n minus numerical rank."""
    matrix = _matrix(X)
    values = _targets(y, len(matrix))
    design = np.column_stack([np.ones(len(matrix)), matrix])
    coefficients, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    degrees_of_freedom = len(design) - rank
    if degrees_of_freedom <= 0:
        raise ValueError("Noise estimation requires more observations than design rank.")
    residuals = values - design @ coefficients
    # A perfect fit still needs positive observation noise for the Gaussian model.
    return max(float(residuals @ residuals / degrees_of_freedom), 1e-8)


class BayesianLinearRegression:
    """Gaussian prior and noise, including the intercept in the stated prior."""

    def __init__(self, alpha, noise_variance):
        self.alpha = float(alpha)
        self.noise_variance = float(noise_variance)
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and strictly positive.")
        if not np.isfinite(self.noise_variance) or self.noise_variance <= 0:
            raise ValueError("noise_variance must be finite and strictly positive.")

    def fit(self, X, y):
        matrix = _matrix(X)
        values = _targets(y, len(matrix))
        design = np.column_stack([np.ones(len(matrix)), matrix])
        identity = np.eye(design.shape[1])
        precision = self.alpha * identity + design.T @ design / self.noise_variance
        factor = cho_factor(precision, lower=True)
        self.precision_cholesky_ = np.tril(factor[0])
        self.posterior_mean_ = cho_solve(factor, design.T @ values / self.noise_variance)
        covariance = cho_solve(factor, identity)
        self.posterior_covariance_ = (covariance + covariance.T) / 2
        self.n_features_in_ = matrix.shape[1]
        return self

    def _design(self, X):
        if not hasattr(self, "posterior_mean_"):
            raise NotFittedError("Fit the Bayesian model before predicting.")
        matrix = _matrix(X)
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features from training.")
        return np.column_stack([np.ones(len(matrix)), matrix])

    def predict(self, X):
        """Return raw Gaussian means; point-score clipping belongs to prediction."""
        return self._design(X) @ self.posterior_mean_

    def predictive_variance(self, X):
        design = self._design(X)
        # ||L^-1 phi||^2 equals phi.T @ S @ phi without cancelling large entries
        # of S when a weak prior accompanies redundant one-hot columns.
        projected = solve_triangular(self.precision_cholesky_, design.T, lower=True)
        coefficient = np.sum(projected**2, axis=0)
        noise = np.full(len(design), self.noise_variance)
        return {
            "noise_variance": noise,
            "coefficient_variance": coefficient,
            "total_variance": noise + coefficient,
        }
