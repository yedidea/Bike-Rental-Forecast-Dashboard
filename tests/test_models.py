import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.exceptions import NotFittedError

from bike_forecast.models import (
    BayesianLinearRegression,
    SeasonalBaseline,
    estimate_noise_variance,
)


def test_baseline_group_means_counts_and_unseen_fallback():
    calendar = pd.DataFrame({"hour": [8, 8, 8, 8, 8], "workingday": [1, 1, 1, 0, 0]})
    model = SeasonalBaseline().fit(calendar, [100, 120, 140, 20, 40])
    assert model.group_counts_.to_dict() == {(8, 0): 2, (8, 1): 3}
    assert model.group_means_.to_dict() == {(8, 0): 30, (8, 1): 120}
    assert model.overall_mean_ == 84
    query = pd.DataFrame({"hour": [8, 8, 9, 8], "workingday": [1, 0, 1, 1]})
    assert_array_equal(model.predict(query), [120, 30, 84, 120])
    assert model.group_counts_.sum() == 5


def test_baseline_preserves_zero_counts():
    calendar = pd.DataFrame({"hour": [0, 0], "workingday": [0, 0]})
    assert_array_equal(SeasonalBaseline().fit(calendar, [0, 0]).predict(calendar), [0, 0])


@pytest.mark.parametrize("hour, workingday", [(24, 1), (-1, 0), (1.5, 1), (8, 2), (8, np.nan)])
def test_baseline_rejects_invalid_calendar(hour, workingday):
    with pytest.raises(ValueError):
        SeasonalBaseline().fit(pd.DataFrame({"hour": [hour], "workingday": [workingday]}), [1])


def test_lecturer_bayesian_posterior_and_prediction():
    model = BayesianLinearRegression(alpha=1, noise_variance=1).fit([[0], [1]], [2, 4])
    assert_allclose(model.posterior_mean_, [1.6, 1.2], atol=1e-12)
    assert_allclose(model.posterior_covariance_, [[0.4, -0.2], [-0.2, 0.6]], atol=1e-12)
    assert_allclose(model.predict([[2]]), [4], atol=1e-12)
    variances = model.predictive_variance([[2]])
    assert_allclose(variances["noise_variance"], [1])
    assert_allclose(variances["coefficient_variance"], [2])
    assert_allclose(variances["total_variance"], [3])


def test_bayesian_collinear_features_have_symmetric_positive_covariance():
    X = np.array([[0, 0, 1], [1, 1, 1], [2, 2, 1], [3, 3, 1]])
    model = BayesianLinearRegression(alpha=0.1, noise_variance=2).fit(X, [0, 2, 3, 7])
    assert_allclose(model.posterior_covariance_, model.posterior_covariance_.T, atol=1e-12)
    assert (np.linalg.eigvalsh(model.posterior_covariance_) > 0).all()
    variances = model.predictive_variance(X)
    assert (variances["coefficient_variance"] >= 0).all()
    assert_allclose(variances["total_variance"], 2 + variances["coefficient_variance"])


def test_bayesian_weak_prior_variance_matches_rank_one_calculation():
    # With three identical design columns, (1,1,1) has precision eigenvalue
    # alpha + 3*n/noise. Its squared length is 3, giving this exact variance.
    alpha, noise, n = 1e-9, 2, 50
    model = BayesianLinearRegression(alpha, noise).fit(np.ones((n, 2)), np.arange(n))
    expected = 3 / (alpha + 3 * n / noise)
    result = model.predictive_variance([[1, 1], [1, 1]])
    assert_allclose(result["coefficient_variance"], expected, rtol=1e-10, atol=1e-12)
    assert_allclose(result["total_variance"], noise + expected, rtol=1e-10, atol=1e-12)


def test_bayesian_returns_negative_raw_mean_without_clipping():
    model = BayesianLinearRegression(alpha=1, noise_variance=1).fit([[0], [1]], [2, 4])
    assert model.predict([[-10]])[0] < 0


@pytest.mark.parametrize("alpha, noise", [(0, 1), (-1, 1), (np.inf, 1), (np.nan, 1), (1, 0), (1, -1), (1, np.inf), (1, np.nan)])
def test_bayesian_rejects_invalid_parameters(alpha, noise):
    with pytest.raises(ValueError):
        BayesianLinearRegression(alpha=alpha, noise_variance=noise)


@pytest.mark.parametrize("X, y", [([], []), ([1, 2], [1, 2]), ([[1], [np.nan]], [1, 2]), ([[1]], [1, 2]), ([[1]], [-1]), ([[1]], [np.inf]), ([[1]], [1.5])])
def test_bayesian_rejects_invalid_training_data(X, y):
    with pytest.raises(ValueError):
        BayesianLinearRegression(1, 1).fit(X, y)


def test_models_require_fit_and_bayesian_prediction_matches_feature_width():
    with pytest.raises(NotFittedError):
        BayesianLinearRegression(1, 1).predict([[1]])
    with pytest.raises(NotFittedError):
        SeasonalBaseline().predict(pd.DataFrame({"hour": [8], "workingday": [1]}))
    model = BayesianLinearRegression(1, 1).fit([[0], [1]], [2, 4])
    with pytest.raises(ValueError, match="different number of features"):
        model.predict([[1, 2]])
    with pytest.raises(ValueError, match="finite"):
        model.predict([[np.inf]])


def test_noise_variance_uses_residual_degrees_of_freedom():
    # OLS intercept is 3; residual sum of squares is 8 and n-rank is 2.
    assert estimate_noise_variance([[0], [0], [0]], [1, 3, 5]) == pytest.approx(4)
    assert estimate_noise_variance([[0], [1], [2]], [0, 2, 4]) == pytest.approx(1e-8)


def test_noise_variance_rejects_saturated_design():
    with pytest.raises(ValueError, match="more observations than design rank"):
        estimate_noise_variance([[0], [1]], [2, 4])
