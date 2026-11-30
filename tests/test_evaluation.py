"""Hand-calculated count scores and validation of undefined calculations."""

import math

import numpy as np
import pytest

from bike_forecast.evaluation import (
    interval_coverage,
    mean_absolute_error,
    mean_interval_width,
    poisson_negative_log_probability,
    root_mean_squared_error,
)


def test_point_scores_match_lecturer_three_row_example():
    actual, forecast = [10, 20, 30], [12, 17, 31]
    assert mean_absolute_error(actual, forecast) == 2
    assert root_mean_squared_error(actual, forecast) == pytest.approx(math.sqrt(14 / 3))
    assert mean_absolute_error([0, 4], [0, 3.75]) == 0.125


def test_interval_coverage_is_inclusive_and_widths_preserve_negative_bounds():
    actual, lower, upper = [0, 4, 9], [0, -2, 0], [2, 4, 8]
    assert interval_coverage(actual, lower, upper) == pytest.approx(2 / 3)
    assert mean_interval_width(lower, upper) == pytest.approx(16 / 3)
    assert interval_coverage([3], [3], [3]) == 1
    assert mean_interval_width([3], [3]) == 0


def test_poisson_loss_uses_unrounded_mean_and_stable_log_probabilities():
    losses = poisson_negative_log_probability([0, 3], [2.0, 2.5])
    np.testing.assert_allclose(losses, [2.0, 2.5 - 3 * math.log(2.5) + math.log(6)])
    large = poisson_negative_log_probability([100_000], [2.0])
    expected = 2 - 100_000 * math.log(2) + math.lgamma(100_001)
    assert large[0] == pytest.approx(expected)
    assert np.isfinite(large).all()


@pytest.mark.parametrize("metric", [mean_absolute_error, root_mean_squared_error, poisson_negative_log_probability])
@pytest.mark.parametrize("actual,predicted", [
    ([], []), ([1], [1, 2]), ([[1]], [[2]]), ([1], [np.inf]),
    ([np.nan], [1]), ([-1], [1]), ([1.5], [1]),
])
def test_point_and_probability_scores_reject_invalid_observations(metric, actual, predicted):
    with pytest.raises(ValueError):
        metric(actual, predicted)


@pytest.mark.parametrize("mean", [0, -2])
def test_poisson_loss_rejects_nonpositive_means(mean):
    with pytest.raises(ValueError, match="strictly positive"):
        poisson_negative_log_probability([0], [mean])


@pytest.mark.parametrize("lower,upper", [([], []), ([0], [1, 2]), ([np.nan], [1]), ([2], [1])])
def test_width_rejects_invalid_or_missing_endpoints(lower, upper):
    with pytest.raises(ValueError):
        mean_interval_width(lower, upper)


@pytest.mark.parametrize("actual,lower,upper", [
    ([], [], []), ([0, 1], [0], [1]), ([0], [np.nan], [1]),
    ([1], [2], [1]), ([-1], [-2], [1]), ([0.5], [0], [1]),
])
def test_coverage_rejects_undefined_inputs(actual, lower, upper):
    with pytest.raises(ValueError):
        interval_coverage(actual, lower, upper)
