import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from bike_forecast.experiments import count_distribution, ridge_history_experiment, summarize_lasso
from bike_forecast.features import HISTORICAL_FEATURES
from bike_forecast.preprocessing import FeaturePreprocessor


def test_count_bins_include_zero_exact_boundaries_and_overflow_once():
    bins, summary = count_distribution(np.arange(6), [0, 1, 2, 3, 4, 5, 100])
    assert summary["cutpoints"] == [1, 2, 3, 4]
    assert bins["training_count"].tolist() == [2, 1, 1, 1, 1]
    assert bins["validation_count"].tolist() == [2, 1, 1, 1, 2]
    assert bins["lower"].tolist() == [0, 1, 2, 3, 4]
    assert pd.isna(bins.iloc[-1]["upper"])
    assert summary["boundaries"][-1]["upper"] is None
    assert summary["n_training"] == 6
    assert summary["n_validation"] == 7
    assert bins["training_proportion"].sum() == pytest.approx(1)
    assert bins["validation_proportion"].sum() == pytest.approx(1)
    json.dumps(summary, allow_nan=False)


def test_duplicate_quantiles_and_all_zero_training_retain_valid_bins():
    bins, summary = count_distribution([0] * 10, [0, 1, 100])
    assert summary["candidate_cutpoints"] == [0, 0, 0, 0]
    assert summary["cutpoints"] == [0]
    assert bins["training_count"].tolist() == [10, 0]
    assert bins["validation_count"].tolist() == [1, 2]
    assert summary["boundaries"] == [{"lower": 0, "upper": 0}, {"lower": 0, "upper": None}]
    assert summary["total_variation"] == pytest.approx(2 / 3)


def test_total_variation_hand_calculation_and_training_only_boundaries():
    training = [0] * 5 + [100] * 3 + [300] * 2
    validation = [0] * 3 + [100] * 4 + [300] * 3
    bins, summary = count_distribution(training, validation)
    assert bins["training_proportion"].tolist() == [0.5, 0.3, 0, 0.2]
    assert bins["validation_proportion"].tolist() == [0.3, 0.4, 0, 0.3]
    assert summary["total_variation"] == pytest.approx(0.2)
    _, altered = count_distribution(training, [100_000] * 8)
    assert altered["cutpoints"] == summary["cutpoints"]
    assert altered["candidate_cutpoints"] == summary["candidate_cutpoints"]
    _, identical = count_distribution(training, training)
    assert identical["total_variation"] == 0


@pytest.mark.parametrize("invalid", [[], [-1], [0.5], [np.nan], [np.inf], [[1, 2]]])
def test_distribution_rejects_unrecorded_or_invalid_counts(invalid):
    with pytest.raises(ValueError, match="nonnegative integer counts"):
        count_distribution(invalid, [0, 1])
    with pytest.raises(ValueError, match="nonnegative integer counts"):
        count_distribution([0, 1], invalid)


def ridge_inputs():
    def features(start, periods):
        index = pd.date_range(start, periods=periods, freq="h", name="timestamp")
        return pd.DataFrame({
            "hour": index.hour, "weekday": (index.day_of_week + 1) % 7,
            "month": index.month, "holiday": 0, "workingday": 1,
            **{feature: np.arange(periods, dtype=float) + 1 for feature in HISTORICAL_FEATURES},
        }, index=index)

    train = features("2012-04-29", 48)
    validation = features("2012-05-01", 24)
    y_train = (train["hour"] + 1) * 10
    y_validation = (validation["hour"] + 1) * 10
    preprocessor = FeaturePreprocessor().fit(train)
    alphas = [0.001, 1, 1000]
    saved = pd.DataFrame({
        "model": "ridge", "alpha": alphas, "n_training": len(train),
        "n_validation": len(validation), "validation_mae": [8.0, 3.0, 5.0],
        "fit_seconds": [0.01, 0.02, 0.03], "selected": [False, True, False], "default": False,
    })
    return train, validation, y_train, y_validation, preprocessor, saved, alphas


def test_ridge_tunes_calendar_separately_and_reuses_full_scores(monkeypatch):
    arguments = ridge_inputs()
    train, validation, _, _, preprocessor, saved, alphas = arguments
    before_preprocessor = pickle.dumps(preprocessor)
    before_train, before_validation, before_saved = train.copy(), validation.copy(), saved.copy()
    fit_shapes = []

    class RecordingRidge(Ridge):
        def fit(self, matrix, counts):
            fit_shapes.append(matrix.shape)
            return super().fit(matrix, counts)

    monkeypatch.setattr("bike_forecast.experiments.Ridge", RecordingRidge)
    candidates, summary = ridge_history_experiment(*arguments)
    calendar_columns = sum(len(categories) for categories in preprocessor.encoder_.categories_) + 2
    assert fit_shapes == [(len(train), calendar_columns)] * len(alphas)
    assert candidates["n_validation"].unique().tolist() == [len(validation)]
    assert candidates["n_training"].unique().tolist() == [len(train)]
    assert candidates.groupby("input_set")["selected"].sum().to_dict() == {"calendar_only": 1, "full": 1}
    assert not candidates["default"].any()
    assert candidates["experiment"].eq("history").all()
    chosen = summary.set_index("input_set")
    assert chosen.loc["calendar_only", "selected_alpha"] == 0.001
    assert chosen.loc["full", "selected_alpha"] == 1
    assert chosen["calendar_minus_full_mae"].eq(
        chosen.loc["calendar_only", "validation_mae"] - chosen.loc["full", "validation_mae"]
    ).all()
    full = candidates.loc[candidates["input_set"].eq("full")].reset_index(drop=True)
    pd.testing.assert_series_equal(full["validation_mae"], saved["validation_mae"])
    pd.testing.assert_series_equal(full["fit_seconds"], saved["fit_seconds"])
    assert pickle.dumps(preprocessor) == before_preprocessor
    pd.testing.assert_frame_equal(train, before_train)
    pd.testing.assert_frame_equal(validation, before_validation)
    pd.testing.assert_frame_equal(saved, before_saved)


def test_calendar_diagnostic_never_reads_history_or_history_flags():
    arguments = list(ridge_inputs())
    candidates, _ = ridge_history_experiment(*arguments)
    for position in (0, 1):
        arguments[position] = arguments[position].copy()
        arguments[position][HISTORICAL_FEATURES] = np.inf
        for feature in HISTORICAL_FEATURES:
            arguments[position][f"{feature}_missing"] = 1
    changed, _ = ridge_history_experiment(*arguments)
    np.testing.assert_array_equal(changed["validation_mae"], candidates["validation_mae"])


def test_ridge_exact_ties_choose_lowest_alpha_for_each_input_set():
    arguments = list(ridge_inputs())
    arguments[2] = arguments[2] * 0 + 5
    arguments[3] = arguments[3] * 0 + 5
    arguments[5]["validation_mae"] = 3.0
    _, summary = ridge_history_experiment(*arguments)
    assert summary["selected_alpha"].tolist() == [0.001, 0.001]


@pytest.mark.parametrize("alteration", ["grid", "counts", "outcome_order", "test_period"])
def test_ridge_rejects_unfair_comparisons(alteration):
    arguments = list(ridge_inputs())
    if alteration == "grid":
        arguments[6] = [0.01, 1, 1000]
    elif alteration == "counts":
        arguments[5]["n_validation"] = 100
    elif alteration == "outcome_order":
        arguments[3] = arguments[3].iloc[::-1]
    else:
        arguments[1].index = pd.date_range("2012-08-01", periods=len(arguments[1]), freq="h")
    with pytest.raises(ValueError):
        ridge_history_experiment(*arguments)


def lasso_path():
    alphas = [0.0001, 0.001, 0.01, 0.1, 1]
    candidates = pd.DataFrame({
        "model": "lasso", "alpha": alphas, "n_training": 48, "n_validation": 24,
        "validation_mae": [3.0, 2.0, 1.0, 2.0, 3.0], "nonzero_coefficients": [2, 2, 1, 0, 0],
        "selected": [False, False, True, False, False], "default": False,
    })
    paths = []
    for alpha, weights in zip(alphas, [(1, 2), (1, 2), (1, 1e-8), (1e-8, 0), (0, 0)], strict=True):
        for feature, coefficient in zip(["intercept", "hour_1", "cnt_lag_1h"], [100, *weights], strict=True):
            paths.append({"alpha": alpha, "feature": feature, "coefficient": coefficient,
                          "selected": alpha == 0.01})
    return candidates, pd.DataFrame(paths), ["hour_1", "cnt_lag_1h"], 1e-8


def test_lasso_summary_counts_named_predictors_excluding_intercept():
    arguments = lasso_path()
    before_results, before_path = arguments[0].copy(), arguments[1].copy()
    summary = summarize_lasso(*arguments)
    assert summary["nonzero_coefficients"].tolist() == [2, 2, 1, 0, 0]
    assert summary["intercept"].tolist() == [100] * 5
    assert summary.loc[summary["selected"], "alpha"].tolist() == [0.01]
    assert summary["coefficient_tolerance"].eq(1e-8).all()
    assert summary["experiment"].eq("regularization").all()
    pd.testing.assert_frame_equal(arguments[0], before_results)
    pd.testing.assert_frame_equal(arguments[1], before_path)


@pytest.mark.parametrize("alteration", [
    "name", "intercept", "count", "selection", "coefficient", "sample_count", "score",
])
def test_lasso_rejects_inconsistent_saved_coefficient_paths(alteration):
    arguments = list(lasso_path())
    if alteration == "name":
        arguments[1].loc[1, "feature"] = "unexpected"
    elif alteration == "intercept":
        arguments[1] = arguments[1].iloc[1:]
    elif alteration == "count":
        arguments[0].loc[0, "nonzero_coefficients"] = 3
    elif alteration == "selection":
        arguments[1].loc[0, "selected"] = True
    elif alteration == "sample_count":
        arguments[0].loc[0, "n_validation"] = 1
    elif alteration == "score":
        arguments[0].loc[0, "validation_mae"] = np.inf
    else:
        arguments[1].loc[0, "coefficient"] = np.nan
    with pytest.raises(ValueError):
        summarize_lasso(*arguments)
