"""Exercise fitting, validation selection and persisted prediction as one workflow."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from bike_forecast.data import read_and_audit, split_periods
from bike_forecast.evaluation import mean_absolute_error
from bike_forecast.features import HISTORICAL_FEATURES, build_features
from bike_forecast.prediction import MODEL_ORDER, load_bundle, predict_model
from bike_forecast.training import _make_model, select_configurations, train_and_save


@pytest.fixture(scope="module")
def trained_run(tmp_path_factory):
    """Enough training history for all lags, with separate validation/test hours."""
    directory = tmp_path_factory.mktemp("trained_run")
    timestamps = pd.date_range("2012-04-17", "2012-05-02 23:00", freq="h").append(
        pd.date_range("2012-08-01", periods=4, freq="h")
    )
    rng = np.random.default_rng(2026)
    workingday = (timestamps.day_of_week < 5).astype(int)
    source = pd.DataFrame({
        "dteday": timestamps.strftime("%Y-%m-%d"),
        "hr": timestamps.hour,
        "holiday": np.zeros(len(timestamps), dtype=int),
        "workingday": workingday,
        "cnt": rng.poisson(20 + 2 * timestamps.hour + 15 * workingday),
        "temp": rng.uniform(0.2, 0.8, len(timestamps)),
        "hum": rng.uniform(0.2, 0.9, len(timestamps)),
        "windspeed": rng.uniform(0.05, 0.4, len(timestamps)),
    })
    path = directory / "hour.csv"
    source.to_csv(path, index=False)
    output = directory / "artifacts"
    bundle = train_and_save(path, output)
    return path, output, bundle


def assert_same_learned_state(first, second):
    """Compare learned values rather than nondeterministic timing metadata."""
    assert first.config["default_model"] == second.config["default_model"]
    assert first.config["frozen"] is second.config["frozen"] is True
    pd.testing.assert_series_equal(first.preprocessor.medians_, second.preprocessor.medians_)
    np.testing.assert_array_equal(first.preprocessor.scaler_.mean_, second.preprocessor.scaler_.mean_)
    np.testing.assert_array_equal(first.preprocessor.scaler_.scale_, second.preprocessor.scaler_.scale_)
    assert first.preprocessor.feature_names_ == second.preprocessor.feature_names_
    for left, right in zip(first.preprocessor.encoder_.categories_, second.preprocessor.encoder_.categories_):
        np.testing.assert_array_equal(left, right)
    for name in MODEL_ORDER:
        assert first.config["selected_settings"][name]["alpha"] == second.config["selected_settings"][name]["alpha"]
        left, right = first.models[name], second.models[name]
        if name == "seasonal_baseline":
            pd.testing.assert_series_equal(left.group_means_, right.group_means_)
            pd.testing.assert_series_equal(left.group_counts_, right.group_counts_)
            assert left.overall_mean_ == right.overall_mean_
        elif name == "bayesian":
            assert left.alpha == right.alpha
            assert left.noise_variance == right.noise_variance
            np.testing.assert_array_equal(left.posterior_mean_, right.posterior_mean_)
            np.testing.assert_array_equal(left.posterior_covariance_, right.posterior_covariance_)
        else:
            assert left.alpha == right.alpha
            np.testing.assert_array_equal(left.coef_, right.coef_)
            np.testing.assert_array_equal(left.intercept_, right.intercept_)


@pytest.mark.parametrize("line_ending", ["\n", "\r\n"], ids=["LF", "CRLF"])
def test_saved_models_reproduce_forecasts_across_text_line_endings(trained_run, tmp_path, line_ending):
    path, output, original = trained_run
    checkout = tmp_path / "checkout"
    shutil.copytree(output, checkout)
    for text_path in [*checkout.glob("*.csv"), checkout / "config.json"]:
        contents = text_path.read_text(encoding="utf-8")
        text_path.write_text(contents, encoding="utf-8", newline=line_ending)
        if text_path.suffix == ".csv":
            pd.testing.assert_frame_equal(pd.read_csv(output / text_path.name), pd.read_csv(text_path))
    restored = load_bundle(checkout)
    assert json.loads((output / "config.json").read_text(encoding="utf-8")) == restored.config
    assert_same_learned_state(original, restored)
    observations = read_and_audit(path).observations
    targets = split_periods(observations)["validation"].index
    features = build_features(observations, targets)
    stored = pd.read_csv(checkout / "validation_predictions.csv", parse_dates=["timestamp"])
    for name in MODEL_ORDER:
        before = original.predict(features, name)
        after = restored.predict(features, name)
        pd.testing.assert_frame_equal(before, after, rtol=1e-10, atol=1e-8)
        saved = stored.loc[stored["model"].eq(name)].set_index("timestamp")
        np.testing.assert_allclose(saved[after.columns], after, rtol=1e-10, atol=1e-8)


def test_target_and_future_records_cannot_change_current_forecast(trained_run):
    path, output, bundle = trained_run
    observations = read_and_audit(path).observations
    target = pd.Timestamp("2012-05-01 10:00")
    changed = observations.copy()
    changed.loc[changed.index >= target, "cnt"] = 100_000
    changed.loc[changed.index >= target, ["temp", "hum", "windspeed"]] = 0.99
    changed["casual"] = 99999
    changed["registered"] = 99999
    changed["instant"] = -99999
    for name in MODEL_ORDER:
        expected, expected_inputs = bundle.forecast_hour(observations, target, name)
        actual, actual_inputs = bundle.forecast_hour(changed, target, name)
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(actual_inputs, expected_inputs)
    assert_same_learned_state(bundle, load_bundle(output))


def test_test_period_changes_cannot_change_fits_or_validation_selection(trained_run, tmp_path):
    path, original_output, original = trained_run
    changed = pd.read_csv(path)
    test_rows = changed["dteday"].ge("2012-08-01")
    changed.loc[test_rows, "cnt"] = [0, 1, 50000, 100000]
    changed.loc[test_rows, ["temp", "hum", "windspeed"]] = 0.99
    changed_path = tmp_path / "changed_hour.csv"
    changed.to_csv(changed_path, index=False)
    changed_output = tmp_path / "changed_run"
    retrained = train_and_save(changed_path, changed_output)
    assert_same_learned_state(original, retrained)
    first = pd.read_csv(original_output / "validation_results.csv").drop(columns="fit_seconds")
    second = pd.read_csv(changed_output / "validation_results.csv").drop(columns="fit_seconds")
    pd.testing.assert_frame_equal(first, second)


def test_validation_artifacts_use_common_hours_and_required_candidate_grids(trained_run):
    path, output, bundle = trained_run
    observations = read_and_audit(path).observations
    periods = split_periods(observations)
    targets = periods["validation"].index
    saved = pd.read_csv(output / "validation_predictions.csv", parse_dates=["timestamp"])
    assert set(saved["period"]) == {"validation"}
    assert not saved["timestamp"].isin(periods["test"].index).any()
    assert set(saved["model"]) == set(MODEL_ORDER)
    results = pd.read_csv(output / "validation_results.csv")
    assert results["n_training"].eq(len(periods["training"])).all()
    assert results["n_validation"].eq(len(targets)).all()
    for name in MODEL_ORDER:
        rows = saved.loc[saved["model"].eq(name)]
        assert rows["timestamp"].tolist() == targets.tolist()
        chosen = results.loc[results["model"].eq(name) & results["selected"]]
        assert len(chosen) == 1
        independent_mae = np.abs(rows["actual_count"] - rows["point_forecast"]).mean()
        assert chosen.iloc[0]["validation_mae"] == pytest.approx(independent_mae)
        assert chosen.iloc[0]["validation_mae"] == results.loc[results["model"].eq(name), "validation_mae"].min()
    for name, minimum in {"ridge": 3, "lasso": 5, "poisson": 3, "bayesian": 1}.items():
        alphas = bundle.config["candidate_grids"][name]
        assert len(set(alphas)) >= minimum
        assert all(alpha > 0 for alpha in alphas)
        assert results.loc[results["model"].eq(name), "alpha"].tolist() == list(alphas)
    assert results.loc[results["default"], "model"].tolist() == [bundle.config["default_model"]]
    coefficients = pd.read_csv(output / "lasso_coefficients.csv")
    for _, group in coefficients.groupby("alpha"):
        assert group["feature"].tolist() == ["intercept", *bundle.preprocessor.feature_names_]


def test_single_hour_provenance_uses_saved_medians_for_unavailable_history(trained_run):
    path, output, _ = trained_run
    bundle = load_bundle(output)
    observations = read_and_audit(path).observations
    target = pd.Timestamp("2012-08-01")
    prediction, details = bundle.forecast_hour(observations, target)
    assert prediction.index.tolist() == [target]
    assert "actual_count" not in prediction
    assert details["feature"].tolist() == list(HISTORICAL_FEATURES)
    assert details["missing"].all()
    assert details["raw_value"].isna().all()
    assert (details["source_end"] < target).all()
    for row in details.itertuples():
        assert row.replacement == bundle.preprocessor.medians_[row.feature]
        assert row.value == row.replacement


def test_existing_artifacts_are_not_overwritten(trained_run):
    path, output, _ = trained_run
    config_before = (output / "config.json").read_bytes()
    with pytest.raises(FileExistsError, match="not empty"):
        train_and_save(path, output)
    assert (output / "config.json").read_bytes() == config_before


def test_selection_exact_ties_use_lower_alpha_then_agreed_model_priority():
    rows = [
        {"model": name, "alpha": alpha, "validation_mae": 5.0, "n_validation": 3}
        for name in reversed(MODEL_ORDER)
        for alpha in ((None,) if name == "seasonal_baseline" else (10.0, 1.0))
    ]
    results = pd.DataFrame(rows)
    selected, default = select_configurations(results)
    assert default == "seasonal_baseline"
    for name, index in selected.items():
        if name != "seasonal_baseline":
            assert results.loc[index, "alpha"] == 1.0
    for name in MODEL_ORDER:
        results.loc[results["model"].eq(name), "validation_mae"] = 4.0
        _, default = select_configurations(results)
        assert default == name
        results.loc[results["model"].eq(name), "validation_mae"] = 5.0


@pytest.mark.parametrize("model_name", ["ridge", "lasso", "bayesian"])
def test_point_clipping_keeps_raw_fractional_mean(model_name):
    class FixedPrediction:
        def predict(self, inputs):
            return np.array([-2.25, 3.75])

        def predictive_variance(self, inputs):
            return {"noise_variance": np.ones(2), "coefficient_variance": np.full(2, 2.0),
                    "total_variance": np.full(2, 3.0)}

    raw = pd.DataFrame(index=pd.date_range("2012-05-01", periods=2, freq="h"))
    forecast = predict_model(model_name, FixedPrediction(), raw, np.ones((2, 1)))
    np.testing.assert_array_equal(forecast["raw_mean"], [-2.25, 3.75])
    np.testing.assert_array_equal(forecast["point_forecast"], [0.0, 3.75])
    assert mean_absolute_error([0, 4], forecast["point_forecast"]) == 0.125


def test_mae_matches_lecturer_example_and_rejects_invalid_shapes():
    assert mean_absolute_error([10, 20, 30], [12, 17, 31]) == 2
    for actual, predicted in [([], []), ([1], [1, 2]), ([[1]], [[2]]), ([1], [np.inf])]:
        with pytest.raises(ValueError):
            mean_absolute_error(actual, predicted)


def test_configured_regressions_have_expected_numerical_behavior():
    x = np.arange(20, dtype=float).reshape(-1, 1)
    y = 2 + 3 * x[:, 0]
    weak_ridge = _make_model("ridge", 0.01, 1).fit(x, y)
    strong_ridge = _make_model("ridge", 10000, 1).fit(x, y)
    assert 0 < strong_ridge.coef_[0] < weak_ridge.coef_[0] < 3
    weak_lasso = _make_model("lasso", 0.01, 1).fit(x, y)
    strong_lasso = _make_model("lasso", 1000, 1).fit(x, y)
    assert weak_lasso.coef_[0] > 0
    assert strong_lasso.coef_[0] == 0
    poisson = _make_model("poisson", 0.1, 1).fit(x, y)
    means = poisson.predict(x)
    assert np.isfinite(means).all() and (means > 0).all()
    np.testing.assert_allclose(means, np.exp(poisson.intercept_ + x @ poisson.coef_))
