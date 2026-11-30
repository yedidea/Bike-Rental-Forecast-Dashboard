"""Verify the complete Phase 2 workflow without changing the frozen run."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, PoissonRegressor, Ridge

from bike_forecast.assess import assess_and_save
from bike_forecast.data import read_and_audit, split_periods
from bike_forecast.features import build_features
from bike_forecast.models import BayesianLinearRegression, SeasonalBaseline
from bike_forecast.prediction import MODEL_ORDER, load_bundle
from bike_forecast.preprocessing import FeaturePreprocessor
from bike_forecast.uncertainty import INTERVAL_COLUMNS


@pytest.fixture(scope="module")
def assessed_run(trained_run, tmp_path_factory):
    path, phase1, _ = trained_run
    directory = tmp_path_factory.mktemp("phase2") / "results"
    before = {p.relative_to(phase1): p.read_bytes() for p in phase1.rglob("*") if p.is_file()}
    config = assess_and_save(path, phase1, directory)
    after = {p.relative_to(phase1): p.read_bytes() for p in phase1.rglob("*") if p.is_file()}
    assert before == after
    return path, phase1, directory, config


def test_phase2_schema_and_common_hours(assessed_run):
    path, phase1, output, config = assessed_run
    source = load_bundle(phase1)
    assert config["selected_settings"] == source.config["selected_settings"]
    assert config["default_model"] == source.config["default_model"]
    assert config["preprocessing"] == source.config["preprocessing"]
    assert config["phase"] == 2 and config["frozen"]
    assert set(p.name for p in output.iterdir()) == {
        "config.json", "data_audit.csv", "validation_results.csv", "predictions.csv",
        "metrics.csv", "interval_coverage.csv", "residuals_by_hour.csv", "largest_errors.csv",
        "largest_error_inputs.csv", "history_experiment.csv", "lasso_regularization.csv",
        "count_distribution.csv",
    }
    for relative in [config["preprocessor_reference"], *config["model_references"].values(),
                     config["lasso_coefficients_reference"], config["source_phase1_config"]]:
        assert (output / relative).is_file()
    periods = split_periods(read_and_audit(path).observations)
    predictions = pd.read_csv(output / "predictions.csv", parse_dates=["timestamp"])
    assert not predictions.duplicated(["model", "timestamp"]).any()
    for period in ("validation", "test"):
        for name in MODEL_ORDER:
            rows = predictions.loc[predictions.period.eq(period) & predictions.model.eq(name)]
            assert rows.timestamp.tolist() == periods[period].index.tolist()
    assert len(predictions) == 5 * (len(periods["validation"]) + len(periods["test"]))
    assert set(predictions.period) == {"validation", "test"}
    assert np.isfinite(predictions[["raw_mean", "point_forecast", "actual_count"]]).all().all()
    assert (predictions.point_forecast >= 0).all()
    np.testing.assert_allclose(predictions.signed_residual, predictions.actual_count - predictions.point_forecast)
    np.testing.assert_allclose(predictions.absolute_error, predictions.signed_residual.abs())
    unavailable = predictions.model.isin(["seasonal_baseline", "ridge", "lasso"])
    assert predictions.loc[unavailable, list(INTERVAL_COLUMNS)].isna().all().all()
    assert predictions.loc[~unavailable, list(INTERVAL_COLUMNS)].notna().all().all()
    assert predictions.loc[~predictions.model.eq("poisson"), "negative_log_probability"].isna().all()


def test_reloaded_phase2_models_match_every_saved_forecast_and_interval(assessed_run):
    path, _, output, _ = assessed_run
    bundle = load_bundle(output)
    observations = read_and_audit(path).observations
    saved = pd.read_csv(output / "predictions.csv", parse_dates=["timestamp"])
    for name in MODEL_ORDER:
        rows = saved.loc[saved.model.eq(name)].set_index("timestamp")
        prediction = bundle.predict(build_features(observations, rows.index), name)
        np.testing.assert_allclose(rows[prediction.columns], prediction, rtol=1e-10, atol=1e-8)
        target = rows.index[-1]
        single, _ = bundle.forecast_hour(observations, target, name)
        np.testing.assert_allclose(single, prediction.loc[[target]], rtol=1e-10, atol=1e-8)


def test_saved_statistics_match_independent_calculation(assessed_run):
    _, _, output, config = assessed_run
    predictions = pd.read_csv(output / "predictions.csv")
    test = predictions.loc[predictions.period.eq("test")]
    metrics = pd.read_csv(output / "metrics.csv").set_index("model")
    for name in MODEL_ORDER:
        rows = test.loc[test.model.eq(name)]
        error = rows.actual_count - rows.point_forecast
        assert metrics.loc[name, "n_test"] == len(rows)
        assert metrics.loc[name, "mae"] == pytest.approx(error.abs().mean())
        assert metrics.loc[name, "rmse"] == pytest.approx(np.sqrt(np.mean(error**2)))
        assert metrics.loc[name, "training_time_seconds"] == config["selected_settings"][name]["fit_seconds"]
        if name in ("poisson", "bayesian"):
            for level in (80, 95):
                included = (rows[f"lower_{level}"] <= rows.actual_count) & (rows.actual_count <= rows[f"upper_{level}"])
                assert metrics.loc[name, f"coverage_{level}"] == pytest.approx(included.mean())
                assert metrics.loc[name, f"mean_width_{level}"] == pytest.approx((rows[f"upper_{level}"] - rows[f"lower_{level}"]).mean())
    assert metrics.loc["poisson", "mean_negative_log_probability"] == pytest.approx(
        test.loc[test.model.eq("poisson"), "negative_log_probability"].mean()
    )
    coverage = pd.read_csv(output / "interval_coverage.csv")
    residuals = pd.read_csv(output / "residuals_by_hour.csv")
    assert len(coverage) == 108 and len(residuals) == 24
    empty = coverage.loc[coverage.n.eq(0)]
    assert empty[["coverage", "mean_width"]].isna().all().all()
    assert residuals.loc[residuals.n.eq(0), "mean_signed_residual"].isna().all()
    assert set(residuals.model) == {config["default_model"]}


def test_experiments_and_error_provenance_are_complete(assessed_run):
    _, phase1, output, config = assessed_run
    candidates = pd.read_csv(output / "validation_results.csv")
    saved = pd.read_csv(phase1 / "validation_results.csv")
    main = candidates.loc[candidates.experiment.eq("main"), saved.columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(main, saved)
    assert len(candidates.loc[candidates.experiment.eq("history")]) == 2 * len(config["candidate_grids"]["ridge"])
    history = pd.read_csv(output / "history_experiment.csv").set_index("input_set")
    assert history.loc["full", "selected_alpha"] == config["selected_settings"]["ridge"]["alpha"]
    np.testing.assert_allclose(history.calendar_minus_full_mae,
                               history.loc["calendar_only", "validation_mae"] - history.loc["full", "validation_mae"])
    lasso = pd.read_csv(output / "lasso_regularization.csv")
    assert len(lasso) == len(config["candidate_grids"]["lasso"])
    bins = pd.read_csv(output / "count_distribution.csv")
    assert bins.training_count.sum() == config["observed_counts"]["training"]
    assert bins.validation_count.sum() == config["observed_counts"]["validation"]
    assert bins.training_proportion.sum() == pytest.approx(1)
    assert bins.validation_proportion.sum() == pytest.approx(1)
    assert config["evaluation"]["distribution"]["total_variation"] == pytest.approx(
        np.abs(bins.training_proportion - bins.validation_proportion).sum() / 2
    )
    errors = pd.read_csv(output / "largest_errors.csv", parse_dates=["timestamp"])
    inputs = pd.read_csv(output / "largest_error_inputs.csv", parse_dates=["timestamp", "source_start", "source_end"])
    assert set(errors.model) == {config["default_model"]}
    assert len(errors) == min(10, config["observed_counts"]["test"])
    assert len(inputs) == 12 * len(errors)
    historical = inputs.loc[~inputs.source_kind.eq("calendar")]
    assert (historical.source_end < historical.timestamp).all()
    assert set(inputs.timestamp) == set(errors.timestamp)


def test_phase2_replay_never_refits_main_models_or_preprocessing(trained_run, tmp_path, monkeypatch):
    path, phase1, original = trained_run

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("Frozen models and preprocessing must not be refitted.")

    for model in (Lasso, PoissonRegressor, BayesianLinearRegression, SeasonalBaseline, FeaturePreprocessor):
        monkeypatch.setattr(model, "fit", forbidden_fit)
    ridge_fit = Ridge.fit
    calendar_width = sum(len(categories) for categories in original.preprocessor.encoder_.categories_) + 2

    def calendar_only_fit(model, x, y, *args, **kwargs):
        assert x.shape == (original.config["observed_counts"]["training"], calendar_width)
        return ridge_fit(model, x, y, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", calendar_only_fit)
    assess_and_save(path, phase1, tmp_path / "frozen_run")


def test_test_changes_do_not_change_validation_experiments_or_earlier_prediction(assessed_run, tmp_path):
    path, phase1, output, config = assessed_run
    source = pd.read_csv(path)
    test_rows = source.dteday.ge("2012-08-01")
    source.loc[test_rows, "cnt"] = [0, 1000, 1, 2000]
    source.loc[test_rows, ["temp", "hum", "windspeed"]] = 0.99
    changed_path = tmp_path / "changed.csv"
    source.to_csv(changed_path, index=False)
    changed_output = tmp_path / "changed_results"
    changed_config = assess_and_save(changed_path, phase1, changed_output)
    assert changed_config["default_model"] == config["default_model"]
    assert changed_config["selected_settings"] == config["selected_settings"]
    assert changed_config["evaluation"]["distribution"] == config["evaluation"]["distribution"]
    for filename in ("validation_results.csv", "history_experiment.csv", "lasso_regularization.csv", "count_distribution.csv"):
        before, after = pd.read_csv(output / filename), pd.read_csv(changed_output / filename)
        before, after = before.drop(columns="fit_seconds", errors="ignore"), after.drop(columns="fit_seconds", errors="ignore")
        pd.testing.assert_frame_equal(before, after)
    before = pd.read_csv(output / "predictions.csv")
    after = pd.read_csv(changed_output / "predictions.csv")
    pd.testing.assert_frame_equal(before.loc[before.period.eq("validation")], after.loc[after.period.eq("validation")])
    first_test = before.loc[before.period.eq("test"), "timestamp"].min()
    prediction_columns = ["model", "raw_mean", "point_forecast", *INTERVAL_COLUMNS]
    pd.testing.assert_frame_equal(before.loc[before.timestamp.eq(first_test), prediction_columns], after.loc[after.timestamp.eq(first_test), prediction_columns])


def test_phase2_rejects_overwrite_and_mismatched_validation(assessed_run, tmp_path):
    path, phase1, output, _ = assessed_run
    with pytest.raises(ValueError, match="outside"):
        assess_and_save(path, phase1, phase1 / "phase2")
    with pytest.raises(FileExistsError, match="not empty"):
        assess_and_save(path, phase1, output)
    source = pd.read_csv(path)
    source.loc[source.dteday.eq("2012-05-01"), "cnt"] += 1
    changed = tmp_path / "changed.csv"
    source.to_csv(changed, index=False)
    with pytest.raises(ValueError, match="differ from"):
        assess_and_save(changed, phase1, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()
