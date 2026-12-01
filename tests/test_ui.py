"""Exercise the actual app's controls, frozen forecasts and reveal boundary."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso, PoissonRegressor, Ridge
from streamlit.testing.v1 import AppTest

from bike_forecast.assess import assess_and_save
from bike_forecast.data import read_and_audit
from bike_forecast.models import BayesianLinearRegression, SeasonalBaseline
from bike_forecast.prediction import load_bundle
from bike_forecast.preprocessing import FeaturePreprocessor
from bike_forecast.ui import common
from bike_forecast.ui.forecast import forecast


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def ui_data(trained_run, tmp_path_factory):
    source, phase1, _ = trained_run
    output = tmp_path_factory.mktemp("ui_results")
    assess_and_save(source, phase1, output)
    audited = read_and_audit(source)
    results = {path.stem: pd.read_csv(path) for path in output.glob("*.csv")}
    for frame in results.values():
        for column in ("timestamp", "source_start", "source_end"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
    results["lasso_coefficients"] = pd.read_csv(phase1 / "lasso_coefficients.csv")
    return common.DashboardData(ROOT, load_bundle(output), audited.observations, audited.audit, results)


@pytest.fixture
def app(ui_data, monkeypatch):
    monkeypatch.setattr(common, "load_data", lambda root: ui_data)

    def forbidden_fit(*args, **kwargs):
        raise AssertionError("The UI must never fit models or preprocessing.")

    for cls in (Ridge, Lasso, PoissonRegressor, BayesianLinearRegression, SeasonalBaseline, FeaturePreprocessor):
        monkeypatch.setattr(cls, "fit", forbidden_fit)
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()


def test_all_screens_render_without_training(app):
    for screen in ("Data overview", "Forecast one hour", "Compare models", "Inspect behaviour"):
        app.radio(key="screen").set_value(screen).run()
        assert not app.exception
    assert len(app.tabs) == 5


@pytest.mark.parametrize("model", list(common.MODEL_LABELS))
def test_forecast_then_reveal_matches_saved_rows_and_resets(app, ui_data, model):
    app.radio(key="screen").set_value("Forecast one hour").run()
    app.selectbox(key="forecast_model").set_value(model).run()
    assert app.button(key="reveal_count").disabled
    assert "forecast_result" not in app.session_state
    app.button(key="run_forecast").click().run()
    assert not app.exception
    result = app.session_state["forecast_result"]
    assert "actual_count" not in result["prediction"]
    assert "revealed_count" not in app.session_state
    saved = ui_data.results["predictions"]
    saved = saved.loc[saved.model.eq(model) & saved.timestamp.eq(result["target"])].iloc[0]
    np.testing.assert_allclose(result["prediction"], saved[result["prediction"].index].astype(float),
                               equal_nan=True, rtol=1e-10, atol=1e-8)
    assert len(result["inputs"]) == 12
    history = result["inputs"].loc[~result["inputs"].source_kind.eq("calendar")]
    assert (history.source_end < result["target"]).all()
    if model == "seasonal_baseline":
        assert result["inputs"].loc[result["inputs"].used_by_model, "feature"].tolist() == ["hour", "workingday"]
    app.button(key="reveal_count").click().run()
    assert not app.exception
    assert app.session_state["revealed_count"] == saved.actual_count
    # Changing the hour must immediately remove both the forecast and actual.
    app.selectbox(key="forecast_hour").set_value(pd.Timestamp("2012-08-01 01:00")).run()
    assert "forecast_result" not in app.session_state and "revealed_count" not in app.session_state
    assert app.button(key="reveal_count").disabled
    app.button(key="run_forecast").click().run()
    app.button(key="reveal_count").click().run()
    other = "ridge" if model != "ridge" else "bayesian"
    app.selectbox(key="forecast_model").set_value(other).run()
    assert "forecast_result" not in app.session_state and "revealed_count" not in app.session_state
    assert app.button(key="reveal_count").disabled


def test_ui_prediction_excludes_target_and_future_observations(ui_data):
    target = pd.Timestamp("2012-08-01 00:00")
    before = forecast(ui_data, target, "bayesian")
    observations = ui_data.observations.copy()
    observations.loc[observations.index >= target, ["cnt", "temp", "hum", "windspeed"]] = [9999, 0.99, 0.99, 0.99]
    changed = common.DashboardData(ui_data.root, ui_data.bundle, observations, ui_data.audit, ui_data.results)
    after = forecast(changed, target, "bayesian")
    pd.testing.assert_series_equal(before["prediction"], after["prediction"])
    pd.testing.assert_frame_equal(before["inputs"], after["inputs"])


@pytest.mark.parametrize("target", ["2012-05-01 01:00", "2012-08-02", "2013-01-01"])
def test_unavailable_or_non_test_hours_fail_clearly(ui_data, target):
    with pytest.raises(ValueError, match="observed hour"):
        forecast(ui_data, target, "bayesian")


def test_missing_data_has_actionable_message(monkeypatch):
    def missing(root):
        raise FileNotFoundError("hour.csv")

    monkeypatch.setattr(common, "load_data", missing)
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    assert not app.exception
    assert "Required saved data could not be loaded" in app.error[0].value
    assert "bike_forecast.download" in app.info[0].value
