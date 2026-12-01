"""Exercise the behaviour selectors against the actual saved statistical evidence."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest


@pytest.fixture(scope="module")
def behaviour_data():
    root = Path(__file__).resolve().parents[1]
    directory = root / "artifacts/phase2"
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    frames = {}
    for name in (
        "lasso_regularization", "history_experiment", "interval_coverage",
        "largest_errors", "largest_error_inputs", "residuals_by_hour",
    ):
        frames[name] = pd.read_csv(directory / f"{name}.csv")
        for column in ("timestamp", "source_start", "source_end"):
            if column in frames[name]:
                frames[name][column] = pd.to_datetime(frames[name][column])
    frames["lasso_coefficients"] = pd.read_csv(directory / config["lasso_coefficients_reference"])
    return SimpleNamespace(bundle=SimpleNamespace(config=config), results=frames)


def _page(data):
    from bike_forecast.ui.behaviour import render

    render(data)


def _app(data):
    app = AppTest.from_function(_page, args=(data,), default_timeout=15).run()
    assert not app.exception
    return app


def _plot(tab, index=0):
    return json.loads(tab.get("plotly_chart")[index].proto.spec)


def _html(tab):
    return "\n".join(element.value for element in tab.markdown)


def test_all_lasso_candidates_and_named_coefficients_follow_penalty_selector(behaviour_data):
    app = _app(behaviour_data)
    assert [tab.label for tab in app.tabs] == [
        "Regularisation", "History experiment", "Interval coverage",
        "Largest errors", "Residuals by hour",
    ]
    scores = behaviour_data.results["lasso_regularization"].sort_values("alpha")
    selected = scores.loc[scores["selected"]].iloc[0]
    assert app.selectbox(key="behaviour_lasso_alpha").value == selected["alpha"]
    for index, field in enumerate(("validation_mae", "nonzero_coefficients")):
        plot = _plot(app.tabs[0], index)
        assert plot["layout"]["xaxis"]["type"] == "log"
        assert plot["layout"]["xaxis"]["tickvals"] == scores["alpha"].tolist()
        assert plot["data"][0]["x"] == scores["alpha"].tolist()
        assert plot["data"][0]["y"] == scores[field].tolist()
        assert plot["data"][1]["x"] == [selected["alpha"]]
        assert plot["data"][1]["y"] == [selected[field]]

    app.selectbox(key="behaviour_lasso_alpha").set_value(100.0).run()
    assert not app.exception
    fitted = behaviour_data.results["lasso_coefficients"].query("alpha == 100")
    predictors = fitted.loc[fitted["feature"].ne("intercept")]
    displayed = app.tabs[0].dataframe[0].value
    assert len(displayed) == 59
    assert "intercept" not in displayed["feature"].tolist()
    assert displayed["feature"].tolist() == predictors["feature"].tolist()
    assert displayed["coefficient"].tolist() == predictors["coefficient"].tolist()
    assert displayed["status"].eq("Retained").sum() == 2
    assert f"{fitted.loc[fitted['feature'].eq('intercept'), 'coefficient'].iloc[0]:.6f}" in _html(app.tabs[0])
    comparison = app.tabs[0].dataframe[1].value.set_index("feature")
    assert comparison.shape == (59, 8)
    for alpha in scores["alpha"]:
        expected = behaviour_data.results["lasso_coefficients"].query("alpha == @alpha").set_index("feature")
        pd.testing.assert_series_equal(
            comparison[f"alpha = {alpha:g}"], expected.loc[comparison.index, "coefficient"], check_names=False,
        )


def test_history_experiment_uses_saved_validation_counts_and_difference(behaviour_data):
    app = _app(behaviour_data)
    expected = behaviour_data.results["history_experiment"]
    displayed = app.tabs[1].dataframe[0].value
    for column in ("selected_alpha", "n_training", "n_validation", "validation_mae"):
        assert displayed[column].tolist() == expected[column].tolist()
    assert displayed["inputs_included"].str.len().gt(0).all()
    difference = expected.iloc[0]["calendar_minus_full_mae"]
    assert f"{difference:+.3f}" in _html(app.tabs[1])
    assert "Validation: 2012-05-01 through 2012-07-31 23:00" in " ".join(
        element.value for element in app.tabs[1].caption
    )


def test_interval_selectors_use_each_models_saved_groups_and_own_counts(behaviour_data):
    app = _app(behaviour_data)
    for model in ("bayesian", "poisson"):
        for level in (.8, .95):
            app.selectbox(key="behaviour_coverage_model").set_value(model)
            app.selectbox(key="behaviour_coverage_level").set_value(level).run()
            assert not app.exception
            expected = behaviour_data.results["interval_coverage"].query("model == @model and nominal_level == @level")
            tab = app.tabs[2]
            for index, group, size in ((0, "hour", 24), (1, "workingday", 2)):
                rows = expected.query("group_by == @group").sort_values("group_value")
                displayed = tab.dataframe[index].value
                assert len(displayed) == size
                assert displayed["n"].tolist() == rows["n"].tolist()
                assert displayed["Observed coverage"].tolist() == [f"{value:.2%}" for value in rows["coverage"]]
                assert displayed["Nominal coverage"].eq(f"{level:.2%}").all()
                assert displayed["Mean width"].tolist() == [f"{value:.3f}" for value in rows["mean_width"]]
            overall = expected.query("group_by == 'overall'").iloc[0]
            assert f"{overall['coverage']:.2%}" in _html(tab)
            assert f"{overall['mean_width']:.3f}" in _html(tab)
            assert _plot(tab)["layout"]["shapes"][0]["y0"] == level * 100


def test_empty_coverage_and_residual_groups_are_unavailable(behaviour_data):
    data = deepcopy(behaviour_data)
    coverage = data.results["interval_coverage"]
    empty = coverage["group_by"].eq("hour") & coverage["group_value"].eq(3)
    coverage.loc[empty, "n"] = 0
    coverage.loc[empty, ["coverage", "mean_width"]] = float("nan")
    residuals = data.results["residuals_by_hour"]
    residuals.loc[residuals["hour"].eq(3), "n"] = 0
    residuals.loc[residuals["hour"].eq(3), "mean_signed_residual"] = float("nan")
    app = _app(data)
    displayed = app.tabs[2].dataframe[0].value.set_index("Hour").loc[3]
    assert displayed["n"] == 0
    assert displayed["Observed coverage"] == displayed["Mean width"] == "Unavailable"
    assert _plot(app.tabs[2])["data"][0]["y"][3] is None
    assert app.tabs[4].dataframe[0].value.set_index("hour").loc[3, "mean_signed_residual"] == "Unavailable"
    assert _plot(app.tabs[4])["data"][0]["y"][3] is None


def test_error_case_opens_its_complete_saved_forecast_and_input_provenance(behaviour_data):
    app = _app(behaviour_data)
    errors = behaviour_data.results["largest_errors"]
    displayed = app.tabs[3].dataframe[0].value
    assert len(displayed) == 10
    assert displayed["timestamp"].tolist() == errors["timestamp"].tolist()
    assert displayed["model"].eq(behaviour_data.bundle.config["default_model"]).all()

    for rank in (1, 9):
        app.selectbox(key="behaviour_error_rank").set_value(rank).run()
        assert not app.exception
        expected = errors.set_index("rank").loc[rank]
        tab = app.tabs[3]
        assert f"{expected['timestamp']:%Y-%m-%d %H:%M}" in _html(tab)
        assert f"{expected['actual_count']:g}" in _html(tab)
        assert f"{expected['signed_residual']:+.6f}" in _html(tab)
        for level in (80, 95):
            assert f"[{expected[f'lower_{level}']:,.3f}, {expected[f'upper_{level}']:,.3f}]" in _html(tab)
        variances = tab.dataframe[1].value
        assert variances["Value"].tolist() == expected[[
            "raw_mean", "noise_variance", "coefficient_variance", "total_variance",
        ]].tolist()
        inputs = behaviour_data.results["largest_error_inputs"]
        inputs = inputs.loc[inputs["timestamp"].eq(expected["timestamp"])]
        displayed = tab.dataframe[2].value
        assert len(displayed) == 12
        for shown, source in (("Input", "feature"), ("Raw value", "raw_value"), ("Missing?", "missing"),
                              ("Training median replacement", "replacement"), ("Value used", "value"), ("Used by model?", "used_by_model")):
            pd.testing.assert_series_equal(displayed[shown].reset_index(drop=True), inputs[source].reset_index(drop=True), check_names=False)
        history = displayed.set_index("Input").loc["cnt_mean_24h", "Source time / window"]
        window = inputs.set_index("feature").loc["cnt_mean_24h"]
        assert history == f"{window['source_start']:%Y-%m-%d %H:%M} → {window['source_end']:%Y-%m-%d %H:%M}"


def test_hourly_residual_chart_keeps_all_means_counts_and_zero_reference(behaviour_data):
    app = _app(behaviour_data)
    expected = behaviour_data.results["residuals_by_hour"].sort_values("hour")
    tab = app.tabs[4]
    table = tab.dataframe[0].value
    assert table["hour"].tolist() == list(range(24))
    assert table["n"].tolist() == expected["n"].tolist()
    assert table["mean_signed_residual"].tolist() == [f"{value:+.6f}" for value in expected["mean_signed_residual"]]
    plot = _plot(tab)
    assert plot["data"][0]["y"] == expected["mean_signed_residual"].tolist()
    assert plot["layout"]["shapes"][0]["y0"] == plot["layout"]["shapes"][0]["y1"] == 0
    assert "Positive means underprediction" in _html(tab)
