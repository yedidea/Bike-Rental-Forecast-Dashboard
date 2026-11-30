"""Fixed model comparison and exactly filtered saved forecast exports."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bike_forecast.prediction import MODEL_ORDER

from .common import MODEL_LABELS, download, hero, kpi, show_chart


def filter_forecasts(predictions, model, start, end):
    """Return the saved Test rows displayed for one model and inclusive dates."""
    if model not in MODEL_ORDER:
        raise ValueError("Choose one of the five saved forecasting methods.")
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end:
        raise ValueError("Choose a From date on or before the To date.")
    return predictions.loc[
        predictions["period"].eq("test") & predictions["model"].eq(model)
        & predictions["timestamp"].ge(start)
        & predictions["timestamp"].lt(end + pd.Timedelta(days=1))
    ].sort_values("timestamp").copy()


def _forecast_panel(data):
    config = data.bundle.config
    bounds = config["periods"]["test"]
    first = pd.Timestamp(bounds["start_inclusive"]).date()
    last = (pd.Timestamp(bounds["end_exclusive"]) - pd.Timedelta(days=1)).date()
    with st.container(border=True):
        st.subheader("Actual vs predicted · time plot")
        st.caption("Explore one saved model over selected Test dates. The full-test scores above stay fixed.")
        model_column, start_column, end_column = st.columns([1.3, 1, 1])
        with model_column:
            model = st.selectbox("Model", MODEL_ORDER, index=MODEL_ORDER.index(config["default_model"]),
                                 format_func=MODEL_LABELS.get, key="compare_model")
        with start_column:
            start = st.date_input("From (Test)", first, min_value=first, max_value=last, key="compare_start")
        with end_column:
            end = st.date_input("To (Test)", last, min_value=first, max_value=last, key="compare_end")
        try:
            displayed = filter_forecasts(data.results["predictions"], model, start, end)
        except ValueError as error:
            st.error(str(error))
            return
        st.caption(f"{MODEL_LABELS[model]} · Test · {start} → {end} · {len(displayed):,} observed hours")
        if displayed.empty:
            st.info("No recorded Test hours are available in this range. Choose different dates.")
            return
        calendar = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1), freq="h", inclusive="left")
        timeline = displayed.set_index("timestamp")[["actual_count", "point_forecast"]].reindex(calendar)
        fig = go.Figure()
        for column, label in (("actual_count", "Recorded count"), ("point_forecast", "Point forecast")):
            fig.add_scatter(
                x=timeline.index, y=timeline[column], name=label, mode="lines", connectgaps=False,
                hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:,.3f} rentals<extra>%{fullData.name}</extra>",
            )
        fig.update_layout(xaxis_title="Test timestamp", yaxis_title="Rentals per hour")
        show_chart(fig, key="compare_timeline", height=360)
        download(displayed, "Download displayed forecasts CSV", f"{model}_test_{start}_{end}.csv", key="compare_download_displayed")
        with st.expander("Displayed forecast rows"):
            st.dataframe(displayed, hide_index=True, width="stretch", height=300)
        st.caption("The export contains exactly these saved model/date rows, including unrounded predictions and outcomes. Missing target hours remain gaps.")


def render(data):
    config = data.bundle.config
    metrics = data.results["metrics"]
    default = config["default_model"]
    selected_metric = metrics.loc[metrics["model"].eq(default)].iloc[0]
    heading, export = st.columns([4, 1], vertical_alignment="bottom")
    with heading:
        hero("03 / Fixed final-test benchmark", "Compare without reselecting.",
             f"All five saved methods score the same {int(selected_metric['n_test']):,} observed Test hours. "
             f"The {MODEL_LABELS[default]} default was selected on Validation.")
    with export:
        download(metrics, "Download full metrics CSV", "metrics.csv", key="compare_download_metrics")
    columns = st.columns(3, gap="medium")
    with columns[0]:
        kpi("Validation-selected default", MODEL_LABELS[default], "Lowest frozen Validation MAE", emphasis=True)
    with columns[1]:
        kpi("Test MAE · default", f"{selected_metric['mae']:.3f}", "Rentals per hour · full Test period")
    with columns[2]:
        kpi("Common Test sample", f"{int(selected_metric['n_test']):,}", "Fixed Final Test · Aug–Dec 2012")

    left, right = st.columns([1.5, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Full-test model scores")
        st.caption("2012-08-01 → 2012-12-31 · Fixed scores, unaffected by the chart filter. Lower MAE/RMSE is better.")
        table = metrics[["model", "mae", "rmse", "n_test", "training_time_seconds", "is_default"]].copy()
        table["model"] = table["model"].map(MODEL_LABELS)
        table = table.rename(columns={"model": "Model", "mae": "MAE", "rmse": "RMSE", "n_test": "Test n",
                                      "training_time_seconds": "Fit seconds", "is_default": "Default"})
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "MAE": st.column_config.NumberColumn(format="%.6f"),
            "RMSE": st.column_config.NumberColumn(format="%.6f"),
            "Fit seconds": st.column_config.NumberColumn(format="%.6f"),
        })
        st.caption("Fit time measures the selected estimator's original Phase 1 fit call; it excludes preprocessing, candidate search and prediction.")
        with st.expander("Timing definition and numerical precision"):
            st.write(config["timing"]["definition"])
            st.write("Scores use unrounded point forecasts. Ridge, Lasso and Bayesian negative point forecasts are clipped to zero. "
                     "Table rounding may make different scores appear equal; the saved Validation choice is retained.")
    with right, st.container(border=True):
        st.subheader("Validation selection — frozen")
        st.caption("2012-05-01 → 2012-07-31 · The choice made before final-test evaluation.")
        results = data.results["validation_results"]
        selection = results.loc[results["experiment"].eq("main") & results["selected"], [
            "model", "alpha", "validation_mae", "n_validation", "default",
        ]].copy()
        selection["model"] = selection["model"].map(MODEL_LABELS)
        selection = selection.rename(columns={"model": "Model", "alpha": "Selected α", "validation_mae": "Validation MAE",
                                              "n_validation": "Validation n", "default": "Default"})
        st.dataframe(selection, hide_index=True, width="stretch", column_config={
            "Validation MAE": st.column_config.NumberColumn(format="%.9f"),
            "Selected α": st.column_config.NumberColumn(format="%.1e"),
        })
        st.caption("α is a penalty for Ridge/Lasso/Poisson and prior precision for Bayesian regression. The baseline has no α.")

    _forecast_panel(data)
    with st.container(border=True):
        st.subheader("Poisson probability score")
        st.caption("Poisson · full Test period · mean negative log probability of the recorded count. Lower is better.")
        poisson = metrics.loc[metrics["model"].eq("poisson")].iloc[0]
        left, right = st.columns(2)
        with left:
            kpi("Mean negative log probability", f"{poisson['mean_negative_log_probability']:.4f}", "Natural logarithms · nats per observed hour")
        with right:
            kpi("Observed Test hours evaluated", f"{int(poisson['n_test']):,}", "Fixed full-period probability score")
        st.caption("This scores the Poisson count probability with its fitted mean held fixed. It is separate from point errors and is not a Gaussian density score.")
