"""Session-local Forecast -> Reveal workflow, using only frozen fitted objects."""

import pandas as pd
import streamlit as st

from bike_forecast.diagnostics import error_inputs
from bike_forecast.ui.common import MODEL_LABELS, hero, kpi


def clear_forecast():
    st.session_state.pop("forecast_result", None)
    st.session_state.pop("revealed_count", None)


def forecast(data, target, model):
    """Compute from permitted inputs, without returning any target outcome."""
    target = pd.Timestamp(target)
    period = data.bundle.config["periods"]["test"]
    start, end = period["start_inclusive"], period["end_exclusive"]
    if target not in data.observations.index or not pd.Timestamp(start) <= target < pd.Timestamp(end):
        raise ValueError("Choose an observed hour in the final Test period.")
    prediction, _ = data.bundle.forecast_hour(data.observations, target, model)
    inputs = error_inputs(data.observations, pd.DataFrame({"timestamp": [target], "model": [model]}),
                          data.bundle.preprocessor)
    return {"target": target, "model": model, "prediction": prediction.iloc[0], "inputs": inputs}


def show_prediction(prediction, model):
    kpi("Predicted hourly rentals", f"{prediction['point_forecast']:,.3f}",
        "Unrounded point forecast used for scoring", emphasis=True)
    for column, level in zip(st.columns(2), (80, 95), strict=True):
        with column:
            lower, upper = prediction.get(f"lower_{level}"), prediction.get(f"upper_{level}")
            available = lower is not None and pd.notna(lower) and pd.notna(upper)
            kpi(f"{level}% prediction interval", f"[{lower:,.3f}, {upper:,.3f}]" if available else "Unavailable",
                "Central predictive interval" if available else "This method provides point forecasts only")
    if model == "bayesian":
        st.caption("Gaussian distribution uses the raw mean and keeps negative endpoints. Variances are in squared rentals.")
        st.dataframe(pd.DataFrame({
            "Quantity": ["Raw predictive mean", "Observation-noise variance", "Coefficient-uncertainty variance", "Total predictive variance"],
            "Value": [prediction[name] for name in ("raw_mean", "noise_variance", "coefficient_variance", "total_variance")],
        }), hide_index=True, width="stretch")
    elif model == "poisson":
        st.caption(f"Poisson mean (fixed): {prediction['poisson_mean']:.6f}. Integer endpoints are distribution quantiles.")
    elif model in ("ridge", "lasso"):
        st.caption(f"Raw mean: {prediction['raw_mean']:.6f}. Only the scored point forecast is clipped at zero.")


def show_inputs(inputs):
    table = inputs.copy()
    table["Source time / window"] = [
        "Known target calendar" if row.source_kind == "calendar" else
        f"{row.source_start:%Y-%m-%d %H:%M}" +
        (f" → {row.source_end:%Y-%m-%d %H:%M}" if row.source_start != row.source_end else "")
        for row in table.itertuples()
    ]
    table = table.rename(columns={"feature": "Input", "raw_value": "Raw value", "missing": "Missing?",
                                  "replacement": "Training median replacement", "value": "Value used", "used_by_model": "Used by model?"})
    st.dataframe(table[["Input", "Raw value", "Source time / window", "Missing?", "Training median replacement", "Value used", "Used by model?"]],
                 hide_index=True, width="stretch", height=470)
    st.caption("Weather stays in supplied normalized units. Missing flags describe history before replacement; blank replacement means none was needed. The baseline uses only hour and workingday.")


def render(data):
    hero("02 / Historical replay", "Forecast first. Reveal later.",
         "Choose an observed Test hour and a frozen model. Predict using completed earlier hours, then reveal the recorded outcome separately.")
    period = data.bundle.config["periods"]["test"]
    start, end = period["start_inclusive"], period["end_exclusive"]
    targets = data.observations.index[(data.observations.index >= start) & (data.observations.index < end)]
    if targets.empty:
        st.error("No observed Test hours are available.")
        return
    example = pd.Timestamp("2012-08-01 08:00")
    default_index = int(targets.get_loc(example)) if example in targets else 0
    with st.container(border=True, key="forecast_controls"):
        hour_col, model_col = st.columns([1.6, 1])
        target = hour_col.selectbox("Recorded test timestamp", targets, index=default_index,
                                   format_func=lambda t: t.strftime("%Y-%m-%d %H:%M"),
                                   key="forecast_hour", on_change=clear_forecast)
        model = model_col.selectbox("Saved model", list(MODEL_LABELS),
                                    index=list(MODEL_LABELS).index(data.bundle.config["default_model"]),
                                    format_func=lambda m: MODEL_LABELS[m] + (" · default" if m == data.bundle.config["default_model"] else ""),
                                    key="forecast_model", on_change=clear_forecast)
        buttons = st.columns([1, 1.4, 3])
        if buttons[0].button("Forecast", type="primary", width="stretch", key="run_forecast"):
            clear_forecast()
            try:
                st.session_state.forecast_result = forecast(data, target, model)
            except (ValueError, KeyError) as error:
                st.error(str(error))
        result = st.session_state.get("forecast_result")
        if result and (result["target"] != target or result["model"] != model):
            clear_forecast()
            result = None
        if buttons[1].button("Reveal recorded count", disabled=result is None, width="stretch", key="reveal_count"):
            st.session_state.revealed_count = int(data.observations.loc[result["target"], "cnt"])
        st.caption(f"{len(targets):,} observed Test timestamps · changing hour or model clears the previous forecast and outcome.")

    left, right = st.columns([1.5, 1])
    with left, st.container(border=True):
        st.subheader("Forecast output")
        st.caption(f"{target:%Y-%m-%d %H:%M} · {MODEL_LABELS[model]} · Test")
        if result is None:
            st.info("Ready for a historical replay. Press Forecast to calculate.")
        else:
            show_prediction(result["prediction"], model)
        revealed = st.session_state.get("revealed_count")
        if result is not None and revealed is not None:
            residual = revealed - float(result["prediction"]["point_forecast"])
            st.divider()
            kpi("Recorded count", f"{revealed:,}", "Revealed after forecasting")
            for column, label, value in zip(st.columns(2), ("Signed error · actual − forecast", "Absolute error"), (residual, abs(residual)), strict=True):
                with column:
                    kpi(label, f"{value:,.3f}", "rentals/hour")
        else:
            st.caption("Outcome hidden until Reveal recorded count.")
    with right, st.container(border=True):
        st.subheader("Frozen model reference")
        st.write(f"**{MODEL_LABELS[model]}** · fitted on Training, selected on Validation")
        settings = data.bundle.config["selected_settings"][model]
        st.write(f"Validation MAE: **{settings['validation_mae']:.6f}** rentals/hour")
        if "alpha" in settings and settings["alpha"] is not None:
            st.write(f"Selected alpha: **{settings['alpha']:g}**")
        st.caption("Model file")
        st.code(data.bundle.config["model_references"][model], language=None)
        st.caption("Saved settings")
        st.json(settings, expanded=True)
        st.info("Target-hour rentals and observed weather are excluded from this hour's prediction. Saved models are never retrained in the dashboard.")
    with st.container(border=True):
        st.subheader("Inputs used & source provenance")
        if result is None:
            st.caption("Forecast to inspect the calendar, completed-hour sources, missing flags and stored replacements.")
        else:
            show_inputs(result["inputs"])
