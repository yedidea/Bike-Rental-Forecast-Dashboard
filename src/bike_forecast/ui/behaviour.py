"""Interactive views of the saved regularisation and error diagnostics."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bike_forecast.ui.common import MODEL_LABELS, PURPLE, RUST, download, hero, kpi, show_chart
from bike_forecast.ui.forecast import show_inputs, show_prediction


def render(data):
    """Inspect fixed Training/Validation fits and full-Test diagnostics."""
    hero(
        "04 / Model behaviour",
        "Understand why forecasts miss.",
        "Inspect regularisation, historical information, calibration, largest "
        "errors and signed residuals using the saved models and results.",
    )
    panels = st.tabs([
        "Regularisation", "History experiment", "Interval coverage",
        "Largest errors", "Residuals by hour",
    ])
    for panel, renderer in zip(panels, [
        _regularisation, _history, _coverage, _largest_errors, _residuals,
    ]):
        with panel:
            renderer(data)


def _period_note(config, period):
    bounds = config["periods"][period]
    end = pd.Timestamp(bounds["end_exclusive"]) - pd.Timedelta(hours=1)
    return f"{period.title()}: {bounds['start_inclusive']} through {end:%Y-%m-%d %H:%M}"


def _regularisation(data):
    scores = data.results["lasso_regularization"].sort_values("alpha")
    coefficients = data.results["lasso_coefficients"]
    selected = scores.loc[scores["selected"]].iloc[0]
    alphas = scores["alpha"].tolist()
    for column, field, title, ylabel in zip(
        st.columns(2),
        ["validation_mae", "nonzero_coefficients"],
        ["Lasso penalty vs Validation MAE", "Penalty vs retained coefficients"],
        ["Validation MAE (rentals/hour)", "Nonzero predictor coefficients"],
    ):
        with column, st.container(border=True):
            st.subheader(title)
            fig = go.Figure(go.Scatter(
                x=alphas, y=scores[field].tolist(), mode="lines+markers",
                name="Tested penalties", line={"color": PURPLE},
                hovertemplate="Alpha %{x:g}<br>%{y:.6g}<extra></extra>",
            ))
            fig.add_trace(go.Scatter(
                x=[selected["alpha"]], y=[selected[field]], mode="markers",
                name="Selected on Validation",
                marker={"color": RUST, "size": 13, "symbol": "diamond"},
                hovertemplate="Selected alpha %{x:g}<br>%{y:.6g}<extra></extra>",
            ))
            fig.update_xaxes(
                title="Lasso alpha (log scale)", type="log", tickvals=alphas,
                ticktext=[f"{alpha:g}" for alpha in alphas],
            )
            fig.update_yaxes(title=ylabel)
            show_chart(fig, key=f"lasso_{field}")

    with st.container(border=True):
        st.subheader("Inspect saved Lasso coefficients")
        st.caption(
            f"Selected alpha = {selected['alpha']:g} · "
            f"{int(selected['n_validation']):,} Validation hours. "
            "The intercept is excluded from the predictor count."
        )
        selector, intercept_panel, count_panel = st.columns(3)
        with selector:
            alpha = st.selectbox(
                "Lasso alpha", alphas, index=alphas.index(selected["alpha"]),
                format_func=lambda value: f"{value:g}", key="behaviour_lasso_alpha",
            )
        fit = scores.loc[scores["alpha"].eq(alpha)].iloc[0]
        fitted = coefficients.loc[coefficients["alpha"].eq(alpha)]
        intercept = fitted.loc[fitted["feature"].eq("intercept"), "coefficient"].iloc[0]
        predictors = fitted.loc[~fitted["feature"].eq("intercept"), ["feature", "coefficient"]].copy()
        tolerance = fit["coefficient_tolerance"]
        predictors["status"] = predictors["coefficient"].abs().gt(tolerance).map(
            {True: "Retained", False: "Zero (within tolerance)"}
        )
        with intercept_panel:
            kpi("Intercept (shown separately)", f"{intercept:.6f}")
        with count_panel:
            kpi("Nonzero predictor columns", f"{int(fit['nonzero_coefficients'])} / {len(predictors)}")
        st.caption(
            f"A coefficient is counted as nonzero when its absolute value exceeds {tolerance:g}. "
            "Values below are the original fitted coefficients. Their signs describe this "
            "transformed, correlated input set; they do not establish causal effects."
        )
        st.dataframe(
            predictors, hide_index=True, width="stretch", height=350,
            column_config={
                "feature": "Encoded feature", "status": "Status",
                "coefficient": st.column_config.NumberColumn("Coefficient", format="%.9g"),
            },
        )
        st.markdown("**Named coefficients across every tested penalty**")
        comparison = coefficients.loc[~coefficients["feature"].eq("intercept")].pivot(
            index="feature", columns="alpha", values="coefficient",
        ).reindex(index=predictors["feature"], columns=alphas)
        comparison.columns = [f"alpha = {value:g}" for value in comparison.columns]
        st.dataframe(
            comparison.reset_index(), hide_index=True, width="stretch", height=350,
            column_config={
                "feature": "Encoded feature",
                **{name: st.column_config.NumberColumn(format="%.9g") for name in comparison},
            },
        )
        download(coefficients, "Download full coefficient path", "lasso_coefficients.csv", "behaviour_coefficients")
        with st.expander("All tested penalties and Validation results"):
            st.dataframe(
                scores[["alpha", "n_validation", "validation_mae", "nonzero_coefficients", "selected"]],
                hide_index=True, width="stretch",
            )
            download(scores, "Download Lasso experiment", "lasso_regularization.csv", "behaviour_lasso_results")


def _history(data):
    results = data.results["history_experiment"]
    indexed = results.set_index("input_set")
    difference = indexed.loc["full", "calendar_minus_full_mae"]
    calendar_mae = indexed.loc["calendar_only", "validation_mae"]
    with st.container(border=True):
        st.subheader("Does earlier information help?")
        st.caption(
            "Ridge fitted on Training, with the penalty selected separately for each input set. "
            + _period_note(data.bundle.config, "validation")
        )
        left, right = st.columns(2)
        with left:
            kpi("Calendar-only minus full MAE", f"{difference:+.3f}",
                "rentals/hour · positive means full model is better", emphasis=True)
        with right:
            reduction = f"{difference / calendar_mae:.2%}" if calendar_mae else "Unavailable"
            kpi("Relative reduction", reduction, "versus calendar-only Ridge")
        table = results.copy()
        table.insert(1, "inputs_included", table["input_set"].map({
            "calendar_only": "Hour, weekday, month, holiday, workingday",
            "full": "Calendar + counts (1/24/168h), mean 24h, previous-hour weather, 7 missing flags",
        }))
        table["input_set"] = table["input_set"].map({
            "calendar_only": "Calendar only", "full": "Full required inputs",
        })
        st.dataframe(
            table.drop(columns="calendar_minus_full_mae"), hide_index=True, width="stretch",
            column_config={
                "input_set": "Input set", "inputs_included": "Inputs included",
                "selected_alpha": st.column_config.NumberColumn("Selected alpha", format="%g"),
                "n_training": "Training n", "n_validation": "Validation n",
                "validation_mae": st.column_config.NumberColumn("Validation MAE", format="%.6f"),
            },
        )
        st.info(
            "Additional historical inputs are associated with lower Validation error. "
            "This experiment includes counts and weather together; it does not establish "
            "the contribution of either one alone."
        )
        download(results, "Download history experiment", "history_experiment.csv", "behaviour_history")


def _coverage_table(rows, group_label):
    """Present percentages explicitly and keep empty groups unavailable."""
    table = rows[["group_value", "n", "coverage", "nominal_level", "mean_width"]].copy()
    table["group_value"] = table["group_value"].astype(int)
    if group_label == "Workingday":
        table["group_value"] = table["group_value"].map({0: "Nonworking day (0)", 1: "Working day (1)"})
    for name in ["coverage", "nominal_level"]:
        table[name] = table[name].map(lambda value: f"{value:.2%}" if pd.notna(value) else "Unavailable")
    table["mean_width"] = table["mean_width"].map(
        lambda value: f"{value:.3f}" if pd.notna(value) else "Unavailable"
    )
    return table.rename(columns={
        "group_value": group_label, "n": "n", "coverage": "Observed coverage",
        "nominal_level": "Nominal coverage", "mean_width": "Mean width",
    })


def _coverage(data):
    with st.container(border=True):
        st.subheader("Coverage vs nominal prediction intervals")
        st.caption(_period_note(data.bundle.config, "test") + " · original saved interval endpoints")
        left, right = st.columns(2)
        with left:
            model = st.selectbox(
                "Predictive model", ["bayesian", "poisson"], format_func=MODEL_LABELS.get,
                key="behaviour_coverage_model",
            )
        with right:
            level = st.selectbox("Nominal level", [.8, .95], format_func=lambda value: f"{value:.0%} interval",
                                 key="behaviour_coverage_level")
        coverage = data.results["interval_coverage"]
        rows = coverage.loc[coverage["model"].eq(model) & coverage["nominal_level"].eq(level)]
        overall = rows.loc[rows["group_by"].eq("overall")].iloc[0]
        hours = rows.loc[rows["group_by"].eq("hour")].sort_values("group_value")
        days = rows.loc[rows["group_by"].eq("workingday")].sort_values("group_value")
        left, right = st.columns(2)
        with left:
            observed = f"{overall['coverage']:.2%}" if pd.notna(overall["coverage"]) else "Unavailable"
            kpi("Observed full-test coverage", observed,
                f"Nominal {level:.0%} · {int(overall['n']):,} hours", emphasis=True)
        with right:
            width = f"{overall['mean_width']:.3f}" if pd.notna(overall["mean_width"]) else "Unavailable"
            kpi("Mean interval width", width, "rentals/hour · narrower is not automatically better")
        fig = go.Figure(go.Bar(
            x=hours["group_value"].astype(int).tolist(), y=(100 * hours["coverage"]).tolist(),
            name="Observed coverage", marker_color=PURPLE,
            customdata=hours[["n", "mean_width"]].to_numpy(),
            hovertemplate="Hour %{x}<br>Coverage %{y:.2f}%<br>n=%{customdata[0]}"
                          "<br>Mean width %{customdata[1]:.3f}<extra></extra>",
        ))
        fig.add_hline(y=100 * level, line_dash="dash", line_color=RUST, annotation_text=f"Nominal {level:.0%}")
        fig.update_xaxes(title="Target hour of day", tickmode="linear", dtick=1)
        fig.update_yaxes(title="Observed coverage (%)", range=[0, 105])
        show_chart(fig, key="behaviour_coverage_chart")
        left, right = st.columns([1.15, 1])
        with left:
            st.markdown("**Coverage by hour of day**")
            st.dataframe(_coverage_table(hours, "Hour"), hide_index=True, width="stretch", height=380)
        with right:
            st.markdown("**Coverage by workingday**")
            st.dataframe(_coverage_table(days, "Workingday"), hide_index=True, width="stretch")
            st.info(
                "Observed undercoverage is a model finding. The original intervals are preserved; "
                "there is no recalibration using Test outcomes. Each group uses its own n. "
                "Empty groups are marked unavailable."
            )
        download(rows, "Download selected coverage audit", f"coverage_{model}_{int(level * 100)}.csv", "behaviour_coverage_download")


def _largest_errors(data):
    errors = data.results["largest_errors"].sort_values("rank")
    default = data.bundle.config["default_model"]
    with st.container(border=True):
        st.subheader("10 largest absolute Test errors")
        st.caption(
            f"Frozen default: {MODEL_LABELS[default]} · selected on Validation. "
            + _period_note(data.bundle.config, "test")
        )
        st.dataframe(
            errors[["rank", "timestamp", "model", "actual_count", "point_forecast", "signed_residual", "absolute_error"]],
            hide_index=True, width="stretch",
            column_config={
                "rank": "Rank", "timestamp": st.column_config.DatetimeColumn("Timestamp", format="YYYY-MM-DD HH:mm"),
                "model": "Model", "actual_count": "Actual count",
                **{name: st.column_config.NumberColumn(label, format="%.6f") for name, label in [
                    ("point_forecast", "Point forecast"), ("signed_residual", "Signed residual"), ("absolute_error", "Absolute error"),
                ]},
            },
        )
        ranks = errors.set_index("rank")
        rank = st.selectbox(
            "Inspect an error case", ranks.index.tolist(),
            format_func=lambda value: f"#{value} · {ranks.loc[value, 'timestamp']:%Y-%m-%d %H:%M}",
            key="behaviour_error_rank",
        )
        selected = ranks.loc[rank]
        st.subheader("Selected forecast details")
        st.markdown(f"**{selected['timestamp']:%Y-%m-%d %H:%M} · {MODEL_LABELS[selected['model']]}**")
        show_prediction(selected, selected["model"])
        actual, signed, absolute = st.columns(3)
        with actual:
            kpi("Recorded actual count", f"{selected['actual_count']:g}")
        with signed:
            kpi("Signed residual", f"{selected['signed_residual']:+.6f}", "actual minus scored point forecast")
        with absolute:
            kpi("Absolute error", f"{selected['absolute_error']:.6f}", "rentals/hour")
        inputs = data.results["largest_error_inputs"]
        inputs = inputs.loc[inputs["timestamp"].eq(selected["timestamp"]) & inputs["model"].eq(selected["model"])]
        show_inputs(inputs)
        download(inputs, "Download this case's input evidence", f"error_{rank}_inputs.csv", "behaviour_error_inputs")
        download(errors, "Download ten largest errors", "largest_errors.csv", "behaviour_errors")


def _residuals(data):
    residuals = data.results["residuals_by_hour"].sort_values("hour")
    default = data.bundle.config["default_model"]
    with st.container(border=True):
        st.subheader("Average signed residual by hour")
        st.caption(f"Frozen default: {MODEL_LABELS[default]} · " + _period_note(data.bundle.config, "test"))
        st.write(
            "Actual minus scored point forecast. Positive means underprediction; negative means "
            "overprediction. Opposing errors may cancel in this signed average."
        )
        fig = go.Figure(go.Bar(
            x=residuals["hour"].tolist(), y=residuals["mean_signed_residual"].tolist(),
            marker_color=[RUST if value >= 0 else PURPLE for value in residuals["mean_signed_residual"]],
            customdata=residuals["n"].to_numpy(),
            hovertemplate="Hour %{x}<br>Mean residual %{y:.3f}<br>n=%{customdata}<extra></extra>",
        ))
        fig.add_hline(y=0, line_color="#61535d")
        fig.update_xaxes(title="Target hour of day", tickmode="linear", dtick=1)
        fig.update_yaxes(title="Mean signed residual (rentals/hour)")
        show_chart(fig, key="behaviour_residual_chart")
        table = residuals[["hour", "mean_signed_residual", "n"]].copy()
        table["mean_signed_residual"] = table["mean_signed_residual"].map(
            lambda value: f"{value:+.6f}" if pd.notna(value) else "Unavailable"
        )
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            "hour": "Target hour", "mean_signed_residual": "Mean signed residual", "n": "Observed n",
        })
        st.caption("All 24 target hours are shown; empty hour groups are unavailable, not zero.")
        download(residuals, "Download hourly residuals", "residuals_by_hour.csv", "behaviour_residuals")
