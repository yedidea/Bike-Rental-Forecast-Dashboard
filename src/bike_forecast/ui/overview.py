"""Source audit, observed rental patterns, and frozen count distributions."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .common import download, hero, kpi, show_chart


def filter_observations(observations, start, end):
    """Select whole source-local dates, including every hour of the last day."""
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if start > end:
        raise ValueError("Choose a From date on or before the To date.")
    return observations.loc[
        (observations.index >= start) & (observations.index < end + pd.Timedelta(days=1))
    ].copy()


def hourly_counts(observations, start, end):
    """Keep absent timestamps as NaN, distinct from observed zero rentals."""
    selected = filter_observations(observations, start, end)
    hours = pd.date_range(
        pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize() + pd.Timedelta(days=1),
        freq="h", inclusive="left", name="timestamp",
    )
    return selected["cnt"].reindex(hours)


def hourly_patterns(observations):
    """Return all 24 × 2 groups, with unavailable means for empty groups."""
    grouped = observations.assign(hour=observations.index.hour).groupby(["hour", "workingday"])["cnt"].agg(
        mean_count="mean", n="size",
    )
    groups = pd.MultiIndex.from_product([range(24), [0, 1]], names=["hour", "workingday"])
    grouped = grouped.reindex(groups)
    grouped["n"] = grouped["n"].fillna(0).astype(int)
    return grouped.reset_index()


def _audit_count(audit, metric, scope="full"):
    return int(audit.loc[audit["scope"].eq(scope) & audit["metric"].eq(metric), "count"].item())


def _distribution(data):
    bins = data.results["count_distribution"]
    summary = data.bundle.config["evaluation"]["distribution"]
    labels = [
        f"({row.lower:g}, ∞)" if pd.isna(row.upper)
        else f"{'[' if index == 0 else '('}{row.lower:g}, {row.upper:g}]"
        for index, row in enumerate(bins.itertuples(index=False))
    ]
    with st.container(border=True):
        st.subheader("Count distribution · Training vs Validation")
        st.caption("Fixed full periods. Shared bins use Training's 20th, 40th, 60th and 80th percentiles.")
        left, right = st.columns([1.5, 1], gap="large")
        with left:
            fig = go.Figure()
            for period, label in (("training", "Training"), ("validation", "Validation")):
                fig.add_bar(
                    x=labels, y=bins[f"{period}_proportion"], name=label,
                    customdata=bins[f"{period}_count"],
                    hovertemplate="%{x}<br>Share: %{y:.2%}<br>Observed hours: %{customdata:,}<extra>%{fullData.name}</extra>",
                )
            fig.update_layout(barmode="group", xaxis_title="Rental-count bin", yaxis_title="Proportion of observed hours")
            fig.update_yaxes(tickformat=".0%", rangemode="tozero")
            show_chart(fig, key="overview_distribution", height=320)
        with right:
            kpi("Total Variation distance", f"{summary['total_variation']:.5f}", "0 = identical bin proportions; 1 = disjoint", emphasis=True)
            table = pd.DataFrame({
                "Count bin": labels, "Training n": bins["training_count"],
                "Training %": bins["training_proportion"] * 100,
                "Validation n": bins["validation_count"], "Validation %": bins["validation_proportion"] * 100,
            })
            st.dataframe(table, hide_index=True, width="stretch", column_config={
                "Training %": st.column_config.NumberColumn(format="%.2f%%"),
                "Validation %": st.column_config.NumberColumn(format="%.2f%%"),
            })
        st.caption(f"Training n = {summary['n_training']:,} · Validation n = {summary['n_validation']:,}. "
                   "These values are unaffected by the overview date filter. Brackets include a boundary; parentheses exclude it.")


def render(data):
    heading, export = st.columns([4.3, 1], vertical_alignment="bottom")
    with heading:
        hero("01 / Data overview", "Know the hours. Trust the source.",
             "Audit hourly records, examine missing timestamps and rental patterns, and compare Training and Validation count distributions.")
    with export:
        download(data.audit, "Download audit CSV", "data_audit.csv", key="overview_download_audit")
    config = data.bundle.config
    columns = st.columns(4, gap="medium")
    with columns[0]:
        kpi("Observed hourly records", f"{len(data.observations):,}", "Full source period · 2011–2012", emphasis=True)
    with columns[1]:
        kpi("Missing hourly timestamps", f"{_audit_count(data.audit, 'missing_hours'):,}", "Full source period · absent is not zero")
    with columns[2]:
        kpi("Duplicate / excluded", f"{_audit_count(data.audit, 'duplicate_timestamp_groups'):,} / {_audit_count(data.audit, 'excluded_rows'):,}",
            "Full source audit · timestamp groups / rows")
    with columns[3]:
        kpi("Observed test hours", f"{config['observed_counts']['test']:,}", "Fixed Final Test · Aug–Dec 2012")

    first, last = data.observations.index.min().date(), data.observations.index.max().date()
    with st.container(border=True):
        st.subheader("Explore observed timestamps")
        st.caption("This range changes the source timeline, hourly patterns and source records. Model periods stay fixed.")
        left, right = st.columns(2)
        with left:
            start = st.date_input("From date", first, min_value=first, max_value=last, key="overview_start")
        with right:
            end = st.date_input("To date", last, min_value=first, max_value=last, key="overview_end")
        try:
            selected = filter_observations(data.observations, start, end)
            timeline = hourly_counts(data.observations, start, end)
        except ValueError as error:
            st.error(str(error))
            return
        st.caption(f"Selected: {start} → {end} · {len(selected):,} observed · {int(timeline.isna().sum()):,} missing "
                   f"· {len(timeline):,} expected hours. The four counters above cover the full source period.")

    left, right = st.columns([1.5, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Hourly rental counts & gaps")
        st.caption(f"Recorded rentals · {start} → {end}")
        fig = go.Figure(go.Scatter(
            x=timeline.index, y=timeline, name="Recorded count", mode="lines", connectgaps=False,
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>%{y:,.0f} rentals<extra></extra>",
        ))
        fig.update_layout(xaxis_title="Source timestamp", yaxis_title="Rentals per hour")
        show_chart(fig, key="overview_timeline", height=300)
        st.caption("Gaps remain unobserved hours; an observed zero stays zero.")
        with st.expander("Missing timestamps in this range"):
            missing = timeline.index[timeline.isna()]
            if len(missing):
                st.dataframe(pd.DataFrame({"Missing timestamp": missing}), hide_index=True, width="stretch", height=220)
            else:
                st.info("Every hourly timestamp in this range is observed.")
    with right, st.container(border=True):
        st.subheader("Patterns by hour and workday")
        st.caption("Mean observed rentals for the selected dates, with group sizes.")
        groups = hourly_patterns(selected)
        fig = go.Figure()
        for status, label in ((0, "Nonworking day"), (1, "Working day")):
            group = groups.loc[groups["workingday"].eq(status)]
            fig.add_scatter(
                x=group["hour"], y=group["mean_count"], mode="lines+markers", name=label,
                connectgaps=False, customdata=group["n"],
                hovertemplate="Hour %{x}:00<br>Mean %{y:.2f}<br>n = %{customdata:,}<extra>%{fullData.name}</extra>",
            )
        fig.update_layout(xaxis_title="Hour of day", yaxis_title="Mean rentals per hour")
        fig.update_xaxes(tickvals=[0, 6, 12, 18, 23])
        show_chart(fig, key="overview_hourly_patterns", height=300)
        table = groups.copy()
        table["workingday"] = table["workingday"].map({0: "Nonworking", 1: "Working"})
        st.dataframe(table.rename(columns={"hour": "Hour", "workingday": "Day type", "mean_count": "Mean rentals", "n": "Observed n"}),
                     hide_index=True, width="stretch", height=210,
                     column_config={"Mean rentals": st.column_config.NumberColumn(format="%.2f")})
        st.caption("An empty group has n = 0 and an unavailable mean.")

    left, right = st.columns([1.5, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Source records & field definitions")
        st.caption("One row is one recorded system-wide hour. Weather retains its supplied normalized units.")
        st.dataframe(selected.reset_index(), hide_index=True, width="stretch", height=280)
        with st.expander("All source columns and forecast availability"):
            st.markdown((data.root / "docs" / "data_dictionary.md").read_text(encoding="utf-8"))
    with right, st.container(border=True):
        st.subheader("Chronological splits")
        st.caption("Fit, select settings, then evaluate in chronological order.")
        for period, title in (("training", "Training"), ("validation", "Validation"), ("test", "Final Test")):
            bounds = config["periods"][period]
            last_day = (pd.Timestamp(bounds["end_exclusive"]) - pd.Timedelta(days=1)).date()
            st.markdown(f"**{title} · {config['observed_counts'][period]:,} observed hours**")
            st.caption(f"{bounds['start_inclusive']} → {last_day} · {_audit_count(data.audit, 'missing_hours', period):,} missing hours")
        st.info("Changing a date filter never changes model fitting, validation selection or the full-test scores.")
        with st.expander("Complete audit and exclusion reasons"):
            st.dataframe(data.audit, hide_index=True, width="stretch")
    _distribution(data)
