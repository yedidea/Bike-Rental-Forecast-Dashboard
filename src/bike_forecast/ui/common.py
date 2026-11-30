"""Shared data loading and the small visual vocabulary of the Atlas dashboard."""

from dataclasses import dataclass
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from bike_forecast.data import read_and_audit
from bike_forecast.prediction import ForecastBundle, load_bundle


MODEL_LABELS = {
    "seasonal_baseline": "Seasonal baseline", "ridge": "Ridge", "lasso": "Lasso",
    "poisson": "Poisson", "bayesian": "Bayesian",
}
RUST, PURPLE = "#a63d25", "#51469c"


@dataclass
class DashboardData:
    root: Path
    bundle: ForecastBundle
    observations: pd.DataFrame
    audit: pd.DataFrame
    results: dict[str, pd.DataFrame]


@st.cache_resource(show_spinner=False)
def _models(directory):
    return load_bundle(directory)


@st.cache_data(show_spinner=False)
def _tables(root):
    audited = read_and_audit(root / "data/raw/hour.csv")
    results = {}
    for path in (root / "artifacts/phase2").glob("*.csv"):
        frame = pd.read_csv(path)
        for column in ("timestamp", "source_start", "source_end"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        results[path.stem] = frame
    return audited.observations, audited.audit, results


def load_data(root):
    root = Path(root).resolve()
    bundle = _models(root / "artifacts/phase2")
    observations, audit, results = _tables(root)
    coefficients = root / "artifacts/phase2" / bundle.config["lasso_coefficients_reference"]
    results["lasso_coefficients"] = pd.read_csv(coefficients)
    return DashboardData(root, bundle, observations, audit, results)


def hero(kicker, title, description):
    st.markdown(
        f'<div class="hero"><div class="kicker">{escape(kicker)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>',
        unsafe_allow_html=True,
    )


def kpi(label, value, note="", emphasis=False):
    st.markdown(
        f'<div class="kpi{" emphasis" if emphasis else ""}">'
        f'<div class="overline">{escape(str(label))}</div>'
        f'<div class="number">{escape(str(value))}</div>'
        f'<div class="sub">{escape(str(note))}</div></div>',
        unsafe_allow_html=True,
    )


def show_chart(fig, key, height=300):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Segoe UI, sans-serif", "color": "#61535d", "size": 12},
        colorway=[RUST, PURPLE], margin={"l": 65, "r": 16, "t": 40, "b": 55},
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    fig.update_xaxes(gridcolor="#e5dcd5", zerolinecolor="#ae9e94", automargin=True, title_standoff=12)
    fig.update_yaxes(gridcolor="#e5dcd5", zerolinecolor="#ae9e94", automargin=True, title_standoff=12)
    st.plotly_chart(fig, key=key, width="stretch", theme=None,
                    config={"displaylogo": False, "responsive": True})


def download(frame, label, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename,
                       mime="text/csv", key=key, on_click="ignore")
