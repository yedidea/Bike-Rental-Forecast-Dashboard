"""Run with: python -m streamlit run app.py."""

from pathlib import Path

import streamlit as st

from bike_forecast.ui import behaviour, compare, forecast, overview
from bike_forecast.ui.common import load_data


st.set_page_config(page_title="Rental Lab · Atlas", page_icon="◈", layout="wide", initial_sidebar_state="collapsed")
root = Path(__file__).resolve().parent
st.markdown(f"<style>{(root / 'src/bike_forecast/ui/atlas.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

screens = {"Data overview": overview, "Forecast one hour": forecast,
           "Compare models": compare, "Inspect behaviour": behaviour}
with st.container(key="atlas_header"):
    brand, navigation = st.columns([1, 3.5], vertical_alignment="center")
    with brand:
        st.markdown('<div class="brand"><span class="brand-mark">◈</span><div><strong>rental<span>.lab</span></strong><small>HOURLY FORECAST / 2012</small></div></div>', unsafe_allow_html=True)
    with navigation, st.container(key="navigation"):
        screen = st.radio("Dashboard screen", list(screens), horizontal=True, key="screen", label_visibility="collapsed")
st.markdown(f'<div class="topbar"><span>Bike Sharing / {screen} / 2011–2012</span><span class="status">● Frozen selections</span></div>', unsafe_allow_html=True)
try:
    data = load_data(root)
except (OSError, ValueError, KeyError) as error:
    st.error(f"Required saved data could not be loaded: {error}")
    st.info("Run `python -m bike_forecast.download` from the repository root, and keep artifacts/phase1 and artifacts/phase2 together. See README for installation and regeneration commands.")
    st.stop()
screens[screen].render(data)
st.markdown('<div class="footer">FOUNDATIONS OF DATA SCIENCE · OPTION B<br>Capital Bikeshare · UCI Bike Sharing dataset · Frozen historical replay</div>', unsafe_allow_html=True)
