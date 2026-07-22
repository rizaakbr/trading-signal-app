"""
Entrypoint for the Trading Signal Prediction app.

This file only sets up page config and navigation. Actual page content lives in
views/home.py and views/indicator_guide.py. Run with:

    streamlit run streamlit_app.py

Requires Streamlit >= 1.36 for st.Page / st.navigation. The `position="top"` option
requires a reasonably recent Streamlit version too — if the nav shows up in both
the sidebar and the top bar, update Streamlit (`pip install -U streamlit`); that
combination was a known bug in a couple of intermediate Streamlit releases.
"""

import streamlit as st

st.set_page_config(page_title="Trading Signal Prediction", page_icon="📈", layout="wide")

home_page = st.Page("views/home.py", title="Home", icon="🏠", default=True)
guide_page = st.Page("views/indicator_guide.py", title="Indicator Guide", icon="📖")

pg = st.navigation([home_page, guide_page], position="top")
pg.run()
