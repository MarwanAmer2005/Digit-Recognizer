"""Handwritten Digit Recognition Lab - Streamlit dashboard (entry point).

Run:  streamlit run app.py
Pages live in views/, the machine-learning code in src/.
"""
import streamlit as st

from views import (clustering_page, data_page, models_page, overview_page, predict_page,
                   preprocessing_page)
from views.common import sidebar_models
from views.theme import inject_css, theme_switch

st.set_page_config(page_title="Digit Recognition Lab", page_icon="✍️", layout="wide")
inject_css()

PAGES = {
    "overview": ("🏠 Overview", overview_page),
    "data": ("📊 Data", data_page),
    "preprocessing": ("🧹 Preprocessing", preprocessing_page),
    "models": ("🤖 Models", models_page),
    "clustering": ("🧩 Clustering", clustering_page),
    "predict": ("✍️ Predict", predict_page),
}

st.sidebar.markdown("### ✍️ Digit Recognition Lab")
keys = list(PAGES)
current = st.query_params.get("page", "overview")
choice = st.sidebar.radio("Page", keys, index=keys.index(current) if current in keys else 0,
                          format_func=lambda k: PAGES[k][0], label_visibility="collapsed")
st.query_params["page"] = choice          # keeps the page when the theme is switched

st.sidebar.divider()
cfg = sidebar_models()          # the dynamic part: model, settings, training size

st.sidebar.divider()
st.sidebar.markdown("#### Theme")
with st.sidebar:
    theme_switch()

PAGES[choice][1].render(cfg)
