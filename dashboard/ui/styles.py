import streamlit as st
from pathlib import Path


CUSTOM_CSS = Path(__file__).resolve().parent.parent / "assets" / "custom.css"


def inject_base_styles():
    css = ""
    if CUSTOM_CSS.exists():
        css = CUSTOM_CSS.read_text(encoding="utf-8")

    st.markdown(
        """
        <style>
        :root {
            --mx-bg: #070B17;
            --mx-sidebar: #0B1020;
            --mx-card: #11172C;
            --mx-card-2: #151D39;
            --mx-border: rgba(139,149,215,.15);
            --mx-text: #F8FAFC;
            --mx-muted: #8B95B5;
            --mx-indigo: #5B5BF0;
            --mx-cyan: #14B8D4;
            --mx-pass: #22C55E;
            --mx-fail: #EF4444;
            --mx-review: #F59E0B;
        }
        """ + css + """
        [data-testid="stBaseButton-primary"],
        [data-testid="stBaseButton-primary"] *,
        .stButton > button[kind="primary"],
        .stButton > button[kind="primary"] *,
        .stDownloadButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"] * {
            color: #FFFFFF !important;
            -webkit-text-fill-color: #FFFFFF !important;
            opacity: 1 !important;
            text-shadow: 0 1px 2px rgba(0,0,0,.55);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
