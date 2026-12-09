"""The web app (Streamlit): three pages that call the FastAPI API through api_client.py.

Usage: uv run streamlit run ui/app.py   (the API must be running: uv run scripts/api.py),
or start both at once with uv run scripts/app.py.
"""

import os

import streamlit as st

from api_client import API_URL

st.set_page_config(page_title="Tag Suggestion", page_icon="🏷️", layout="wide")

page = st.navigation(
    [
        st.Page("train_page.py", title="1. Entraînement", icon="🏋️", default=True),
        st.Page("stats_page.py", title="2. Statistiques", icon="📊", url_path="stats"),
        st.Page("test_page.py", title="3. Test des modèles", icon="🏷️", url_path="test"),
    ]
)
# Behind the Docker image's proxy the API's documentation is public on this site's /docs;
# otherwise the browser, on the same machine, reaches the API directly.
DOCS_URL = os.environ.get("TAG_DOCS_URL", f"{API_URL}/docs")
with st.sidebar:
    st.caption(f"API : [{DOCS_URL}]({DOCS_URL})")
# Race-car decoration on top of the theme (.streamlit/config.toml): looks only, no content.
st.html(
    """<style>
    /* checkered flag along the top of the page */
    [data-testid="stDecoration"] {
        background-image: repeating-conic-gradient(#111 0 25%, #fff 0 50%);
        background-size: 14px 14px; height: 14px;
    }
    /* lightning-yellow stripe down the red sidebar */
    [data-testid="stSidebar"] { box-shadow: inset -6px 0 0 #FFD200; }
    /* titles: italic, yellow underline like a racing decal, bolt before the page title */
    h1 { font-style: italic; letter-spacing: .02em;
         text-shadow: 3px 3px 0 #8C0A0A; border-bottom: 4px solid #FFD200; padding-bottom: .2em; }
    h1::before { content: "⚡ "; color: #FFD200; }
    h2, h3 { font-style: italic; color: #FFD200; }
    /* buttons: red-to-orange paint job with a yellow edge */
    .stButton button, .stDownloadButton button, .stFormSubmitButton button {
        background: linear-gradient(100deg, #E10600 0%, #E10600 60%, #FF8A00 100%);
        color: #fff; border: 2px solid #FFD200; font-weight: 700; font-style: italic;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover {
        transform: skewX(-8deg) translateX(3px); box-shadow: -6px 0 0 #FFD200; color: #fff;
    }
    /* cards with a red racing stripe on the left */
    [data-testid="stVerticalBlockBorderWrapper"] { border-left: 5px solid #E10600 !important; }
    </style>"""
)
page.run()
