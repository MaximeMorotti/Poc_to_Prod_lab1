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
page.run()
