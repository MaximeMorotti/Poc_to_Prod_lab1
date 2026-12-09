"""The web app (Streamlit): three pages that call the FastAPI API through api_client.py.

Usage: uv run streamlit run ui/app.py   (the API must be running: uv run scripts/api.py),
or start both at once with uv run scripts/app.py.
"""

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
with st.sidebar:
    st.caption(f"API : [{API_URL}/docs]({API_URL}/docs)")
page.run()
