"""The web app's only way to the models: HTTP calls to the FastAPI API (scripts/api.py).

The API's address comes from the TAG_API_URL environment variable (default http://127.0.0.1:8000),
so the web app can run on another machine than the API. TAG_PUBLIC_API_URL is the address the
visitor's browser uses for the same API (empty behind the proxy: the web app's own site).
"""

import os

import requests
import streamlit as st

API_URL = os.environ.get("TAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
PUBLIC_API_URL = os.environ.get("TAG_PUBLIC_API_URL", API_URL)
SESSION_COOKIE = "tag_session"  # auth.SESSION_COOKIE: set by the API, read here because the browser shares it
MODEL_KEYS = ("classic", "bert")

NO_MODEL = "Aucun modèle présent. Téléchargez-les avec `uv run scripts/download.py classic bert`."


class ApiError(Exception):
    """The API is unreachable or answered with an error; the message is shown to the user."""


def _call(method: str, path: str, *, timeout: float, **kwargs) -> requests.Response:
    # The proxy told the web app who the visitor is; without it the API would count every visitor as one.
    visitor = st.context.headers.get("X-Client-IP")
    headers = {"X-Client-IP": visitor} if visitor else {}
    try:
        return requests.request(method, API_URL + path, timeout=timeout, headers=headers, **kwargs)
    except requests.ConnectionError:
        raise ApiError(f"L'API ne répond pas sur {API_URL} : lancez-la avec `uv run scripts/api.py`.") from None
    except requests.Timeout:
        raise ApiError(f"L'API n'a pas répondu à temps ({path}).") from None


def _json(response: requests.Response):
    try:
        body = response.json()
    except ValueError:
        body = {}
    if not response.ok:
        raise ApiError(body.get("error") if isinstance(body, dict) and body.get("error") else f"HTTP {response.status_code}")
    return body


def has_session() -> bool:
    """Whether the browser holds a session cookie, valid or not."""
    return SESSION_COOKIE in st.context.cookies


def admin_login() -> str | None:
    """The GitHub account of the signed-in Administrator; None if the visitor is not signed in.
    Raises ApiError if the account was removed from the allowlist or the sign-in is not configured."""
    cookie = st.context.cookies.get(SESSION_COOKIE)
    response = _call("GET", "/api/admin/session", timeout=5, cookies={SESSION_COOKIE: cookie} if cookie else None)
    return None if response.status_code == 401 else _json(response)["login"]


def present_models() -> list[str]:
    """The keys of the models present on the API's side, in display order."""
    models = _json(_call("GET", "/api/models", timeout=5))
    return [key for key in MODEL_KEYS if models[key] == "present"]


def stats(key: str) -> dict | None:
    """The model's metrics, threshold curve and training report; None if it is not trained or downloaded."""
    response = _call("GET", f"/api/stats/{key}", timeout=600)  # first call scores the validation and test splits: minutes on CPU
    if response.status_code == 404:
        return None
    return _json(response)


def predict(title: str, threshold: float | None = None) -> list[dict]:
    """Each model's top 5 Tags for the Title, with their scores. `threshold` replaces each
    model's Confidence Threshold (None: the model's own)."""
    body = {"title": title, "threshold": threshold}
    return _json(_call("POST", "/predict", json=body, timeout=300))  # the first call loads the models


def predict_batch(titles: list[str], threshold: float | None = None) -> list[dict]:
    """Each model's top 5 Tags for every Title ('rows', in the same order)."""
    body = {"titles": titles, "threshold": threshold}
    return _json(_call("POST", "/predict/batch", json=body, timeout=3600))  # BERT on CPU: minutes
