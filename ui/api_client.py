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


def _admin_call(method: str, path: str, *, timeout: float, **kwargs) -> requests.Response:
    """With the visitor's session: the API decides whether it is an Administrator's."""
    cookie = st.context.cookies.get(SESSION_COOKIE)
    return _call(method, path, timeout=timeout, cookies={SESSION_COOKIE: cookie} if cookie else None, **kwargs)


def admin_login() -> str | None:
    """The GitHub account of the signed-in Administrator; None if the visitor is not signed in.
    Raises ApiError if the account was removed from the allowlist or the sign-in is not configured."""
    response = _admin_call("GET", "/api/admin/session", timeout=5)
    return None if response.status_code == 401 else _json(response)["login"]


def registry() -> dict:
    """Every Model Version by model (the published one, the previous one, the Candidates), and the
    trainings' frequency with the date of the next one."""
    return _json(_admin_call("GET", "/api/admin/registry", timeout=120))  # may download a version published elsewhere


def publish(version: str, confirm_below_target: bool) -> dict:
    body = {"version": version, "confirm_below_target": confirm_below_target}
    return _json(_admin_call("POST", "/api/admin/publish", json=body, timeout=300))


def roll_back(version: str) -> dict:
    """Publish the previous version again; `version` is its id, as shown to the Administrator."""
    return _json(_admin_call("POST", "/api/admin/rollback", json={"version": version}, timeout=300))


def trainings() -> list[dict]:
    """The last trainings, the most recent first: models, state, start and link to the run."""
    return _json(_admin_call("GET", "/api/admin/trainings", timeout=30))


def train(models: list[str]) -> None:
    """Start a training of these models on GitHub Actions."""
    _json(_admin_call("POST", "/api/admin/trainings", json={"models": models}, timeout=30))


def choose_frequency(frequency: str) -> dict:
    """Plan a training every week ("weekly"), every month ("monthly") or never ("none")."""
    return _json(_admin_call("PUT", "/api/admin/schedule", json={"frequency": frequency}, timeout=120))


def download_url(key: str) -> str:
    """Where the visitor's browser downloads the model's Published Version."""
    return f"{PUBLIC_API_URL}/api/models/{key}/download"


def models() -> dict[str, dict]:
    """Every model by key, in display order: name, version, status, Precision Target, results on test, training date."""
    return _json(_call("GET", "/api/models", timeout=5))


def stats(key: str) -> dict:
    """The report saved with the model: metrics, threshold curve and training."""
    return _json(_call("GET", f"/api/stats/{key}", timeout=30))


def predict(title: str, model: str, threshold: float | None = None) -> dict:
    """The model's top 5 Tags for the Title ('tags'), with their scores. `threshold` replaces its
    Confidence Threshold (None: the model's own)."""
    body = {"title": title, "model": model, "threshold": threshold}
    # The request may load the model, and waits for its turn behind the other visitors' batches.
    return _json(_call("POST", "/predict", json=body, timeout=300))


def predict_batch(titles: list[str], model: str, threshold: float | None = None) -> dict:
    """The model's top 5 Tags for every Title ('rows', in the same order)."""
    body = {"titles": titles, "model": model, "threshold": threshold}
    return _json(_call("POST", "/predict/batch", json=body, timeout=1800))  # the BERT Model on 0.1 CPU: minutes
