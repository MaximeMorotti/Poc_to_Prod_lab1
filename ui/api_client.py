"""The web app's only way to the models: HTTP calls to the FastAPI API (scripts/api.py).

The API's address comes from the TAG_API_URL environment variable (default http://127.0.0.1:8000),
so the web app can run on another machine than the API.
"""

import os

import requests

API_URL = os.environ.get("TAG_API_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL_KEYS = ("classic", "bert")


class ApiError(Exception):
    """The API is unreachable or answered with an error; the message is shown to the user."""


def _call(method: str, path: str, *, timeout: float, **kwargs) -> requests.Response:
    try:
        return requests.request(method, API_URL + path, timeout=timeout, **kwargs)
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


def status() -> dict:
    """Each model's job: status, action, progress, step, log, and model ('present', 'incomplete', 'absent')."""
    return _json(_call("GET", "/api/status", timeout=5))


def scan() -> dict:
    """The hardware the BERT Model trains on. The first call imports torch on the API side."""
    return _json(_call("GET", "/api/scan", timeout=120))


def start(action: str, key: str) -> dict:
    """Start a training ('train') or a download ('download'): {'ok': bool, 'message': str}."""
    return _json(_call("POST", f"/api/{action}/{key}", timeout=30))


def present_models() -> list[str]:
    """The keys of the models present on the API's side, in display order."""
    jobs = status()
    return [key for key in MODEL_KEYS if jobs[key]["model"] == "present"]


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
