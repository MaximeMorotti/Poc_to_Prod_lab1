import time

import pytest
from fake_github import CLIENT_ID, CLIENT_SECRET, FakeGitHub
from fastapi.testclient import TestClient

import github
import paths
from api import app


@pytest.fixture
def fake_github(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(github, "WEB_URL", fake.url)
    monkeypatch.setattr(github, "API_URL", fake.url)
    yield fake
    fake.close()


@pytest.fixture(autouse=True)
def settings(monkeypatch, tmp_path):
    """A complete configuration, and no model on disk: the rules tested here do not need one."""
    monkeypatch.setenv("GITHUB_CLIENT_ID", CLIENT_ID)
    monkeypatch.setenv("GITHUB_CLIENT_SECRET", CLIENT_SECRET)
    monkeypatch.setenv("SESSION_SECRET", "a-secret-only-used-by-the-tests-0123456789")
    monkeypatch.setenv("ADMIN_ALLOWLIST", "MaximeMorotti, SomeoneElse")
    monkeypatch.delenv("TAG_UI_URL", raising=False)
    for key in paths.MODEL_FILES:
        monkeypatch.setitem(paths.MODEL_FILES, key, tmp_path / key)


@pytest.fixture
def client():
    """A browser with its own cookies; redirects are not followed, so that tests see them."""
    with TestClient(app, base_url="http://127.0.0.1:8000", follow_redirects=False) as browser:
        yield browser


@pytest.fixture
def later(monkeypatch):
    """later(seconds): move the clock forward."""
    now = time.time

    def move(seconds: float) -> None:
        monkeypatch.setattr(time, "time", lambda: now() + seconds)

    return move
