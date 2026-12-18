import time
from uuid import uuid4

import pytest
from fake_github import CLIENT_ID, CLIENT_SECRET, FakeGitHub
from fastapi.testclient import TestClient

import api
import github
import paths
import prepare_data
from api import app
from published import PublishedModels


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
    monkeypatch.delenv("MAX_LOADED_MODELS", raising=False)
    monkeypatch.delenv("MODEL_REGISTRY", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(paths, "VERSIONS_DIR", tmp_path / "versions")
    for key, file in paths.MODEL_FILES.items():
        monkeypatch.setitem(paths.MODEL_FILES, key, tmp_path / file.name)
    monkeypatch.setattr(prepare_data, "POSTS_FILE", tmp_path / "posts.csv")
    monkeypatch.setattr(api, "published", PublishedModels())  # no model left in memory by another test


@pytest.fixture
def small_models(settings):
    """Both models present on the server, without the report of their results."""
    import small_models

    small_models.save_small_posts()
    small_models.save_small_classic()
    small_models.save_small_bert()
    return small_models


@pytest.fixture
def client():
    """A browser with its own cookies; redirects are not followed, so that tests see them.
    Each test is another visitor: the requests of one do not count in the rate limit of the next."""
    visitor = {"X-Client-IP": f"test-{uuid4()}"}
    with TestClient(app, base_url="http://127.0.0.1:8000", follow_redirects=False, headers=visitor) as browser:
        yield browser


@pytest.fixture
def later(monkeypatch):
    """later(seconds): move the clock forward."""
    now = time.time

    def move(seconds: float) -> None:
        monkeypatch.setattr(time, "time", lambda: now() + seconds)

    return move
