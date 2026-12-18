"""Signing in with GitHub, and who the admin routes let through."""

from urllib.parse import parse_qs, urlsplit

import pytest
from itsdangerous import URLSafeTimedSerializer

ADMIN_PAGE = "http://127.0.0.1:8501/admin"


def sign_in(client, fake_github, login="MaximeMorotti"):
    """The whole sign-in, as a browser does it; returns the API's last answer."""
    fake_github.login = login
    to_github = client.get("/api/auth/login")
    state = parse_qs(urlsplit(to_github.headers["location"]).query)["state"][0]
    return client.get("/api/auth/callback", params={"code": fake_github.new_code(), "state": state})


def test_an_allowlisted_account_signs_in_and_reaches_the_admin_routes(client, fake_github):
    answer = sign_in(client, fake_github)

    assert answer.headers["location"] == ADMIN_PAGE
    session = client.get("/api/admin/session")
    assert session.status_code == 200
    assert session.json() == {"login": "MaximeMorotti"}


def admin_status(client, cookie: str | None = None) -> int:
    """What an admin route answers, with the browser's own cookies or with this session cookie."""
    if cookie is None:
        return client.get("/api/admin/session").status_code
    client.cookies.clear()
    return client.get("/api/admin/session", headers={"Cookie": f"tag_session={cookie}"}).status_code


def admin_routes(client) -> list[tuple[str, str]]:
    """Every (method, path) under /api/admin, as the API itself documents them."""
    paths = client.get("/openapi.json").json()["paths"]
    return [(method, path) for path, methods in paths.items() if path.startswith("/api/admin") for method in methods]


def test_every_admin_route_is_refused_without_a_session(client):
    routes = admin_routes(client)
    assert routes
    for method, path in routes:
        answer = client.request(method, path)
        assert answer.status_code == 401, (method, path)
        assert "error" in answer.json()


def test_the_allowlist_ignores_case(client, fake_github):
    sign_in(client, fake_github, login="maximemorotti")
    assert admin_status(client) == 200


def test_an_account_outside_the_allowlist_is_refused(client, fake_github):
    answer = sign_in(client, fake_github, login="Stranger")

    assert answer.headers["location"] == f"{ADMIN_PAGE}?error=not_allowed"
    assert "tag_session" not in client.cookies
    assert admin_status(client) == 401


def test_removing_an_account_from_the_allowlist_ends_its_access_at_once(client, fake_github, monkeypatch):
    sign_in(client, fake_github)
    monkeypatch.setenv("ADMIN_ALLOWLIST", "SomeoneElse")
    assert admin_status(client) == 403


def test_a_forged_cookie_is_refused(client, fake_github):
    sign_in(client, fake_github, login="SomeoneElse")
    payload, signature = client.cookies["tag_session"].split(".", 1)
    other_payload = URLSafeTimedSerializer("x").dumps("MaximeMorotti").split(".")[0]
    signed_with_another_secret = URLSafeTimedSerializer("another-secret" * 4, salt="session").dumps("MaximeMorotti")

    for cookie in (f"{other_payload}.{signature}", signed_with_another_secret, payload, "MaximeMorotti", ""):
        assert admin_status(client, cookie) == 401, cookie


def test_an_expired_session_is_refused(client, fake_github, later):
    sign_in(client, fake_github)
    cookie = client.cookies["tag_session"]
    later(59 * 60)
    assert admin_status(client, cookie) == 200
    later(61 * 60)
    assert admin_status(client, cookie) == 401


@pytest.mark.parametrize("name", ["GITHUB_CLIENT_ID", "GITHUB_CLIENT_SECRET", "SESSION_SECRET", "ADMIN_ALLOWLIST"])
@pytest.mark.parametrize("value", [None, "", " "])
def test_a_missing_setting_closes_the_admin_routes_only(client, small_models, fake_github, monkeypatch, name, value):
    sign_in(client, fake_github)
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)

    assert admin_status(client) == 503
    assert client.get("/api/auth/login").headers["location"] == f"{ADMIN_PAGE}?error=not_configured"
    callback = client.get("/api/auth/callback", params={"code": "x", "state": "x"})
    assert callback.headers["location"] == f"{ADMIN_PAGE}?error=not_configured"
    assert client.post("/predict", json={"title": "How do I parse JSON in C#?"}).status_code == 200


def test_a_session_secret_short_enough_to_guess_counts_as_missing(client, monkeypatch):
    monkeypatch.setenv("SESSION_SECRET", "secret")
    assert admin_status(client) == 503


def test_a_sign_in_this_browser_did_not_start_is_refused(client, fake_github):
    client.get("/api/auth/login")
    for state in ("forged", "é", ""):
        answer = client.get("/api/auth/callback", params={"code": fake_github.new_code(), "state": state})
        assert answer.headers["location"] == f"{ADMIN_PAGE}?error=failed"
        assert admin_status(client) == 401


def test_a_callback_without_any_started_sign_in_is_refused(client, fake_github):
    for params in ({"code": fake_github.new_code()}, {"code": fake_github.new_code(), "state": ""}):
        answer = client.get("/api/auth/callback", params=params)
        assert answer.headers["location"] == f"{ADMIN_PAGE}?error=failed"


def test_a_sign_in_cancelled_or_refused_by_github_says_so(client, fake_github):
    for params in ({"error": "access_denied"}, {"code": "not-a-code"}):
        to_github = client.get("/api/auth/login")
        state = parse_qs(urlsplit(to_github.headers["location"]).query)["state"][0]
        answer = client.get("/api/auth/callback", params={**params, "state": state})
        assert answer.headers["location"] == f"{ADMIN_PAGE}?error=failed"


def test_github_unreachable_says_so_and_keeps_open_sessions(client, fake_github):
    sign_in(client, fake_github)
    fake_github.down = True
    assert admin_status(client) == 200
    assert sign_in(client, fake_github).headers["location"] == f"{ADMIN_PAGE}?error=failed"


def test_signing_out_ends_the_access_of_this_browser(client, fake_github):
    sign_in(client, fake_github)
    answer = client.get("/api/auth/logout")
    assert answer.headers["location"] == ADMIN_PAGE
    assert admin_status(client) == 401


def test_the_session_cookie_is_out_of_reach_of_scripts_and_other_sites(client, fake_github, monkeypatch):
    attributes = sign_in(client, fake_github).headers["set-cookie"].lower()
    assert "httponly" in attributes and "samesite=lax" in attributes

    monkeypatch.setenv("TAG_UI_URL", "")  # behind the proxy, so online: same site, https only
    client.base_url = "https://tags.example"
    answer = sign_in(client, fake_github)
    assert answer.headers["location"] == "/admin"
    assert "secure" in answer.headers["set-cookie"].lower()
