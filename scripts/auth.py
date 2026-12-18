"""Sign-in of the Administrators with GitHub, and the guard of every admin route.

Settings, all environment variables, read again at every request:
  GITHUB_CLIENT_ID, GITHUB_CLIENT_SECRET  the GitHub OAuth app (callback: <site>/api/auth/callback)
  SESSION_SECRET                          signs the session cookie: at least 32 random characters
  ADMIN_ALLOWLIST                         the accepted GitHub accounts, separated by commas
  TAG_UI_URL                              where the browser finds the web app (set by scripts/app.py;
                                          empty: on the API's own site, behind the proxy)
Without one of the first four, nobody can sign in and every admin route stays closed; the rest of the
API does not depend on them.
"""

import os
import secrets
from dataclasses import dataclass
from urllib.parse import urlencode

from fastapi import APIRouter, Cookie, Depends, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyCookie
from itsdangerous import BadData, URLSafeTimedSerializer

import github

SESSION_COOKIE, STATE_COOKIE = "tag_session", "tag_oauth_state"
SESSION_SECONDS = 60 * 60
STATE_SECONDS = 10 * 60  # the time left to accept on GitHub
MIN_SECRET_LENGTH = 32


@dataclass(frozen=True)
class Settings:
    client_id: str
    client_secret: str
    session_secret: str
    allowlist: frozenset[str]  # lower case: GitHub accounts ignore case

    def allows(self, account: str) -> bool:
        return account.lower() in self.allowlist

    @property
    def sessions(self) -> URLSafeTimedSerializer:
        return URLSafeTimedSerializer(self.session_secret, salt="session")


def settings() -> Settings | None:
    """The sign-in settings, or None if one is missing (or the secret is short enough to guess)."""
    client_id, client_secret, session_secret, accounts = (
        os.environ.get(name, "").strip()
        for name in ("GITHUB_CLIENT_ID", "GITHUB_CLIENT_SECRET", "SESSION_SECRET", "ADMIN_ALLOWLIST")
    )
    allowlist = frozenset(account.strip().lower() for account in accounts.split(",") if account.strip())
    if not (client_id and client_secret and len(session_secret) >= MIN_SECRET_LENGTH and allowlist):
        return None
    return Settings(client_id, client_secret, session_secret, allowlist)


def current_admin(session: str | None = Depends(APIKeyCookie(name=SESSION_COOKIE, auto_error=False))) -> str:
    """The signed-in Administrator; refuses the request if there is none."""
    current = settings()
    if current is None:
        raise HTTPException(503, "La connexion des Administrators n'est pas configurée sur ce serveur")
    try:
        account = current.sessions.loads(session or "", max_age=SESSION_SECONDS)
    except BadData:  # absent, forged or expired
        raise HTTPException(401, "Connectez-vous avec GitHub") from None
    if not current.allows(account):
        raise HTTPException(403, f"Le compte {account} n'est pas autorisé")
    return account


# ---------------------------------------------------------------- routes

auth_router = APIRouter(prefix="/api/auth", tags=["sign-in"])
# Every admin route goes on this router: that is what closes it to everybody else.
admin_router = APIRouter(prefix="/api/admin", tags=["admin"], dependencies=[Depends(current_admin)])


def _ui_url() -> str:
    return os.environ.get("TAG_UI_URL", "http://127.0.0.1:8501")


def _to_admin_page(error: str | None = None) -> RedirectResponse:
    """Back to the web app, which words the error: not_configured, not_allowed or failed."""
    return RedirectResponse(f"{_ui_url()}/admin" + (f"?error={error}" if error else ""), status_code=303)


def _set_cookie(response: RedirectResponse, name: str, value: str, seconds: int) -> None:
    # Lax, not Strict: the browser must send the state cookie when it comes back from GitHub.
    # Secure except in local use, where the web app is on plain http.
    secure = not _ui_url().startswith("http://")
    response.set_cookie(name, value, max_age=seconds, httponly=True, samesite="lax", secure=secure)


@auth_router.get("/login", status_code=303)
def login() -> RedirectResponse:
    """Send the browser to GitHub."""
    current = settings()
    if current is None:
        return _to_admin_page("not_configured")
    state = secrets.token_urlsafe(32)
    query = urlencode({"client_id": current.client_id, "state": state, "allow_signup": "false"})
    response = RedirectResponse(f"{github.WEB_URL}/login/oauth/authorize?{query}", status_code=303)
    _set_cookie(response, STATE_COOKIE, state, STATE_SECONDS)
    return response


@auth_router.get("/callback", status_code=303)
def callback(
    code: str = "", state: str = "", expected_state: str = Cookie(default="", alias=STATE_COOKIE, include_in_schema=False)
) -> RedirectResponse:
    """Where GitHub sends the browser back: opens the session, then shows the admin page."""
    current = settings()
    if current is None:
        return _to_admin_page("not_configured")
    # The state proves that this browser started the sign-in, not another site.
    if not (code and state and secrets.compare_digest(state.encode(), expected_state.encode())):
        return _to_admin_page("failed")
    try:
        account = github.login_of(code, current.client_id, current.client_secret)
    except github.GitHubError:
        response = _to_admin_page("failed")
    else:
        if current.allows(account):
            response = _to_admin_page()
            _set_cookie(response, SESSION_COOKIE, current.sessions.dumps(account), SESSION_SECONDS)
        else:
            response = _to_admin_page("not_allowed")
    response.delete_cookie(STATE_COOKIE)
    return response


@auth_router.get("/logout", status_code=303)
def logout() -> RedirectResponse:
    """Delete this browser's session cookie. The server keeps no list of sessions: a copy of the
    cookie made before would work until it expires."""
    response = _to_admin_page()
    response.delete_cookie(SESSION_COOKIE)
    return response


@admin_router.get("/session")
def session(admin: str = Depends(current_admin)) -> dict[str, str]:
    """The signed-in Administrator."""
    return {"login": admin}
