"""The API's calls to GitHub. Tests replace WEB_URL and API_URL with a fake GitHub."""

import requests

WEB_URL = "https://github.com"
API_URL = "https://api.github.com"
TIMEOUT = 10  # seconds


class GitHubError(Exception):
    """GitHub is unreachable or refused the request."""


def login_of(code: str, client_id: str, client_secret: str) -> str:
    """The account that accepted the sign-in, from the single-use code GitHub sent back.

    The access token is only used for this question, then forgotten.
    """
    try:
        answer = requests.post(
            f"{WEB_URL}/login/oauth/access_token",
            data={"client_id": client_id, "client_secret": client_secret, "code": code},
            headers={"Accept": "application/json"},
            timeout=TIMEOUT,
        )
        answer.raise_for_status()
        token = answer.json().get("access_token")  # a refused code is a 200 without a token
        if not token:
            raise GitHubError("GitHub refused the sign-in code")
        user = requests.get(f"{API_URL}/user", headers={"Authorization": f"Bearer {token}"}, timeout=TIMEOUT)
        user.raise_for_status()
        return user.json()["login"]
    except (requests.RequestException, KeyError) as error:
        raise GitHubError(str(error)) from error
