"""The calls to GitHub. Tests replace WEB_URL and API_URL with a fake GitHub."""

import base64
import hashlib
from pathlib import Path

import requests

WEB_URL = "https://github.com"
API_URL = "https://api.github.com"
TIMEOUT = 10  # seconds
TRANSFER_TIMEOUT = 60  # seconds without receiving anything


class GitHubError(Exception):
    """GitHub is unreachable or refused the request."""


class Refused(GitHubError):
    """GitHub answered that it does not accept the request (4xx): it did nothing."""


class Conflict(Refused):
    """The file changed since it was read."""


class WrongFingerprint(Exception):
    """The downloaded file is not the one expected. It was deleted."""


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


# ---------------------------------------------------------------- files of a branch


def _call(method: str, url: str, token: str | None, *, timeout: float = TIMEOUT, **kwargs) -> dict:
    headers = {"Accept": "application/vnd.github+json", **kwargs.pop("headers", {})}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        answer = requests.request(method, url, headers=headers, timeout=timeout, **kwargs)
        if answer.status_code == 409:
            raise Conflict("409")
        answer.raise_for_status()
        return answer.json() if answer.content else {}
    except requests.HTTPError as error:
        status = error.response.status_code
        raise (Refused if status < 500 else GitHubError)(f"HTTP {status}") from error
    except requests.RequestException as error:
        raise GitHubError(type(error).__name__) from error


def read_file(repository: str, branch: str, path: str, token: str | None) -> tuple[bytes, str]:
    """The file's content, and its revision: write_file needs it."""
    answer = _call("GET", f"{API_URL}/repos/{repository}/contents/{path}", token, params={"ref": branch})
    try:
        return base64.b64decode(answer["content"]), answer["sha"]
    except (KeyError, TypeError, ValueError) as error:
        raise GitHubError("unexpected answer") from error


def write_file(repository: str, branch: str, path: str, content: bytes, revision: str, message: str, token: str) -> None:
    """Commit the file; raises Conflict if it is no longer at this revision."""
    body = {"message": message, "content": base64.b64encode(content).decode(), "sha": revision, "branch": branch}
    _call("PUT", f"{API_URL}/repos/{repository}/contents/{path}", token, json=body)


# ---------------------------------------------------------------- workflows


def start_workflow(repository: str, workflow: str, branch: str, inputs: dict[str, str], token: str) -> None:
    body = {"ref": branch, "inputs": inputs}
    _call("POST", f"{API_URL}/repos/{repository}/actions/workflows/{workflow}/dispatches", token, json=body)


def workflow_runs(repository: str, workflow: str, count: int, token: str | None) -> list[dict]:
    """The workflow's last runs, the most recent first."""
    url = f"{API_URL}/repos/{repository}/actions/workflows/{workflow}/runs"
    return _call("GET", url, token, params={"per_page": count})["workflow_runs"]


# ---------------------------------------------------------------- releases


def download(repository: str, release: str, name: str, sha256: str, size: int, target: Path) -> None:
    """Save a file of a release as `target`, which only ever exists with the expected fingerprint."""
    partial = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, received = hashlib.sha256(), 0
    try:
        url = f"{WEB_URL}/{repository}/releases/download/{release}/{name}"
        with requests.get(url, stream=True, timeout=(TIMEOUT, TRANSFER_TIMEOUT)) as answer, partial.open("wb") as out:
            answer.raise_for_status()
            for chunk in answer.iter_content(1 << 20):
                received += len(chunk)
                if received > size:  # not the expected file: do not fill the disk with it
                    break
                digest.update(chunk)
                out.write(chunk)
        if received != size or digest.hexdigest() != sha256:
            raise WrongFingerprint(name)
        partial.replace(target)
    except requests.HTTPError as error:
        raise GitHubError(f"{name}: HTTP {error.response.status_code}") from error
    except requests.RequestException as error:
        raise GitHubError(f"{name}: {type(error).__name__}") from error
    finally:
        partial.unlink(missing_ok=True)


def release_url(repository: str, tag: str) -> str:
    return f"{WEB_URL}/{repository}/releases/tag/{tag}"


def create_release(repository: str, tag: str, description: str, files: list[Path], token: str) -> None:
    """Publish the files as a new release. It stays a draft, that nobody sees, until all are sent."""
    draft = _call(
        "POST",
        f"{API_URL}/repos/{repository}/releases",
        token,
        json={"tag_name": tag, "name": tag, "body": description, "draft": True},
    )
    upload_url = draft["upload_url"].split("{")[0]  # ends with a template: {?name,label}
    for file in files:
        with file.open("rb") as content:
            _call(
                "POST", upload_url, token, params={"name": file.name}, data=content,
                headers={"Content-Type": "application/octet-stream"}, timeout=TRANSFER_TIMEOUT,
            )  # fmt: skip
    _call("PATCH", f"{API_URL}/repos/{repository}/releases/{draft['id']}", token, json={"draft": False, "make_latest": "false"})
