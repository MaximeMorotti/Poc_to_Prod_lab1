"""A GitHub that runs on this machine: a real HTTP server, so the API talks to it as to the real one."""

import base64
import hashlib
import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

CLIENT_ID, CLIENT_SECRET = "test-client-id", "test-client-secret"
REPOSITORY, TOKEN = "someone/models", "test-token"


class FakeGitHub:
    """`login` is the account of the person who signs in; `down` makes every answer an error.

    It holds one repository: `registry`, the file on the branch of that name, and `releases`, the
    files of each published release. `before_write` is called once, just before the next change of the
    registry is examined: what somebody else does at the same time. `trainings` are the runs of the
    training workflow, the most recent first; `has_workflow` is whether the default branch has it.
    """

    def __init__(self):
        self.login = "MaximeMorotti"
        self.down = False
        self._codes: set[str] = set()
        self._tokens: dict[str, str] = {}
        self.registry = b'{"versions": {}, "models": {}}'
        self.commits: list[str] = []
        self.releases: dict[str, dict[str, bytes]] = {}
        self.before_write: Callable[[], None] | None = None
        self.trainings: list[dict] = []
        self.has_workflow = True
        self._drafts: dict[str, tuple[str, dict[str, bytes]]] = {}
        self._writing = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake._get(self)

            def do_POST(self):
                fake._post(self)

            def do_PUT(self):
                fake._write_registry(self)

            def do_PATCH(self):
                fake._publish_release(self)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def new_code(self) -> str:
        """The single-use code GitHub hands over once the person accepted."""
        code = f"code-{len(self._codes) + len(self._tokens)}"
        self._codes.add(code)
        return code

    def _get(self, request: BaseHTTPRequestHandler) -> None:
        url = urlsplit(request.path)
        if self.down:
            return _answer(request, 503, {})
        if url.path == "/login/oauth/authorize":  # only for a try in a browser: the person accepts at once
            query = parse_qs(url.query)
            request.send_response(302)
            answer = urlencode({"code": self.new_code(), "state": query["state"][0]})
            request.send_header("Location", f"{CALLBACK_URL}?{answer}")
            request.end_headers()
            return None
        if url.path == "/user":
            login = self._tokens.get(request.headers.get("Authorization", "").removeprefix("Bearer "))
            return _answer(request, 200, {"login": login}) if login else _answer(request, 401, {"message": "Bad credentials"})
        if url.path == CONTENTS and parse_qs(url.query)["ref"] == ["registry"]:
            content = base64.encodebytes(self.registry).decode()  # in lines, as GitHub does
            return _answer(request, 200, {"content": content, "sha": self._revision()})
        if url.path == f"{WORKFLOW}/runs" and self.has_workflow:
            size = int(parse_qs(url.query)["per_page"][0])
            return _answer(request, 200, {"total_count": len(self.trainings), "workflow_runs": self.trainings[:size]})
        if url.path.startswith(f"/{REPOSITORY}/releases/download/"):
            release, name = url.path.split("/")[-2:]
            if name in self.releases.get(release, {}):
                return _send(request, 200, "application/octet-stream", self.releases[release][name])
        return _answer(request, 404, {"message": "Not Found"})

    def _start_training(self, request: BaseHTTPRequestHandler, body: dict) -> None:
        if not self.has_workflow or not _has_token(request):
            return _answer(request, 404, {"message": "Not Found"})
        models = body["inputs"]["models"]
        if body["ref"] != "main" or models not in ("classic", "bert", "classic bert"):  # the choices of train.yml
            return _answer(request, 422, {"message": "Unexpected inputs provided"})
        self.add_training(models, "queued", None)
        request.send_response(204)  # without a body
        request.end_headers()
        return None

    def add_training(self, models: str, status: str, conclusion: str | None) -> None:
        number = len(self.trainings) + 1
        self.trainings.insert(0, {
            "id": number,
            "display_title": f"Train {models}",
            "status": status,
            "conclusion": conclusion,
            "created_at": f"2026-12-18T10:00:{number:02}Z",
            "html_url": f"{self.url}/{REPOSITORY}/actions/runs/{number}",
        })  # fmt: skip

    def _revision(self) -> str:
        return hashlib.sha1(self.registry).hexdigest()

    def _write_registry(self, request: BaseHTTPRequestHandler) -> None:
        body = json.loads(_body(request))
        if self.before_write:
            meanwhile, self.before_write = self.before_write, None
            meanwhile()
        if self.down:
            return _answer(request, 503, {})
        if request.path != CONTENTS or body["branch"] != "registry" or not _has_token(request):
            return _answer(request, 404, {"message": "Not Found"})
        with self._writing:
            if body["sha"] != self._revision():
                return _answer(request, 409, {"message": f"registry.json does not match {body['sha']}"})
            self.registry = base64.b64decode(body["content"])
            self.commits.append(body["message"])
        return _answer(request, 200, {})

    def _publish_release(self, request: BaseHTTPRequestHandler) -> None:
        tag, files = self._drafts.pop(request.path.split("/")[-1])
        assert json.loads(_body(request))["draft"] is False
        self.releases[tag] = files
        _answer(request, 200, {})

    def _post(self, request: BaseHTTPRequestHandler) -> None:
        content = _body(request)
        if self.down:
            return _answer(request, 503, {})
        url = urlsplit(request.path)
        if url.path == f"/repos/{REPOSITORY}/releases" and _has_token(request):
            number = str(len(self._drafts) + len(self.releases))
            self._drafts[number] = (json.loads(content)["tag_name"], {})
            return _answer(request, 201, {"id": int(number), "upload_url": f"{self.url}/upload/{number}{{?name,label}}"})
        if url.path == f"{WORKFLOW}/dispatches":
            return self._start_training(request, json.loads(content))
        if url.path.startswith("/upload/") and _has_token(request):
            self._drafts[url.path.split("/")[-1]][1][parse_qs(url.query)["name"][0]] = content
            return _answer(request, 201, {})
        body = parse_qs(content.decode())
        if request.path != "/login/oauth/access_token":
            return _answer(request, 404, {"message": "Not Found"})
        code = body.get("code", [""])[0]
        if body.get("client_id") != [CLIENT_ID] or body.get("client_secret") != [CLIENT_SECRET] or code not in self._codes:
            return _answer(request, 200, {"error": "bad_verification_code"})  # GitHub answers 200 here too
        self._codes.remove(code)
        token = f"token-{len(self._tokens)}"
        self._tokens[token] = self.login
        return _answer(request, 200, {"access_token": token, "token_type": "bearer"})


CONTENTS = f"/repos/{REPOSITORY}/contents/registry.json"
WORKFLOW = f"/repos/{REPOSITORY}/actions/workflows/train.yml"
CALLBACK_URL = "http://127.0.0.1:8000/api/auth/callback"  # the one registered in the OAuth app


def _body(request: BaseHTTPRequestHandler) -> bytes:
    return request.rfile.read(int(request.headers.get("Content-Length", 0)))


def _has_token(request: BaseHTTPRequestHandler) -> bool:
    return request.headers.get("Authorization") == f"Bearer {TOKEN}"


def _answer(request: BaseHTTPRequestHandler, status: int, body: dict) -> None:
    _send(request, status, "application/json", json.dumps(body).encode())


def _send(request: BaseHTTPRequestHandler, status: int, content_type: str, content: bytes) -> None:
    request.send_response(status)
    request.send_header("Content-Type", content_type)
    request.send_header("Content-Length", str(len(content)))
    request.end_headers()
    request.wfile.write(content)
