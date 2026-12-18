"""A GitHub that runs on this machine: a real HTTP server, so the API talks to it as to the real one."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlencode, urlsplit

CLIENT_ID, CLIENT_SECRET = "test-client-id", "test-client-secret"


class FakeGitHub:
    """`login` is the account of the person who signs in; `down` makes every answer an error."""

    def __init__(self, login: str = "MaximeMorotti", port: int = 0):
        self.login = login
        self.down = False
        self._codes: set[str] = set()
        self._tokens: dict[str, str] = {}
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                fake._get(self)

            def do_POST(self):
                fake._post(self)

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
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
        if url.path == "/login/oauth/authorize":  # the person accepts at once
            query = parse_qs(url.query)
            request.send_response(302)
            answer = urlencode({"code": self.new_code(), "state": query["state"][0]})
            request.send_header("Location", f"{CALLBACK_URL}?{answer}")
            request.end_headers()
            return None
        if url.path == "/user":
            login = self._tokens.get(request.headers.get("Authorization", "").removeprefix("Bearer "))
            return _answer(request, 200, {"login": login}) if login else _answer(request, 401, {"message": "Bad credentials"})
        return _answer(request, 404, {"message": "Not Found"})

    def _post(self, request: BaseHTTPRequestHandler) -> None:
        body = parse_qs(request.rfile.read(int(request.headers.get("Content-Length", 0))).decode())
        if self.down:
            return _answer(request, 503, {})
        if request.path != "/login/oauth/access_token":
            return _answer(request, 404, {"message": "Not Found"})
        code = body.get("code", [""])[0]
        if body.get("client_id") != [CLIENT_ID] or body.get("client_secret") != [CLIENT_SECRET] or code not in self._codes:
            return _answer(request, 200, {"error": "bad_verification_code"})  # GitHub answers 200 here too
        self._codes.remove(code)
        token = f"token-{len(self._tokens)}"
        self._tokens[token] = self.login
        return _answer(request, 200, {"access_token": token, "token_type": "bearer"})


CALLBACK_URL = "http://127.0.0.1:8000/api/auth/callback"  # the one registered in the OAuth app


def _answer(request: BaseHTTPRequestHandler, status: int, body: dict) -> None:
    content = json.dumps(body).encode()
    request.send_response(status)
    request.send_header("Content-Type", "application/json")
    request.send_header("Content-Length", str(len(content)))
    request.end_headers()
    request.wfile.write(content)
