"""Starts the whole app: the FastAPI API (scripts/api.py) and the Streamlit web app (ui/app.py).

Usage: uv run scripts/app.py [--open] [--host HOST] [--port PORT] [--proxy-port PORT]
  then open http://127.0.0.1:8501
  (--open opens the web app in the default browser once both servers answer; the launchers use it)
  (--host 0.0.0.0 --port $PORT serves the web app outside the machine, the API staying private)
  (--proxy-port $PORT also starts Caddy (launcher/Caddyfile) on that port, for every address: it
   serves the web app on / and the API on /docs, /api/*, /predict. The Docker image uses it, so
   the API's documentation is public too)
  http://127.0.0.1:8501        the web app (Streamlit): test, statistics and admin pages
  http://127.0.0.1:8000/docs   the API, documented and testable (FastAPI / OpenAPI)

Stopping this script (Ctrl+C) stops both servers; if one of them stops, the other is stopped too.
"""

import argparse
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

from paths import ROOT

API_URL = "http://127.0.0.1:8000"  # api.HOST / api.PORT (not imported: api.py loads numpy and the models' code)
UI_HOST, UI_PORT = "127.0.0.1", 8501


def answers(url: str) -> bool:
    """Whether a server answers at this URL, even with an HTTP error."""
    try:
        urllib.request.urlopen(url, timeout=1).close()
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the API and the web app.")
    parser.add_argument("--open", action="store_true", help="open the web app in the default browser once started")
    parser.add_argument("--host", default=UI_HOST, help=f"address the web app listens on (default {UI_HOST})")
    parser.add_argument("--port", type=int, default=UI_PORT, help=f"port of the web app (default {UI_PORT})")
    parser.add_argument("--proxy-port", type=int, help="also serve the web app and the API together on this port (Caddy)")
    args = parser.parse_args()
    ui_url = f"http://127.0.0.1:{args.port}"  # where this script reaches the web app, whatever --host

    urls = [API_URL, ui_url]
    # Where the browser finds each server: the API needs it to come back from the GitHub sign-in, the
    # web app to link to the sign-in and to the API's documentation.
    env = {**os.environ, "TAG_UI_URL": ui_url, "TAG_PUBLIC_API_URL": API_URL}
    if args.proxy_port:
        proxy_url = f"http://127.0.0.1:{args.proxy_port}"
        urls.append(proxy_url)
        env["TAG_UI_URL"] = env["TAG_PUBLIC_API_URL"] = ""  # both on the proxy's own site
    for url in urls:
        if answers(url):
            print(f"{url} est déjà utilisé : l'app tourne peut-être déjà (fermez l'autre fenêtre).")
            return 1
    servers = [
        subprocess.Popen([sys.executable, str(ROOT / "scripts" / "api.py")], cwd=ROOT, env=env),
        subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "app.py"),
                "--server.address", args.host,
                "--server.port", str(args.port),
                "--server.headless", "true",  # no first-run e-mail prompt; the browser is opened below
                "--browser.gatherUsageStats", "false",
            ],
            cwd=ROOT,
            env=env,
        ),
    ]
    if args.proxy_port:
        servers.append(
            subprocess.Popen(
                ["caddy", "run", "--adapter", "caddyfile", "--config", str(ROOT / "launcher" / "Caddyfile")],
                cwd=ROOT,
                env={**os.environ, "PORT": str(args.proxy_port), "UI_PORT": str(args.port)},
            )
        )
    try:
        deadline = time.monotonic() + 120
        checks = [f"{API_URL}/api/models", f"{ui_url}/_stcore/health"]
        if args.proxy_port:
            checks.append(f"{proxy_url}/docs")
        while not all(answers(url) for url in checks):
            if any(server.poll() is not None for server in servers) or time.monotonic() > deadline:
                print("Le démarrage a échoué : voir les messages ci-dessus.")
                return 1
            time.sleep(0.3)
        if args.proxy_port:
            print(f"\nApp web : {proxy_url}   API : {proxy_url}/docs   Ctrl+C pour arrêter.\n", flush=True)
        else:
            print(f"\nApp web : {ui_url}   API : {API_URL}/docs   Ctrl+C pour arrêter.\n", flush=True)
        if args.open:
            webbrowser.open(ui_url)
        while all(server.poll() is None for server in servers):
            time.sleep(0.5)
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        for server in servers:
            if server.poll() is None:
                server.terminate()
        for server in servers:
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    sys.exit(main())
