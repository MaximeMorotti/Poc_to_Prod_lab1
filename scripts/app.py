"""Starts the whole app: the FastAPI API (scripts/api.py) and the Streamlit web app (ui/app.py).

Usage: uv run scripts/app.py [--open] [--host HOST] [--port PORT]   then open http://127.0.0.1:8501
  (--open opens the web app in the default browser once both servers answer; the launchers use it)
  (--host 0.0.0.0 --port $PORT serves the web app outside the machine: the Docker image uses it;
   the API always stays on 127.0.0.1, reachable only by the web app)
  http://127.0.0.1:8501        the web app (Streamlit): training, statistics and test pages
  http://127.0.0.1:8000/docs   the API, documented and testable (FastAPI / OpenAPI)

Stopping this script (Ctrl+C) stops both servers; if one of them stops, the other is stopped too.
"""

import argparse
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
    args = parser.parse_args()
    ui_url = f"http://127.0.0.1:{args.port}"  # where this script reaches the web app, whatever --host

    for url in (API_URL, ui_url):
        if answers(url):
            print(f"{url} est déjà utilisé : l'app tourne peut-être déjà (fermez l'autre fenêtre).")
            return 1
    servers = [
        subprocess.Popen([sys.executable, str(ROOT / "scripts" / "api.py")], cwd=ROOT),
        subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "app.py"),
                "--server.address", args.host,
                "--server.port", str(args.port),
                "--server.headless", "true",  # no first-run e-mail prompt; the browser is opened below
                "--browser.gatherUsageStats", "false",
            ],
            cwd=ROOT,
        ),
    ]
    try:
        # Loading the API imports torch: it can take a while on the first start.
        deadline = time.monotonic() + 120
        while not (answers(f"{API_URL}/api/status") and answers(f"{ui_url}/_stcore/health")):
            if any(server.poll() is not None for server in servers) or time.monotonic() > deadline:
                print("Le démarrage a échoué : voir les messages ci-dessus.")
                return 1
            time.sleep(0.3)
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
