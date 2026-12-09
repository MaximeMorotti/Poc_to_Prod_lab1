#!/usr/bin/env sh
# Starts the API (FastAPI) and the web app (Streamlit), and opens the web app in the default browser (macOS / Linux): ./launcher/launcher.sh
# Extra arguments go to "uv run": ./launcher/launcher.sh --no-sync keeps a CUDA build of torch.
set -e
cd "$(dirname "$0")/.."

if ! command -v uv >/dev/null 2>&1; then
    export PATH="$HOME/.local/bin:$PATH"
    if ! command -v uv >/dev/null 2>&1; then
        echo "uv n'est pas installé. Installation..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
fi

echo "Démarrage de l'app web : le navigateur s'ouvrira sur http://127.0.0.1:8501"
echo "(premier lancement : installation des dépendances, quelques minutes). Ctrl+C pour arrêter."
exec uv run "$@" scripts/app.py --open
