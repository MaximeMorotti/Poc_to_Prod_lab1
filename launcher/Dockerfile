# The whole app (FastAPI API + Streamlit web app) in one image, for Render or any Docker host.
#
# Build from the repository root (the build context must be the root, not launcher/):
#   docker build -f launcher/Dockerfile -t tag-suggestion .
#   docker run -p 8501:8501 tag-suggestion          then open http://127.0.0.1:8501
#
# The Published Versions are downloaded at build time, so the app can start even when GitHub does not
# answer (Render's disk is wiped at every restart). At start it reads the registry again and downloads
# what was published since: publishing needs no new image. torch is not installed: the BERT
# Model runs on NumPy (scripts/light_bert.py).
#
# Render: New > Web Service > this repository, Language "Docker", Dockerfile Path
# "./launcher/Dockerfile", Docker Build Context Directory ".". Render sets PORT; a reverse proxy
# (Caddy, launcher/Caddyfile) listens on it and serves the web app on / and the API on /docs,
# /api/* and /predict. Behind it the API runs on 127.0.0.1:8000 and the web app on 127.0.0.1:8502.
# The Administrators' sign-in and the publications need environment variables: README.md lists them.

FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /usr/local/bin/uv
COPY --from=caddy:2 /usr/bin/caddy /usr/local/bin/caddy

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PORT=8501

WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-cache

COPY scripts/ scripts/
COPY ui/ ui/
COPY .streamlit/ .streamlit/
COPY launcher/Caddyfile launcher/

# The GitHub repository that holds the registry and the Model Versions (scripts/registry.py).
ENV MODEL_REGISTRY=MaximeMorotti/Poc_to_Prod_lab1
RUN .venv/bin/python scripts/download.py classic bert

ENV PATH="/app/.venv/bin:$PATH"
# NumPy would start one thread per core of the host, not of the container: on a 1-CPU limit they
# fight for it and /predict takes 396 ms instead of 31 ms.
ENV OPENBLAS_NUM_THREADS=1
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/_stcore/health', timeout=4)"

# Through sh so that $PORT is expanded; exec so that the app receives Docker's stop signal.
CMD ["sh", "-c", "exec python scripts/app.py --port 8502 --proxy-port \"$PORT\""]
