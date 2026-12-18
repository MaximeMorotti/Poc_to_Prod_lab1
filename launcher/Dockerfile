# The whole app (FastAPI API + Streamlit web app) in one image, for Render or any Docker host.
#
# Build from the repository root (the build context must be the root, not launcher/):
#   docker build -f launcher/Dockerfile -t tag-suggestion .
#   docker run -p 8501:8501 tag-suggestion          then open http://127.0.0.1:8501
#
# The trained models are downloaded from the GitHub release at build time, so the app answers as
# soon as it starts (Render's disk is wiped at every restart). By default only the Classic Model is
# deployed: about 320 MB of RAM after a prediction, 450 MB once the training page's hardware scan
# has imported torch, which fits the 512 MB of Render's free plan.
# The BERT Model is abandoned in its current state (README, "The BERT Model is abandoned"). MODELS
# can still add it, for about 530 MB of RAM (a 1 GB+ plan):
#   docker build --build-arg MODELS="classic bert" ...
#
# Render: New > Web Service > this repository, Language "Docker", Dockerfile Path
# "./launcher/Dockerfile", Docker Build Context Directory ".". Render sets PORT; a reverse proxy
# (Caddy, launcher/Caddyfile) listens on it and serves the web app on / and the API on /docs,
# /api/* and /predict. Behind it the API runs on 127.0.0.1:8000 and the web app on 127.0.0.1:8502.

FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /usr/local/bin/uv
COPY --from=caddy:2 /usr/bin/caddy /usr/local/bin/caddy

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    PORT=8501

WORKDIR /app

# Dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-cache

COPY scripts/ scripts/
COPY ui/ ui/
COPY .streamlit/ .streamlit/
COPY launcher/Caddyfile launcher/
# The raw dataset scripts/paths.py chooses (DATASET = "new"). If it changes, copy the files it
# names here and in .dockerignore, or training from the web app fails.
COPY data/stackoverflow_questions.csv data/

ARG MODELS="classic"
RUN .venv/bin/python scripts/jobs.py download ${MODELS}

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/_stcore/health', timeout=4)"

# Through sh so that $PORT is expanded; exec so that the app receives Docker's stop signal.
CMD ["sh", "-c", "exec python scripts/app.py --port 8502 --proxy-port \"$PORT\""]
