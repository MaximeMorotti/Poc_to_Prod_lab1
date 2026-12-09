"""Web app: train or download both models with live progress, see their metrics, then compare
their Tag Suggestions.

Usage: uv run scripts/app.py [--open]   then open http://127.0.0.1:8000
  (--open opens it in the default browser once the server answers; the launchers use it)
  /       training page: hardware scan (GPU or CPU), train or download each model, live progress
  /stats  statistics page: each model's metrics on validation and test, training history
  /test   test page: type a Title, see the Tag Suggestions of both models side by side
  /docs  the API, documented and testable (FastAPI / OpenAPI)

The pages are static files in web/; they call the JSON API below. Background jobs (training and
download) live in jobs.py.
"""

import argparse
import threading
import time
import urllib.request
import webbrowser
from dataclasses import asdict
from functools import cache

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import jobs
from evaluation import COVERAGE_TARGET, PRECISION_TARGET, evaluate, threshold_curve
from paths import POSTS_FILE, ROOT, SAVED_MARKERS
from predict import MODELS
from prepare_data import load_split, prepare
from suggestion import MAX_SUGGESTED_TAGS, TrainedModel

WEB_DIR = ROOT / "web"
HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"

# ---------------------------------------------------------------- models

_loaded: dict[str, tuple[float, TrainedModel]] = {}  # key -> (saved model's mtime, model)
_load_lock = threading.Lock()


def loaded_model(key: str) -> TrainedModel | None:
    """The saved model, reloaded when a training or a download saved a new one.

    While a job is replacing the model files they can be briefly missing or incomplete: the
    previously loaded model keeps answering until the new one loads.
    """
    with _load_lock:
        previous = _loaded.get(key)
        try:
            mtime = SAVED_MARKERS[key].stat().st_mtime
        except FileNotFoundError:
            return previous[1] if previous else None
        if previous and previous[0] == mtime:
            return previous[1]
        try:
            _loaded[key] = (mtime, MODELS[key]())
        except Exception:
            if previous:
                return previous[1]
            raise
        return _loaded[key][1]


def top_tags(model: TrainedModel, title: str) -> list[dict]:
    """The model's top-scored Tags, including those below its Confidence Threshold."""
    scores = model.score([title])[0]
    top = np.argsort(-scores, kind="stable")[:MAX_SUGGESTED_TAGS]
    return [
        {"tag": model.tag_vocabulary[i], "score": float(scores[i]), "suggested": bool(scores[i] >= model.confidence_threshold)}
        for i in top
    ]


_statistics: dict[str, tuple[TrainedModel, dict]] = {}  # key -> (model measured, its statistics)
_statistics_lock = threading.Lock()


def statistics(key: str) -> dict | None:
    """The model's metrics on validation and test, its threshold curve and its training report.

    Measured once per saved model: a new training or download measures the new one.
    """
    model = loaded_model(key)
    if model is None:
        return None
    with _statistics_lock:
        if key in _statistics and _statistics[key][0] is model:
            return _statistics[key][1]
        if not POSTS_FILE.exists():  # downloaded models: the split was never prepared
            prepare()
        splits = {}
        for split in ("validation", "test"):
            titles, true_tags = load_split(split)
            scores = model.score(titles)
            splits[split] = asdict(evaluate(scores, true_tags, model.tag_vocabulary, model.confidence_threshold))
            if split == "validation":
                curve = threshold_curve(scores, true_tags, model.tag_vocabulary)
        result = {
            "name": model.name,
            "threshold": model.confidence_threshold,
            "tags": len(model.tag_vocabulary),
            "targets": {"precision": PRECISION_TARGET, "coverage": COVERAGE_TARGET},
            "metrics": splits,
            "threshold_curve": curve,
            "training": model.training_report,
        }
        _statistics[key] = (model, result)
        return result


@cache
def hardware() -> dict:
    from hardware_scan import DEDICATED_GPUS, scan_hardware  # imports torch: only when asked

    profile = scan_hardware()
    return {
        "device": profile.device,
        "gpu": profile.device != "cpu",
        "device_name": profile.device_name,
        "memory": f"{profile.memory_gib:.1f} GiB {'GPU memory' if profile.device in DEDICATED_GPUS else 'RAM'}",
        "bert_variant": profile.bert_variant,
        "batch_size": profile.batch_size,
        "cpu_threads": profile.cpu_threads,
        "mixed_precision": profile.mixed_precision or "off",
    }


# ---------------------------------------------------------------- API schemas


class PredictRequest(BaseModel):
    title: str

    model_config = {"json_schema_extra": {"examples": [{"title": "How do I parse JSON in C#?"}]}}


class TagScore(BaseModel):
    tag: str
    score: float
    suggested: bool  # score >= the model's Confidence Threshold


class ModelSuggestions(BaseModel):
    name: str
    missing: bool = False  # the model is not trained or downloaded yet
    threshold: float | None = None
    tags: list[TagScore]  # top 5 by score


class ApiError(BaseModel):
    error: str


class JobResponse(BaseModel):
    ok: bool
    message: str


# ---------------------------------------------------------------- routes

app = FastAPI(
    title="Stack Overflow Tag Suggestion",
    description="Suggests Stack Overflow Tags for a question Title with two models (Classic and BERT), "
    "and trains or downloads them.",
)
app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    details = "; ".join(f"{'.'.join(map(str, e['loc']))} : {e['msg']}" for e in error.errors())
    return JSONResponse({"error": f"Requête invalide ({details})"}, status_code=400)


@app.get("/", include_in_schema=False)
def train_page() -> FileResponse:
    return FileResponse(WEB_DIR / "train.html")


@app.get("/stats", include_in_schema=False)
def stats_page() -> FileResponse:
    return FileResponse(WEB_DIR / "stats.html")


@app.get("/test", include_in_schema=False)
def test_page() -> FileResponse:
    return FileResponse(WEB_DIR / "test.html")


# Endpoints are plain `def`, not `async def`: FastAPI runs them in a thread pool, so a slow
# prediction never blocks the progress polling.
@app.post(
    "/predict",
    response_model=list[ModelSuggestions],
    responses={400: {"model": ApiError}, 500: {"model": ApiError}},
    tags=["prediction"],
)
def predict(request: PredictRequest):
    """Top 5 Tags of each model for a question Title, with their scores."""
    title = request.title.strip()
    if not title:
        return JSONResponse({"error": "Le Title est vide"}, status_code=400)
    try:
        results = []
        for key in MODELS:
            model = loaded_model(key)
            if model is None:
                results.append({"name": f"{key} model", "missing": True, "tags": []})
            else:
                results.append({"name": model.name, "threshold": model.confidence_threshold, "tags": top_tags(model, title)})
        return results
    except Exception as error:  # noqa: BLE001 - shown to the user
        return JSONResponse({"error": f"Erreur pendant la prédiction : {error}"}, status_code=500)


@app.post("/api/train/{key}", response_model=JobResponse, tags=["models"])
def train(key: jobs.ModelKey):
    """Start training a model in the background; follow it with /api/status."""
    ok, message = jobs.start(key, "train")
    return {"ok": ok, "message": message}


@app.post("/api/download/{key}", response_model=JobResponse, tags=["models"])
def download(key: jobs.ModelKey):
    """Download a trained model from the GitHub release in the background; follow it with /api/status."""
    ok, message = jobs.start(key, "download")
    return {"ok": ok, "message": message}


@app.get("/api/status", tags=["models"])
def status() -> dict:
    """Status, progress and last log lines of each model's training or download."""
    return jobs.snapshot()


@app.get("/api/stats/{key}", responses={404: {"model": ApiError}, 500: {"model": ApiError}}, tags=["models"])
def model_stats(key: jobs.ModelKey):
    """A model's metrics on the validation and test splits at its Confidence Threshold, precision and
    Coverage at other thresholds (validation), and what its training recorded."""
    try:
        result = statistics(key)
    except Exception as error:  # noqa: BLE001 - shown to the user
        return JSONResponse({"error": f"Erreur pendant le calcul des statistiques : {error}"}, status_code=500)
    if result is None:
        return JSONResponse({"error": "Modèle pas encore entraîné ni téléchargé"}, status_code=404)
    return result


@app.get("/api/scan", tags=["models"])
def hardware_scan() -> dict:
    """The hardware the BERT Model trains on (GPU or CPU) and the settings chosen for it."""
    return hardware()


def open_browser_when_ready(timeout: float = 60.0) -> None:
    """Open the app in the default browser as soon as the server answers."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(f"{URL}/api/status", timeout=1).close()
        except OSError:
            time.sleep(0.3)
        else:
            webbrowser.open(URL)
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the web app.")
    parser.add_argument("--open", action="store_true", help="open the app in the default browser once started")
    if parser.parse_args().open:
        threading.Thread(target=open_browser_when_ready, daemon=True).start()
    print(f"Open {URL}  (API docs: {URL}/docs). Stop with Ctrl+C.")
    # No access log: the training page polls /api/status every second.
    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
