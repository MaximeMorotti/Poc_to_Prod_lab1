"""Web app: train or download both models with live progress, then compare their Tag Suggestions.

Usage: uv run app.py   then open http://127.0.0.1:8000
  /      training page: hardware scan (GPU or CPU), train or download each model, live progress
  /test  test page: type a Title, see the Tag Suggestions of both models side by side
  /docs  the API, documented and testable (FastAPI / OpenAPI)

The pages are static files in web/; they call the JSON API below. Background jobs (training and
download) live in jobs.py.
"""

import threading
from functools import cache

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import jobs
from paths import ROOT, SAVED_MARKERS
from predict import MODELS
from suggestion import MAX_SUGGESTED_TAGS, TrainedModel

WEB_DIR = ROOT / "web"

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


@app.get("/api/scan", tags=["models"])
def hardware_scan() -> dict:
    """The hardware the BERT Model trains on (GPU or CPU) and the settings chosen for it."""
    return hardware()


if __name__ == "__main__":
    print("Open http://127.0.0.1:8000  (API docs: http://127.0.0.1:8000/docs)")
    # No access log: the training page polls /api/status every second.
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)
