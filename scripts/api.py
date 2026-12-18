"""The JSON API (FastAPI): Tag Suggestions of the present models, their trainings and downloads, their
metrics. It serves no page: the web app is the Streamlit app in ui/, which calls this API.

Usage: uv run scripts/api.py   then the API answers on http://127.0.0.1:8000
  (scripts/app.py starts it together with the Streamlit app; the launchers use that)
  /docs  every endpoint, documented and testable (FastAPI / OpenAPI)

Background jobs (training and download) live in jobs.py.
"""

import threading
from dataclasses import asdict
from functools import cache

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

import jobs
from evaluation import COVERAGE_TARGET, PRECISION_TARGET, evaluate, threshold_curve
from paths import POSTS_FILE, SAVED_MARKERS, model_presence
from predict import MODELS
from prepare_data import load_split, prepare
from suggestion import MAX_SUGGESTED_TAGS, TrainedModel

HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"

# ---------------------------------------------------------------- models

_loaded: dict[str, tuple[float, TrainedModel]] = {}  # key -> (saved model's mtime, model)
_load_lock = threading.Lock()


def loaded_model(key: str) -> TrainedModel | None:
    """The saved model, reloaded when a training or a download saved a new one.

    While a job is replacing the model files they can be briefly missing or incomplete: the
    previously loaded model keeps answering until the new one loads. Without a previous one, an
    incomplete model (files missing or empty) counts as missing: the other models still answer.
    """
    with _load_lock:
        previous = _loaded.get(key)
        if model_presence(key) != "present":
            return previous[1] if previous else None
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


def top_tags(model: TrainedModel, titles: list[str], threshold: float) -> list[list[dict]]:
    """Each Title's top-scored Tags, including those below the threshold (scored in one pass)."""
    rows = []
    for scores in model.score(titles):
        top = np.argsort(-scores, kind="stable")[:MAX_SUGGESTED_TAGS]
        rows.append(
            [{"tag": model.tag_vocabulary[i], "score": float(scores[i]), "suggested": bool(scores[i] >= threshold)} for i in top]
        )
    return rows


def suggestions(titles: list[str], threshold: float | None) -> list[dict]:
    """For each model: its name, the threshold applied (the user's, else the model's) and the
    top Tags of every Title. A model not trained or downloaded yet is flagged missing."""
    results = []
    for key in MODELS:
        model = loaded_model(key)
        if model is None:
            results.append({"key": key, "name": f"{key} model", "missing": True, "rows": []})
            continue
        applied = model.confidence_threshold if threshold is None else threshold
        results.append(
            {
                "key": key,
                "name": model.name,
                "threshold": applied,
                "model_threshold": model.confidence_threshold,
                "rows": top_tags(model, titles, applied),
            }
        )
    return results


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


MAX_BATCH_TITLES = 10_000


class PredictRequest(BaseModel):
    title: str
    # Replaces each model's own Confidence Threshold when given.
    threshold: float | None = Field(default=None, ge=0, le=1)

    model_config = {"json_schema_extra": {"examples": [{"title": "How do I parse JSON in C#?"}]}}


class BatchPredictRequest(BaseModel):
    titles: list[str] = Field(min_length=1, max_length=MAX_BATCH_TITLES)
    threshold: float | None = Field(default=None, ge=0, le=1)

    model_config = {
        "json_schema_extra": {"examples": [{"titles": ["How do I parse JSON in C#?", "pandas groupby sum"], "threshold": 0.3}]}
    }


class TagScore(BaseModel):
    tag: str
    score: float
    suggested: bool  # score >= the model's Confidence Threshold


class ModelSuggestions(BaseModel):
    key: str
    name: str
    missing: bool = False  # the model is not trained or downloaded yet
    threshold: float | None = None  # the threshold applied: the request's, else the model's
    model_threshold: float | None = None  # the model's own Confidence Threshold
    tags: list[TagScore]  # top 5 by score


class BatchModelSuggestions(BaseModel):
    key: str
    name: str
    missing: bool = False
    threshold: float | None = None
    model_threshold: float | None = None
    rows: list[list[TagScore]]  # one top 5 per Title, in the request's order


class ApiError(BaseModel):
    error: str


class JobResponse(BaseModel):
    ok: bool
    message: str


# ---------------------------------------------------------------- routes

app = FastAPI(
    title="Stack Overflow Tag Suggestion",
    description="Suggests Stack Overflow Tags for a question Title with every present model (the Classic Model by "
    "default; the BERT Model is abandoned but still supported), and trains or downloads them.",
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    details = "; ".join(f"{'.'.join(map(str, e['loc']))} : {e['msg']}" for e in error.errors())
    return JSONResponse({"error": f"Requête invalide ({details})"}, status_code=400)


# Endpoints are plain `def`, not `async def`: FastAPI runs them in a thread pool, so a slow
# prediction never blocks the progress polling.
@app.post(
    "/predict",
    response_model=list[ModelSuggestions],
    responses={400: {"model": ApiError}, 500: {"model": ApiError}},
    tags=["prediction"],
)
def predict(request: PredictRequest):
    """Top 5 Tags of each model for a question Title, with their scores. The optional `threshold`
    replaces each model's Confidence Threshold to decide which Tags are suggested."""
    title = request.title.strip()
    if not title:
        return JSONResponse({"error": "Le Title est vide"}, status_code=400)
    try:
        results = suggestions([title], request.threshold)
    except Exception as error:  # noqa: BLE001 - shown to the user
        return JSONResponse({"error": f"Erreur pendant la prédiction : {error}"}, status_code=500)
    for result in results:
        rows = result.pop("rows")
        result["tags"] = rows[0] if rows else []
    return results


@app.post(
    "/predict/batch",
    response_model=list[BatchModelSuggestions],
    responses={400: {"model": ApiError}, 500: {"model": ApiError}},
    tags=["prediction"],
)
def predict_batch(request: BatchPredictRequest):
    """Top 5 Tags of each model for a list of Titles (up to 10 000), scored in one pass per model.
    The optional `threshold` replaces each model's Confidence Threshold."""
    titles = [title.strip() for title in request.titles]
    if not any(titles):
        return JSONResponse({"error": "Tous les Titles sont vides"}, status_code=400)
    try:
        return suggestions(titles, request.threshold)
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


if __name__ == "__main__":
    print(f"API on {URL}  (docs: {URL}/docs). Stop with Ctrl+C.")
    # No access log: the training page polls /api/status every second.
    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
