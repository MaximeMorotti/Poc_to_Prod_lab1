"""The JSON API (FastAPI): Tag Suggestions of the model the Author chose, each model's results, and
the Administrators' sign-in (auth.py). It neither trains nor downloads models, and serves no page:
the web app is the Streamlit app in ui/, which calls this API.

Usage: uv run scripts/api.py   then the API answers on http://127.0.0.1:8000
  (scripts/app.py starts it together with the Streamlit app; the launchers use that)
  /docs  every endpoint, documented and testable (FastAPI / OpenAPI)
"""

from typing import Annotated, Literal

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

from auth import admin_router, auth_router
from evaluation import PRECISION_TARGETS
from model_store import ModelStore, ModelUnavailable, TooManyWaiting
from paths import MODEL_NAMES, model_presence
from rate_limit import RateLimit
from report import read_report
from suggestion import MAX_SUGGESTED_TAGS, TrainedModel

HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"

# ---------------------------------------------------------------- models

store = ModelStore()


def top_tags(model: TrainedModel, titles: list[str], threshold: float) -> list[list[dict]]:
    """Each Title's top-scored Tags, including those below the threshold (scored in one pass)."""
    rows = []
    for scores in model.score(titles):
        top = np.argsort(-scores, kind="stable")[:MAX_SUGGESTED_TAGS]
        rows.append(
            [{"tag": model.tag_vocabulary[i], "score": float(scores[i]), "suggested": bool(scores[i] >= threshold)} for i in top]
        )
    return rows


def suggestions(key: str, titles: list[str], threshold: float | None) -> dict:
    """The model's name, the threshold applied (the Author's, else the model's) and the top Tags of
    every Title; or the HTTP error that says why there are none."""
    try:
        with store.use(key) as model:
            applied = model.confidence_threshold if threshold is None else threshold
            return {
                "key": key,
                "name": model.name,
                "threshold": applied,
                "model_threshold": model.confidence_threshold,
                "rows": top_tags(model, titles, applied),
            }
    except (ModelUnavailable, TooManyWaiting) as error:
        raise HTTPException(503, str(error)) from error
    except Exception as error:  # noqa: BLE001 - shown to the user
        raise HTTPException(500, f"Erreur pendant la prédiction : {error}") from error


# ---------------------------------------------------------------- API schemas


MAX_BATCH_TITLES = 1_000  # on the free plan's 0.1 CPU, the BERT Model already takes over a minute

ModelKey = Literal["classic", "bert"]
# Stack Overflow accepts 150 characters; the margin is for CSV files, the limit for the RAM.
Title = Annotated[str, Field(max_length=1_000)]


class PredictRequest(BaseModel):
    title: Title
    model: ModelKey = "classic"
    # Replaces the model's own Confidence Threshold when given.
    threshold: float | None = Field(default=None, ge=0, le=1)

    model_config = {"json_schema_extra": {"examples": [{"title": "How do I parse JSON in C#?", "model": "classic"}]}}


class BatchPredictRequest(BaseModel):
    titles: list[Title] = Field(min_length=1, max_length=MAX_BATCH_TITLES)
    model: ModelKey = "classic"
    threshold: float | None = Field(default=None, ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "examples": [{"titles": ["How do I parse JSON in C#?", "pandas groupby sum"], "model": "bert", "threshold": 0.3}]
        }
    }


class TagScore(BaseModel):
    tag: str
    score: float
    suggested: bool  # score >= the threshold applied


class Suggestions(BaseModel):
    key: ModelKey
    name: str
    threshold: float  # the threshold applied: the request's, else the model's
    model_threshold: float  # the model's own Confidence Threshold


class TitleSuggestions(Suggestions):
    tags: list[TagScore]  # top 5 by score


class BatchSuggestions(Suggestions):
    rows: list[list[TagScore]]  # one top 5 per Title, in the request's order


class ModelSummary(BaseModel):
    """What an Author needs to choose a model. The results are None without a report."""

    name: str
    status: Literal["present", "incomplete", "absent"]  # 'incomplete' is an empty file: an interrupted copy
    loaded: bool  # in memory; otherwise the next request for it loads it first
    precision_target: float
    precision: float | None = None  # on the test split, as the Coverage
    coverage: float | None = None
    trained_at: str | None = None


class ApiError(BaseModel):
    error: str


# ---------------------------------------------------------------- routes

app = FastAPI(
    title="Stack Overflow Tag Suggestion",
    description="Suggests Stack Overflow Tags for a question Title with the model you choose (Classic Model "
    "or BERT Model). Requests for Tag Suggestions are limited per visitor.",
)
app.include_router(auth_router)
app.include_router(admin_router)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    details = "; ".join(f"{'.'.join(map(str, e['loc']))} : {e['msg']}" for e in error.errors())
    return JSONResponse({"error": f"Requête invalide ({details})"}, status_code=400)


@app.exception_handler(HTTPException)
async def refused_request(request: Request, error: HTTPException) -> JSONResponse:
    return JSONResponse({"error": error.detail}, status_code=error.status_code, headers=error.headers)


# Endpoints are plain `def`, not `async def`: FastAPI runs them in a thread pool, so a slow
# prediction never blocks the other routes. Predictions wait for their turn (model_store.py).
PREDICTION_ERRORS = {status: {"model": ApiError} for status in (400, 429, 500, 503)}


@app.post(
    "/predict",
    response_model=TitleSuggestions,
    responses=PREDICTION_ERRORS,
    dependencies=[Depends(RateLimit(per_minute=30))],
    tags=["prediction"],
)
def predict(request: PredictRequest):
    """The requested model's top 5 Tags for a question Title, with their scores (`model`: the Classic
    Model by default). The optional `threshold` replaces the model's Confidence Threshold to decide
    which Tags are suggested."""
    title = request.title.strip()
    if not title:
        raise HTTPException(400, "Le Title est vide")
    result = suggestions(request.model, [title], request.threshold)
    return {**result, "tags": result["rows"][0]}


@app.post(
    "/predict/batch",
    response_model=BatchSuggestions,
    responses=PREDICTION_ERRORS,
    dependencies=[Depends(RateLimit(per_minute=5))],
    tags=["prediction"],
)
def predict_batch(request: BatchPredictRequest):
    """The requested model's top 5 Tags for a list of Titles (up to 1 000), scored in one pass.
    The optional `threshold` replaces the model's Confidence Threshold."""
    titles = [title.strip() for title in request.titles]
    if not any(titles):
        raise HTTPException(400, "Tous les Titles sont vides")
    return suggestions(request.model, titles, request.threshold)


@app.get("/api/models", tags=["models"])
def models() -> dict[ModelKey, ModelSummary]:
    """Each model's results on the test split, its Precision Target and whether it can answer. Loads no model."""
    return {key: model_summary(key) for key in MODEL_NAMES}


def model_summary(key: str) -> ModelSummary:
    status = model_presence(key)
    report = read_report(key) if status == "present" else None
    results = {}
    if report:
        test = report["metrics"]["test"]
        results = {
            "precision": test["precision"],
            "coverage": test["coverage"],
            "trained_at": (report["training"] or {}).get("trained_at"),
        }
    return ModelSummary(
        name=MODEL_NAMES[key],
        status=status,
        loaded=store.is_loaded(key),
        precision_target=PRECISION_TARGETS[key],
        **results,
    )


@app.get("/api/stats/{key}", responses={404: {"model": ApiError}}, tags=["models"])
def model_stats(key: ModelKey) -> dict:
    """The report saved with the model: its metrics on the validation and test splits at its
    Confidence Threshold, precision and Coverage at other thresholds (validation), and its training.
    Loads no model."""
    if model_presence(key) != "present":
        raise HTTPException(404, str(ModelUnavailable(key)))
    report = read_report(key)
    if report is None:
        raise HTTPException(404, f"Pas de rapport pour le {MODEL_NAMES[key]} : `uv run scripts/report.py {key}` le crée")
    return report


if __name__ == "__main__":
    print(f"API on {URL}  (docs: {URL}/docs). Stop with Ctrl+C.")
    # No access log: it would hold the sign-in codes GitHub puts in the callback's URL.
    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
