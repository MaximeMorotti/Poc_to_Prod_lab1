"""The JSON API (FastAPI): Tag Suggestions of the model the Author chose, each model's results and
file, and for the Administrators the sign-in (auth.py), the publication of Model Versions and the
trainings' frequency (published.py), and the trainings (trainings.py), which GitHub runs: the API
never trains. It serves no page: the web app is the Streamlit app in ui/, which calls this API.

Usage: uv run scripts/api.py   then the API answers on http://127.0.0.1:8000
  (scripts/app.py starts it together with the Streamlit app; the launchers use that)
  /docs  every endpoint, documented and testable (FastAPI / OpenAPI)
"""

import threading
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

import numpy as np
import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException

import github
import registry as registries
import trainings
from auth import admin_router, auth_router
from evaluation import PRECISION_TARGETS
from model_store import ModelUnavailable, TooManyWaiting
from paths import MODEL_NAMES
from published import FIRST_SYNC_SECONDS, PublishedModels, VersionUnusable
from rate_limit import RateLimit
from registry import NO_REGISTRY, ChangeRefused, Frequency, ModelVersion, RegistryError, SplitMetrics, UnknownVersion
from suggestion import MAX_SUGGESTED_TAGS, TrainedModel
from trainings import Training, TrainingError

HOST, PORT = "127.0.0.1", 8000
URL = f"http://{HOST}:{PORT}"

# ---------------------------------------------------------------- models

published = PublishedModels()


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
        with published.store.use(key) as model:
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
    version: str | None  # the Published Version's id; None for a model trained on this machine
    status: Literal["present", "incomplete", "absent"]  # 'incomplete' is an empty file: an interrupted copy
    loaded: bool  # in memory; otherwise the next request for it loads it first
    precision_target: float
    precision: float | None = None  # on the test split, as the Coverage
    coverage: float | None = None
    trained_at: str | None = None


class ApiError(BaseModel):
    error: str


class VersionSummary(BaseModel):
    id: str
    trained_at: str
    threshold: float
    metrics: dict[Literal["validation", "test"], SplitMetrics]
    url: str  # its release: results, settings and history of the training, files
    below_target: bool  # publishing it needs an explicit confirmation


class ModelVersions(BaseModel):
    """One model's versions, as the registry tells them."""

    name: str
    precision_target: float
    published: VersionSummary | None
    previous: VersionSummary | None
    candidates: list[VersionSummary]  # every version but the published one, the most recent first
    serving: str | None  # the version that answers now: the published one, unless `problem` says why not
    problem: str | None


class TrainingSchedule(BaseModel):
    frequency: Frequency
    next_training: date | None  # UTC


class RegistryState(BaseModel):
    problem: str | None  # the registry could not be read again: this is its last known state
    models: dict[ModelKey, ModelVersions]
    schedule: TrainingSchedule


class PublishRequest(BaseModel):
    version: str
    confirm_below_target: bool = False  # required for a version below its Precision Target


class RollbackRequest(BaseModel):
    version: str  # the previous version, as the caller saw it: refused if it changed since


class TrainRequest(BaseModel):
    models: list[ModelKey] = Field(min_length=1)


class ScheduleRequest(BaseModel):
    frequency: Frequency


# ---------------------------------------------------------------- routes


@asynccontextmanager
async def follow_registry(app: FastAPI):
    """Read the registry at start, so that the first answers already come from the right versions,
    then regularly."""
    ready, stop = threading.Event(), threading.Event()
    threading.Thread(target=published.run, args=(ready, stop), daemon=True).start()
    ready.wait(FIRST_SYNC_SECONDS)
    yield
    stop.set()


app = FastAPI(
    lifespan=follow_registry,
    title="Stack Overflow Tag Suggestion",
    description="Suggests Stack Overflow Tags for a question Title with the model you choose (Classic Model "
    "or BERT Model). Requests for Tag Suggestions are limited per visitor.",
)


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
    version, status, report = published.served(key)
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
        version=version.id if version else None,
        status=status,
        loaded=published.store.is_loaded(key),
        precision_target=PRECISION_TARGETS[key],
        **results,
    )


@app.get("/api/stats/{key}", responses={404: {"model": ApiError}}, tags=["models"])
def model_stats(key: ModelKey) -> dict:
    """The report saved with the model: its metrics on the validation and test splits at its
    Confidence Threshold, precision and Coverage at other thresholds (validation), and its training.
    Loads no model."""
    _, status, report = published.served(key)
    if status != "present":
        raise HTTPException(404, str(ModelUnavailable(key)))
    if report is None:
        raise HTTPException(404, f"Pas de rapport pour le {MODEL_NAMES[key]} : `uv run scripts/report.py {key}` le crée")
    return report


@app.get(
    "/api/models/{key}/download",
    response_class=FileResponse,
    responses={429: {"model": ApiError}, 503: {"model": ApiError}},
    dependencies=[Depends(RateLimit(per_minute=5))],
    tags=["models"],
)
def download_model(key: ModelKey) -> FileResponse:
    """The file of the model's Published Version, to use it on another machine with this project's code."""
    try:
        path, name = published.to_download(key)
    except ModelUnavailable as error:
        raise HTTPException(503, str(error)) from error
    return FileResponse(path, filename=name)


# ---------------------------------------------------------------- admin routes


def version_summary(version: ModelVersion | None) -> VersionSummary | None:
    if version is None:
        return None
    return VersionSummary(
        id=version.id,
        trained_at=version.trained_at,
        threshold=version.threshold,
        metrics=version.metrics,
        url=github.release_url(registries.repository(), version.id),
        below_target=version.below_target,
    )


def registry_state() -> RegistryState:
    registry = published.registry
    if registry is None:
        raise HTTPException(503, published.registry_problem or NO_REGISTRY)
    models = {}
    for key in MODEL_NAMES:
        serving = published.version_of(key)
        models[key] = ModelVersions(
            name=MODEL_NAMES[key],
            precision_target=PRECISION_TARGETS[key],
            published=version_summary(registry.published(key)),
            previous=version_summary(registry.previous(key)),
            candidates=[version_summary(v) for v in registry.candidates(key)],
            serving=serving.id if serving else None,
            problem=published.version_problems.get(key),
        )
    schedule = TrainingSchedule(frequency=registry.schedule.frequency, next_training=registry.schedule.next_training)
    return RegistryState(problem=published.registry_problem, models=models, schedule=schedule)


def apply_change(change, *args) -> RegistryState:
    """Make the change and answer with the new state, or with the HTTP error that says why not."""
    try:
        change(*args)
    except UnknownVersion as error:
        raise HTTPException(404, str(error)) from error
    except ChangeRefused as error:
        raise HTTPException(409, str(error)) from error
    except VersionUnusable as error:
        raise HTTPException(502, str(error)) from error
    except RegistryError as error:
        raise HTTPException(503, str(error)) from error
    return registry_state()


CHANGE_ERRORS = {status: {"model": ApiError} for status in (404, 409, 502, 503)}


@admin_router.get("/registry", responses={503: {"model": ApiError}})
def read_registry() -> RegistryState:
    """Every Model Version and the trainings' frequency, read again from GitHub; the last known state if GitHub does not answer."""
    published.sync()
    return registry_state()


@admin_router.post("/publish", responses=CHANGE_ERRORS)
def publish(request: PublishRequest) -> RegistryState:
    """Make a Candidate the Published Version of its model. Authors get it at once. A version below
    its Precision Target is refused without `confirm_below_target`."""
    return apply_change(published.publish, request.version, request.confirm_below_target)


@admin_router.post("/rollback", responses=CHANGE_ERRORS)
def rollback(request: RollbackRequest) -> RegistryState:
    """Publish the previous version of a model again."""
    return apply_change(published.roll_back, request.version)


@admin_router.get("/trainings", responses={503: {"model": ApiError}})
def recent_trainings() -> list[Training]:
    """The last trainings, the most recent first, each with a link to its run on GitHub."""
    try:
        return trainings.recent()
    except TrainingError as error:
        raise HTTPException(503, str(error)) from error


@admin_router.post("/trainings", status_code=202, responses={503: {"model": ApiError}})
def start_training(request: TrainRequest) -> None:
    """Train one model or both on GitHub Actions. Each result becomes a Candidate: nothing is published.
    The training appears in the list a few seconds later."""
    try:
        trainings.start(request.models)
    except TrainingError as error:
        raise HTTPException(503, str(error)) from error


@admin_router.put("/schedule", responses={503: {"model": ApiError}})
def choose_frequency(request: ScheduleRequest) -> RegistryState:
    """Train both models every week, every month, or only on request. The first training comes one
    period after the choice, and each result becomes a Candidate: nothing is published."""
    return apply_change(published.set_frequency, request.frequency)


app.include_router(auth_router)
app.include_router(admin_router)


if __name__ == "__main__":
    print(f"API on {URL}  (docs: {URL}/docs). Stop with Ctrl+C.")
    # No access log: it would hold the sign-in codes GitHub puts in the callback's URL.
    uvicorn.run(app, host=HOST, port=PORT, access_log=False)
