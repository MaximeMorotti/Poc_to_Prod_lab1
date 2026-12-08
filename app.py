"""Web app: train both models with live progress, then compare their Tag Suggestions.

Usage: uv run app.py   then open http://127.0.0.1:8000
  /      training page: hardware scan (GPU or CPU), one button per model, live progress
  /test  test page: type a Title, see the Tag Suggestions of both models side by side
  /docs  the API, documented and testable (FastAPI / OpenAPI)
"""

import os
import re
import subprocess
import sys
import threading
from pathlib import Path
from typing import Literal

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from predict import MODELS
from suggestion import MAX_SUGGESTED_TAGS

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
# File whose modification time changes each time a model is saved: used to reload it after training.
MODEL_FILES = {
    "classic": ROOT / "models" / "classic_model.joblib",
    "bert": ROOT / "models" / "bert_model" / "tag_suggestion.json",
}
TRAIN_SCRIPTS = {"classic": "train_classic.py", "bert": "train_bert.py"}

# ---------------------------------------------------------------- training jobs

BERT_PROGRESS = re.compile(r"Progress: epoch (\d+)/(\d+), batch (\d+)/(\d+)")
# The Classic Model prints no per-batch progress: milestones of its output instead.
CLASSIC_MILESTONES = [("Training the Classic Model", 0.10), ("Confidence Threshold", 0.90), ("Saved", 1.0)]

jobs: dict[str, dict] = {
    key: {"status": "idle", "progress": 0.0, "step": "", "log": []} for key in TRAIN_SCRIPTS
}
jobs_lock = threading.Lock()


def progress_from_line(key: str, line: str) -> tuple[float, str] | None:
    if key == "bert":
        match = BERT_PROGRESS.search(line)
        if match:
            epoch, epochs, batch, batches = map(int, match.groups())
            return ((epoch - 1) * batches + batch) / (epochs * batches), f"Epoch {epoch}/{epochs} - batch {batch}/{batches}"
    else:
        for marker, progress in CLASSIC_MILESTONES:
            if line.startswith(marker):
                return progress, line
    return None


def run_script(key: str, script: str) -> int:
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    process = subprocess.Popen(
        [sys.executable, script], cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    for raw in process.stdout:
        for line in raw.replace("\r", "\n").splitlines():
            line = line.rstrip()
            if not line:
                continue
            with jobs_lock:
                job = jobs[key]
                found = progress_from_line(key, line)
                if found:
                    job["progress"], job["step"] = found
                if not line.startswith("Progress:"):
                    job["log"] = (job["log"] + [line])[-200:]
    return process.wait()


def train_job(key: str) -> None:
    try:
        if not (DATA_DIR / "posts.csv").exists() or not (DATA_DIR / "tag_vocabulary.json").exists():
            with jobs_lock:
                jobs[key]["step"] = "Preparing the data..."
            if run_script(key, "prepare_data.py") != 0:
                raise RuntimeError("prepare_data.py failed")
        with jobs_lock:
            jobs[key]["step"] = "Starting..."
        code = run_script(key, TRAIN_SCRIPTS[key])
        with jobs_lock:
            jobs[key]["status"] = "done" if code == 0 else "error"
            if code == 0:
                jobs[key]["progress"], jobs[key]["step"] = 1.0, "Done"
            else:
                jobs[key]["step"] = f"Failed (exit code {code})"
    except Exception as error:  # noqa: BLE001 - shown to the user
        with jobs_lock:
            jobs[key]["status"], jobs[key]["step"] = "error", str(error)


def start_training(key: str) -> tuple[bool, str]:
    with jobs_lock:
        if any(job["status"] == "running" for job in jobs.values()):
            return False, "A training is already running"
        jobs[key] = {"status": "running", "progress": 0.0, "step": "Starting...", "log": []}
    threading.Thread(target=train_job, args=(key,), daemon=True).start()
    return True, "started"


def status() -> dict:
    with jobs_lock:
        return {
            key: {**job, "log": job["log"][-15:], "trained": MODEL_FILES[key].exists()}
            for key, job in jobs.items()
        }


_scan_cache: dict | None = None


def hardware() -> dict:
    global _scan_cache
    if _scan_cache is None:
        from hardware_scan import DEDICATED_GPUS, scan_hardware

        profile = scan_hardware()
        _scan_cache = {
            "device": profile.device,
            "gpu": profile.device != "cpu",
            "device_name": profile.device_name,
            "memory": f"{profile.memory_gib:.1f} GiB {'GPU memory' if profile.device in DEDICATED_GPUS else 'RAM'}",
            "bert_variant": profile.bert_variant,
            "batch_size": profile.batch_size,
            "cpu_threads": profile.cpu_threads,
            "mixed_precision": profile.mixed_precision or "off",
        }
    return _scan_cache


# ---------------------------------------------------------------- prediction

_loaded: dict[str, tuple[float, object]] = {}  # key -> (model file mtime, TrainedModel)
_load_lock = threading.Lock()


def loaded_model(key: str):
    """The trained model, reloaded when its files changed (after a new training).

    While a training is replacing the model files they can be briefly missing or incomplete: the
    previously loaded model keeps answering until the new one loads.
    """
    with _load_lock:
        previous = _loaded.get(key)
        file = MODEL_FILES[key]
        try:
            mtime = file.stat().st_mtime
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


def compare(title: str) -> list[dict]:
    results = []
    for key in MODELS:
        model = loaded_model(key)
        if model is None:
            results.append({"name": f"{key} model", "missing": True, "tags": []})
            continue
        scores = model.score([title])[0]
        top = np.argsort(-scores, kind="stable")[:MAX_SUGGESTED_TAGS]
        results.append({
            "name": model.name,
            "threshold": model.confidence_threshold,
            "tags": [
                {
                    "tag": model.tag_vocabulary[i],
                    "score": float(scores[i]),
                    "suggested": bool(scores[i] >= model.confidence_threshold),
                }
                for i in top
            ],
        })
    return results


# ---------------------------------------------------------------- pages

STYLE = """<style>
 body{font-family:system-ui,sans-serif;max-width:960px;margin:32px auto;padding:0 16px;color:#222}
 h1{font-size:1.4rem} h2{font-size:1.1rem;margin:0 0 8px}
 nav a{margin-right:14px;color:#39739d;text-decoration:none;font-weight:600} nav a.on{color:#f48024}
 input{width:100%;padding:10px;font-size:1rem;box-sizing:border-box}
 button,.btn{display:inline-block;margin-top:8px;padding:8px 18px;font-size:1rem;cursor:pointer;background:#f48024;color:#fff;border:0;border-radius:4px;text-decoration:none}
 button:disabled{background:#bbb;cursor:not-allowed} .btn.blue{background:#0a95ff}
 table{width:100%;border-collapse:collapse;margin-top:20px} th,td{border:1px solid #ddd;padding:8px;vertical-align:top}
 th{background:#f6f6f6;text-align:left} .tag{display:inline-block;padding:2px 8px;border-radius:4px;background:#e1ecf4;color:#39739d;margin:2px 0}
 .off{opacity:.45} .bar{height:6px;background:#f48024;border-radius:3px} small{color:#777}
 .card{border:1px solid #ddd;border-radius:8px;padding:16px;margin:16px 0}
 .grid{display:grid;grid-template-columns:1fr 1fr;gap:16px} .grid .card{margin:0}
 .badge{display:inline-block;padding:4px 10px;border-radius:12px;font-weight:700;color:#fff}
 .gpu{background:#2e7d32} .cpu{background:#9e6a00}
 .track{height:14px;background:#eee;border-radius:7px;overflow:hidden;margin:10px 0 4px}
 .fill{height:100%;background:#f48024;width:0;transition:width .4s}
 .fill.indet{width:30%!important;animation:slide 1.2s infinite linear}
 @keyframes slide{from{margin-left:-30%}to{margin-left:100%}}
 pre{background:#1e1e1e;color:#ddd;padding:8px;border-radius:4px;font-size:.75rem;height:150px;overflow:auto;white-space:pre-wrap}
 dl{display:grid;grid-template-columns:max-content 1fr;gap:4px 16px;margin:12px 0 0} dt{color:#777}
</style>"""


def nav(active: str) -> str:
    on = lambda name: ' class="on"' if name == active else ""  # noqa: E731
    return f'<nav><a href="/"{on("train")}>1. Entraînement</a><a href="/test"{on("test")}>2. Test des modèles</a></nav>'


TRAIN_PAGE = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Entraînement</title>{STYLE}</head><body>
{nav("train")}
<h1>Entraînement des modèles</h1>
<div class="card"><h2>Scan matériel</h2><div id="scan">Scan en cours...</div></div>
<div class="grid">
 <div class="card" id="card-classic"><h2>Classic Model <small>TF-IDF + régression logistique</small></h2>
  <button onclick="train('classic')">Lancer l'entraînement</button>
  <div class="track"><div class="fill"></div></div><div class="step"><small>-</small></div><pre></pre>
  <a class="btn blue test" href="/test" hidden>Tester les modèles &rarr;</a></div>
 <div class="card" id="card-bert"><h2>BERT Model <small>encodeur fine-tuné</small></h2>
  <button onclick="train('bert')">Lancer l'entraînement</button>
  <div class="track"><div class="fill"></div></div><div class="step"><small>-</small></div><pre></pre>
  <a class="btn blue test" href="/test" hidden>Tester les modèles &rarr;</a></div>
</div>
<script>
const esc = s => String(s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
fetch('/api/scan').then(r => r.json()).then(h => {{
  const warn = h.gpu ? '' : '<p><small>Pas de GPU détecté : le BERT Model s\\'entraînera sur CPU (beaucoup plus long). Le Classic Model est rapide dans tous les cas.</small></p>';
  document.getElementById('scan').innerHTML = `<span class="badge ${{h.gpu ? 'gpu' : 'cpu'}}">${{h.gpu ? 'GPU' : 'CPU'}} - ${{esc(h.device)}}</span>
   <dl><dt>Appareil</dt><dd>${{esc(h.device_name)}}</dd><dt>Mémoire</dt><dd>${{esc(h.memory)}}</dd>
   <dt>Variante BERT</dt><dd>${{esc(h.bert_variant)}}</dd><dt>Batch size</dt><dd>${{h.batch_size}}</dd>
   <dt>Threads CPU</dt><dd>${{h.cpu_threads}}</dd><dt>Mixed precision</dt><dd>${{esc(h.mixed_precision)}}</dd></dl>${{warn}}`;
}});
async function train(key) {{
  const r = await (await fetch('/api/train/' + key, {{method: 'POST'}})).json();
  if (!r.ok) alert(r.message);
  refresh();
}}
async function refresh() {{
  const s = await (await fetch('/api/status')).json();
  const running = Object.values(s).some(j => j.status === 'running');
  for (const [key, j] of Object.entries(s)) {{
    const card = document.getElementById('card-' + key);
    const fill = card.querySelector('.fill');
    fill.style.width = (j.progress * 100).toFixed(1) + '%';
    fill.classList.toggle('indet', j.status === 'running' && key === 'classic' && j.progress < 0.9);
    const pct = j.status === 'idle' ? '' : ` - ${{(j.progress * 100).toFixed(0)}}%`;
    const label = {{idle: j.trained ? 'Modèle déjà entraîné' : 'Pas encore entraîné', running: 'En cours', done: 'Terminé', error: 'Erreur'}}[j.status];
    card.querySelector('.step').innerHTML = `<small><b>${{label}}</b>${{pct}} ${{j.step ? '- ' + esc(j.step) : ''}}</small>`;
    const pre = card.querySelector('pre'); pre.textContent = j.log.join('\\n'); pre.scrollTop = pre.scrollHeight;
    card.querySelector('button').disabled = running;
    card.querySelector('.test').hidden = !(j.trained && j.status !== 'running');
  }}
}}
refresh(); setInterval(refresh, 1000);
</script></body></html>"""

TEST_PAGE = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Tag Suggestion</title>{STYLE}</head><body>
{nav("test")}
<h1>Stack Overflow Tag Suggestion &mdash; Classic vs BERT</h1>
<form id="f"><input id="q" placeholder="Title de la question, ex : How do I parse JSON in C#?" autofocus>
<button>Suggérer les tags</button></form>
<div id="out"></div>
<p><small>Les tags grisés sont dans le top 5 mais sous le Confidence Threshold du modèle (non suggérés).</small></p>
<script>
const esc = s => String(s).replace(/[&<>"]/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}}[c]));
document.getElementById('f').onsubmit = async e => {{
  e.preventDefault();
  const title = document.getElementById('q').value.trim(); if (!title) return;
  const out = document.getElementById('out'); out.textContent = 'Calcul...';
  let res;
  try {{
    const r = await fetch('/predict', {{method:'POST', headers: {{'Content-Type': 'application/json'}}, body: JSON.stringify({{title}})}});
    res = await r.json();
    if (!r.ok) throw new Error(res.error || ('HTTP ' + r.status));
  }} catch (err) {{
    out.innerHTML = `<p style="color:#c62828"><b>Erreur :</b> ${{esc(err.message)}}</p>`;
    return;
  }}
  let html = '<table><tr>' + res.map(m => m.missing
      ? `<th>${{esc(m.name)}}<br><small>pas encore entraîné - <a href="/">l'entraîner</a></small></th>`
      : `<th>${{esc(m.name)}}<br><small>threshold ${{m.threshold.toFixed(3)}}</small></th>`).join('') + '</tr>';
  for (let r = 0; r < 5; r++) {{
    html += '<tr>' + res.map(m => {{ const t = m.tags[r]; if (!t) return '<td></td>';
      return `<td class="${{t.suggested ? '' : 'off'}}"><span class="tag">${{esc(t.tag)}}</span> ${{(t.score*100).toFixed(1)}}%
        <div class="bar" style="width:${{(t.score*100).toFixed(1)}}%"></div></td>`; }}).join('') + '</tr>';
  }}
  out.innerHTML = html + '</table>';
}};
</script></body></html>"""


# ---------------------------------------------------------------- API


class PredictRequest(BaseModel):
    title: str

    model_config = {"json_schema_extra": {"examples": [{"title": "How do I parse JSON in C#?"}]}}


class TagScore(BaseModel):
    tag: str
    score: float
    suggested: bool  # score >= the model's Confidence Threshold


class ModelSuggestions(BaseModel):
    name: str
    missing: bool = False  # the model is not trained yet
    threshold: float | None = None
    tags: list[TagScore]  # top 5 by score


class ApiError(BaseModel):
    error: str


class TrainResponse(BaseModel):
    ok: bool
    message: str


app = FastAPI(
    title="Stack Overflow Tag Suggestion",
    description="Suggests Stack Overflow Tags for a question Title with two models (Classic and BERT), "
    "and trains them.",
)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    details = "; ".join(f"{'.'.join(map(str, e['loc']))} : {e['msg']}" for e in error.errors())
    return JSONResponse({"error": f"Requête invalide ({details})"}, status_code=400)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def train_page() -> str:
    return TRAIN_PAGE


@app.get("/test", response_class=HTMLResponse, include_in_schema=False)
def test_page() -> str:
    return TEST_PAGE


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
        return compare(title)
    except Exception as error:  # noqa: BLE001 - shown to the user
        return JSONResponse({"error": f"Erreur pendant la prédiction : {error}"}, status_code=500)


@app.post("/api/train/{key}", response_model=TrainResponse, tags=["training"])
def train(key: Literal["classic", "bert"]):
    """Start training a model in the background; follow it with /api/status."""
    ok, message = start_training(key)
    return {"ok": ok, "message": message}


@app.get("/api/status", tags=["training"])
def training_status() -> dict:
    """Status, progress and last log lines of each training."""
    return status()


@app.get("/api/scan", tags=["training"])
def hardware_scan() -> dict:
    """The hardware the BERT Model trains on (GPU or CPU) and the settings chosen for it."""
    return hardware()


if __name__ == "__main__":
    print("Open http://127.0.0.1:8000  (API docs: http://127.0.0.1:8000/docs)")
    # No access log: the training page polls /api/status every second.
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False)
