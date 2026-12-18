"""Background jobs of the web app: train a model, or download the trained one from the release.

Usage: uv run scripts/jobs.py download classic [bert]   downloads the trained models now, without
  the web app (the Docker image does this at build time, for the Classic Model only by default).

Each model has one job; only one job runs at a time, in a thread. A job records its status, its
progress (0 to 1), its current step and its last log lines; the training page polls them.
Both kinds of job replace the model in models/ only once the new one is complete.
"""

import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from paths import (
    MODEL_PATHS, MODELS_DIR, POSTS_FILE, ROOT, SAVED_MARKERS, SCRIPTS_DIR, TAG_VOCABULARY_FILE, model_presence,
)

ModelKey = Literal["classic", "bert"]
Action = Literal["train", "download"]

TRAIN_SCRIPTS = {"classic": "train_classic.py", "bert": "train_bert.py"}
# The trained models, published as one zip per model holding models/<file or folder>.
MODELS_RELEASE = "https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/download/models-v4"
MAX_LOG_LINES = 200

# train_bert.py prints this line after each group of batches.
BERT_PROGRESS = re.compile(r"Progress: epoch (\d+)/(\d+), batch (\d+)/(\d+)")
# The Classic Model prints no per-batch progress: milestones of its output instead.
CLASSIC_MILESTONES = [("Training the Classic Model", 0.10), ("Confidence Threshold", 0.90), ("Saved", 1.0)]


@dataclass
class Job:
    status: Literal["idle", "running", "done", "error"] = "idle"
    action: Action | None = None
    progress: float = 0.0
    step: str = ""
    log: list[str] = field(default_factory=list)


_jobs: dict[str, Job] = {key: Job() for key in TRAIN_SCRIPTS}
_lock = threading.Lock()


def _update(key: str, *, progress: float | None = None, step: str | None = None, log: str | None = None) -> None:
    with _lock:
        job = _jobs[key]
        if progress is not None:
            job.progress = progress
        if step is not None:
            job.step = step
        if log is not None:
            job.log = (job.log + [log])[-MAX_LOG_LINES:]


def start(key: ModelKey, action: Action) -> tuple[bool, str]:
    """Start a job in the background, unless one is already running."""
    with _lock:
        if any(job.status == "running" for job in _jobs.values()):
            return False, "Un entraînement ou un téléchargement est déjà en cours"
        _jobs[key] = Job(status="running", action=action, step="Démarrage...")
    work = _train if action == "train" else _download
    threading.Thread(target=_run, args=(key, work), daemon=True).start()
    return True, "started"


def snapshot(log_lines: int = 15) -> dict[str, dict]:
    """Every job's state, its last log lines, and whether its model is saved: 'present',
    'incomplete' or 'absent' (see paths.model_presence)."""
    with _lock:
        return {
            key: {**asdict(job), "log": job.log[-log_lines:], "model": model_presence(key)}
            for key, job in _jobs.items()
        }


def _run(key: str, work: Callable[[str], str]) -> None:
    try:
        done_step = work(key)
    except Exception as error:  # noqa: BLE001 - shown to the user
        with _lock:
            _jobs[key].status, _jobs[key].step = "error", str(error)
    else:
        _update(key, progress=1.0, step=done_step, log=done_step)
        with _lock:
            _jobs[key].status = "done"


# ---------------------------------------------------------------- training


def _train(key: str) -> str:
    if not (POSTS_FILE.exists() and TAG_VOCABULARY_FILE.exists()):
        _update(key, step="Préparation des données...")
        if _run_script(key, "prepare_data.py") != 0:
            raise RuntimeError("prepare_data.py a échoué")
    _update(key, step="Démarrage...")
    script = TRAIN_SCRIPTS[key]
    code = _run_script(key, script)
    if code != 0:
        raise RuntimeError(f"{script} a échoué (code de sortie {code})")
    return "Terminé"


def _run_script(key: str, script: str) -> int:
    """Run a script with this Python, feeding its output to the job's log and progress."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    process = subprocess.Popen(
        [sys.executable, str(SCRIPTS_DIR / script)], cwd=ROOT, env=env, text=True, encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    for raw in process.stdout:
        for line in raw.replace("\r", "\n").splitlines():
            line = line.rstrip()
            if not line:
                continue
            progress, step = _progress_from_line(key, line) or (None, None)
            # Per-batch progress lines would flood the log: they only move the bar.
            _update(key, progress=progress, step=step, log=None if line.startswith("Progress:") else line)
    return process.wait()


def _progress_from_line(key: str, line: str) -> tuple[float, str] | None:
    if key == "bert":
        if match := BERT_PROGRESS.search(line):
            epoch, epochs, batch, batches = map(int, match.groups())
            progress = ((epoch - 1) * batches + batch) / (epochs * batches)
            return progress, f"Epoch {epoch}/{epochs} - batch {batch}/{batches}"
        return None
    return next(((progress, line) for marker, progress in CLASSIC_MILESTONES if line.startswith(marker)), None)


# ---------------------------------------------------------------- download


def _download(key: str) -> str:
    target = MODEL_PATHS[key]
    url = f"{MODELS_RELEASE}/{target.stem}.zip"
    archive = MODELS_DIR / f"{target.stem}.zip.part"
    staging = MODELS_DIR / f"{target.stem}.download"
    try:
        MODELS_DIR.mkdir(exist_ok=True)
        _update(key, log=f"Téléchargement de {url}")
        _fetch(key, url, archive)
        _update(key, progress=0.96, step="Extraction...", log="Extraction...")
        _replace(_extract(archive, staging, target.name), target)
        # A new modification time, even if the zip kept an old one: the app reloads the model.
        SAVED_MARKERS[key].touch()
    finally:
        archive.unlink(missing_ok=True)
        _remove(staging)
    return "Modèle téléchargé"


def _fetch(key: str, url: str, destination: Path) -> None:
    """Download url to destination; progress goes from 0 to 0.95 of the job."""
    mib = 2**20
    with urllib.request.urlopen(url, timeout=60) as response, destination.open("wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done, logged_tenth = 0, -1
        while chunk := response.read(mib):
            out.write(chunk)
            done += len(chunk)
            fraction = done / total if total else 0.0
            step = f"{done / mib:.0f} / {total / mib:.0f} Mo"
            tenth = int(fraction * 10)
            _update(key, progress=0.95 * fraction, step=step, log=step if tenth != logged_tenth else None)
            logged_tenth = tenth


def _extract(archive: Path, staging: Path, name: str) -> Path:
    """Extract the zip's models/<name> into staging and return its path there."""
    _remove(staging)
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            # Only the model's own files, and never outside the staging folder.
            parts = Path(member).parts
            if len(parts) >= 2 and parts[:2] == ("models", name) and ".." not in parts:
                zf.extract(member, staging)
    extracted = staging / "models" / name
    if not extracted.exists():
        raise RuntimeError(f"models/{name} absent du zip")
    return extracted


def _replace(new: Path, target: Path) -> None:
    """Put new in place of target (a file or a folder), keeping target until new is in place."""
    old = target.with_name(target.name + ".old")
    _remove(old)
    if target.exists():
        target.rename(old)
    new.rename(target)
    _remove(old)


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download the trained models from the release.")
    parser.add_argument("action", choices=["download"])
    parser.add_argument("models", nargs="+", choices=list(TRAIN_SCRIPTS))
    for key in parser.parse_args().models:
        print(f"{key}: {_download(key)}", flush=True)
