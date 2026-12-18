"""Download the trained models from the GitHub release into models/.

Usage: uv run scripts/download.py classic bert
  (the Docker image does this at build time; a running app then loads the new model by itself)

A model is replaced only once the new one is complete. Its results are then measured (report.py):
the app shows them without loading the model.
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from paths import MODEL_FILES, MODELS_DIR
from predict import MODELS
from report import write_report

# The trained models, published as one zip per model holding models/<file or folder>.
MODELS_RELEASE = "https://github.com/MaximeMorotti/Poc_to_Prod_lab1/releases/download/models-v5"


def download(key: str) -> None:
    target = MODEL_FILES[key]
    archive = MODELS_DIR / f"{target.stem}.zip.part"
    staging = MODELS_DIR / f"{target.stem}.download"
    try:
        MODELS_DIR.mkdir(exist_ok=True)
        with urllib.request.urlopen(f"{MODELS_RELEASE}/{target.stem}.zip", timeout=60) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        _replace(_extract(archive, staging, target.name), target)
        # A new modification time, even if the zip kept an old one: the app reloads the model.
        target.touch()
    finally:
        archive.unlink(missing_ok=True)
        _remove(staging)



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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", choices=list(MODEL_FILES))
    for key in parser.parse_args().models:
        print(f"{key}: downloading...", flush=True)
        download(key)
        write_report(key, MODELS[key]())
        print(f"{key}: saved to {MODEL_FILES[key]}", flush=True)


if __name__ == "__main__":
    main()
