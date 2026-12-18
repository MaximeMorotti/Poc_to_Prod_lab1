"""Download the Published Version of each model, with the report of its results.

Usage: uv run scripts/download.py classic bert
  saves them in models/, where the app, predict.py, evaluate.py and compare.py read them

With the setting MODEL_REGISTRY, the app does not read models/ but follows the registry: this command
then prepares what it would download at its first start (the Docker image does this at build time, so
that the app can start without GitHub).

Each file is checked against the fingerprint recorded in the registry.
"""

import argparse
import os
import shutil

import paths
import registry as registries
from paths import MODEL_FILES, MODEL_NAMES
from published import PublishedModels
from report import report_file


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", choices=list(MODEL_FILES))
    keys = parser.parse_args().models

    app_follows_registry = registries.repository() is not None
    if not app_follows_registry:
        os.environ["MODEL_REGISTRY"] = registries.DEFAULT_REPOSITORY
    published = PublishedModels()
    published.sync()
    problems = [published.registry_problem, *(published.version_problems.get(key) for key in keys)]
    if any(problems):
        raise SystemExit("\n".join(filter(None, problems)))
    for key in keys:
        version = published.version_of(key)
        if version is None:
            raise SystemExit(f"{MODEL_NAMES[key]}: no Published Version in the registry")
        if not app_follows_registry:
            paths.MODELS_DIR.mkdir(exist_ok=True)
            staging = MODEL_FILES[key].with_name(MODEL_FILES[key].name + ".part")
            shutil.copyfile(published.file_of(key).path, staging)
            staging.replace(MODEL_FILES[key])  # a running app never sees half a file
            shutil.copyfile(published.report_path_of(key), report_file(key))  # after the model: an older report is ignored
        print(f"{version.id}: ready", flush=True)


if __name__ == "__main__":
    main()
