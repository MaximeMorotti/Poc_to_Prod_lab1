"""Turn the model trained on this machine into a Model Version: its file and its report become a
GitHub release, and the registry lists it as a Candidate. The training CI runs it after each training
(.github/workflows/train.yml).

A model whose file is too big for the server, or whose NumPy scores are not those of the trained model,
is refused before anything is sent. One below its Precision Target is kept, and flagged.

Usage: uv run scripts/register.py classic bert
  needs GITHUB_TOKEN (permission Contents, read and write); `gh auth token` gives one
  --publish  also publish it: only for a project's first versions, before the app is online.
             Afterwards, Administrators publish from the admin page

If it stops after creating the release but before changing the registry, delete the release before
trying again: gh release delete <version> --cleanup-tag
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import github
import registry as registries
from evaluation import PRECISION_TARGETS
from light_bert import MAX_SCORE_DRIFT
from paths import MODEL_FILES, MODEL_NAMES, fingerprint
from registry import ModelVersion, StoredFile
from report import read_report, report_file

# About 1.5 times the present files: beyond, measure the RAM of the app again (512 MB on Render).
MAX_FILE_BYTES = {"classic": 75 * 2**20, "bert": 30 * 2**20}


class ModelRefused(Exception):
    """The trained model cannot become a Candidate."""


def describe(key: str) -> ModelVersion:
    """The registry's entry for the model in models/."""
    report = read_report(key)
    if report is None:
        raise SystemExit(f"{MODEL_NAMES[key]}: no model, or no report of it (`uv run scripts/report.py {key}` writes the report)")
    trained_at = (report["training"] or {}).get("trained_at")
    if not trained_at:
        raise SystemExit(f"{MODEL_NAMES[key]}: its training date is unknown, train it again")
    return ModelVersion(
        id=f"{key}-{datetime.fromisoformat(trained_at):%Y%m%d-%H%M%S}",
        model=key,
        trained_at=trained_at,
        threshold=report["threshold"],
        metrics=report["metrics"],
        file=_stored(MODEL_FILES[key]),
        report=_stored(report_file(key)),
    )


def _stored(path: Path) -> StoredFile:
    return StoredFile(name=path.name, sha256=fingerprint(path), bytes=path.stat().st_size)


def check(version: ModelVersion) -> None:
    """Refuse a model the server could not serve as it was measured."""
    limit = MAX_FILE_BYTES[version.model]
    if version.file.bytes > limit:
        raise ModelRefused(f"its file is too big: {version.file.bytes / 2**20:.1f} MB, for {limit / 2**20:.1f} MB at most")
    if version.model == "bert":
        drift = read_report("bert")["training"].get("numpy_drift")
        if drift is None or not drift <= MAX_SCORE_DRIFT:
            raise ModelRefused(
                f"its NumPy scores differ from the torch model's by {'an unknown value' if drift is None else drift}, "
                f"for {MAX_SCORE_DRIFT} at most"
            )


def register(key: str, publish: bool = False) -> ModelVersion:
    version = describe(key)
    check(version)

    def change(registry: registries.Registry) -> None:
        registries.add(registry, version)
        if publish:
            registries.publish(registry, version.id, confirmed=False)

    registries.require_token()
    change(registries.fetch())  # on this copy only: refuses before anything is sent
    results = json.dumps({"metrics": version.model_dump()["metrics"], "training": read_report(key)["training"]}, indent=2)
    commit = os.environ.get("GITHUB_SHA")  # in the CI; the release's own tag is only on the default branch
    github.create_release(
        registries.repository(),
        version.id,
        f"{MODEL_NAMES[key]}, trained on {version.trained_at}{f' with the code of {commit}' if commit else ''}.\n\n```json\n{results}\n```",
        [MODEL_FILES[key], report_file(key)],
        registries.token(),
    )
    registries.update(change, f"{'Publish' if publish else 'Add'} {version.id}")
    return version


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", choices=list(MODEL_FILES))
    parser.add_argument("--publish", action="store_true", help="also publish it (a project's first versions only)")
    args = parser.parse_args()
    os.environ.setdefault("MODEL_REGISTRY", registries.DEFAULT_REPOSITORY)
    for key in args.models:
        try:
            version = register(key, args.publish)
        except (registries.RegistryError, registries.ChangeRefused, ModelRefused, github.GitHubError) as error:
            raise SystemExit(f"{MODEL_NAMES[key]}: {error}") from error
        test, target = version.metrics["test"], PRECISION_TARGETS[key]
        print(f"{version.id}: {'published' if args.publish else 'Candidate'}", flush=True)
        if version.below_target:
            precision = "unknown" if test.precision is None else f"{test.precision:.1%}"
            # ::warning:: shows it at the top of the run's page in GitHub Actions
            prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") else "WARNING: "
            print(f"{prefix}{version.id} is below its Precision Target on test: {precision}, for {target:.0%}", flush=True)


if __name__ == "__main__":
    main()
