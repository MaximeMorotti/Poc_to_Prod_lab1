"""Turn the model trained on this machine into a Model Version: its file and its report become a
GitHub release, and the registry lists it as a Candidate.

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
from paths import MODEL_FILES, MODEL_NAMES, fingerprint
from registry import ModelVersion, StoredFile
from report import read_report, report_file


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


def register(key: str, publish: bool = False) -> ModelVersion:
    version = describe(key)

    def change(registry: registries.Registry) -> None:
        registries.add(registry, version)
        if publish:
            registries.publish(registry, version.id, confirmed=False)

    registries.require_token()
    change(registries.fetch())  # on this copy only: refuses before anything is sent
    metrics = json.dumps(version.model_dump()["metrics"], indent=2)
    github.create_release(
        registries.repository(),
        version.id,
        f"{MODEL_NAMES[key]}, trained on {version.trained_at}.\n\n```json\n{metrics}\n```",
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
        except (registries.RegistryError, registries.ChangeRefused, github.GitHubError) as error:
            raise SystemExit(f"{MODEL_NAMES[key]}: {error}") from error
        print(f"{version.id}: {'published' if args.publish else 'Candidate'}", flush=True)


if __name__ == "__main__":
    main()
