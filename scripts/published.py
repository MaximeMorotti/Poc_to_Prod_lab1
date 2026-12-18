"""The Model Versions this server answers with, and the changes an Administrator can make to the
registry: publish a Candidate, go back to the previous version, or choose the trainings' frequency.

With a registry (registry.py), each model's Published Version is downloaded to models/versions/<id>/
and served from there. A version is served only once its files have the fingerprints the registry
recorded and the model was loaded; until then, and whenever GitHub does not answer, the version
served before keeps answering. The last known state is saved next to the files, for a restart
without GitHub.

Without a registry (local development), the files of models/ are served.
"""

import hashlib
import json
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ValidationError

import github
import paths
import registry as registries
from model_store import ModelFile, ModelStore, ModelUnavailable
from paths import MODEL_FILES, MODEL_NAMES, fingerprint, model_presence
from registry import NO_REGISTRY, Frequency, ModelVersion, Registry, RegistryError
from report import read_report

SYNC_SECONDS = 5 * 60  # without a token, GitHub accepts 60 reads per hour
FIRST_SYNC_SECONDS = 20  # the app starts after that, even if GitHub is slow: app.py gives up at 120 s
LATE_ANSWER_SECONDS = 60  # after a change, how long GitHub may still answer with the registry of before


class VersionUnusable(Exception):
    """The Model Version cannot be served; the message is shown to the Administrator."""


class SavedState(BaseModel):
    registry: Registry
    serving: dict[str, ModelVersion]


class PublishedModels:
    def __init__(self):
        self.store = ModelStore(self.file_of)
        self.registry: Registry | None = None  # the last one read
        self.registry_problem: str | None = None  # why it may be outdated
        self.version_problems: dict[str, str] = {}  # model -> why its Published Version is not served
        self._serving: dict[str, ModelVersion] = {}
        self._failed: dict[str, ModelVersion] = {}  # model -> the Published Version that could not be served
        self._changed_at = 0.0  # when this server last changed the registry
        self._change = threading.Lock()  # one sync or publication at a time; predictions do not wait for it

    # ------------------------------------------------------------ what is served

    def version_of(self, key: str) -> ModelVersion | None:
        return self._serving.get(key) if registries.repository() else None

    def file_of(self, key: str) -> ModelFile | None:
        """The file the model answers with; None if the registry is used and gives none."""
        return _file(key, self.version_of(key))

    def served(self, key: str) -> tuple[ModelVersion | None, str, dict | None]:
        """The version in service, the presence of its file and its report: all of the same version,
        even during a publication."""
        version = self.version_of(key)
        file = _file(key, version)
        presence = model_presence(file.path) if file else "absent"
        return version, presence, _report(key, version) if presence == "present" else None

    def to_download(self, key: str) -> tuple[Path, str]:
        """The file an Author may download, and its name there. It is checked again: opening a model
        file can run code on their machine."""
        version = self.version_of(key)
        file = _file(key, version)
        if file is None or model_presence(file.path) != "present":
            raise ModelUnavailable(key)
        if file.sha256 and fingerprint(file.path) != file.sha256:
            raise ModelUnavailable(key, "n'est pas téléchargeable : son fichier n'a pas l'empreinte attendue")
        return file.path, f"{version.id}{file.path.suffix}" if version else file.path.name

    # ------------------------------------------------------------ following the registry

    def run(self, ready: threading.Event, stop: threading.Event) -> None:
        """Follow the registry until `stop`; `ready` is set once the first reading is over."""
        self._restore()
        while not stop.is_set():
            try:
                self.sync(thorough=True)
            except Exception:  # noqa: BLE001 - the next sync may work
                traceback.print_exc()
            ready.set()
            stop.wait(SYNC_SECONDS)

    def sync(self, thorough: bool = False) -> None:
        """Read the registry again and serve the versions it publishes. `thorough`: also check the
        files in service, and try again the versions that could not be served."""
        if not registries.repository():
            return
        with self._change:
            try:
                registry = registries.fetch()
            except RegistryError as error:
                self.registry_problem = str(error)
                print(error, file=sys.stderr, flush=True)
                return
            self.registry_problem = None
            if self.registry and registry.changes < self.registry.changes and time.time() < self._changed_at + LATE_ANSWER_SECONDS:
                return  # GitHub still answers with the registry of before our own change
            self.registry = registry
            for key in MODEL_NAMES:
                self._follow(key, thorough)
            self._save()

    def _follow(self, key: str, thorough: bool) -> None:
        published_id, version = self.registry.publication(key).published, self.registry.published(key)
        if published_id is None:
            self._serving.pop(key, None)
        elif version is None:
            self.version_problems[key] = f"La version publiée {published_id} n'est pas dans le registre"
            return
        elif version != self._serving.get(key) or (thorough and not _is_complete(version)):
            if self._failed.get(key) == version and not thorough:
                return  # its problem is already shown: do not download it again at every page
            try:
                self._prepare(version)
            except VersionUnusable as error:
                self._failed[key] = version
                self.version_problems[key] = str(error)
                print(error, file=sys.stderr, flush=True)
                return
            self._serving[key] = version
        self._failed.pop(key, None)
        self.version_problems.pop(key, None)

    def _prepare(self, version: ModelVersion) -> None:
        """Download the version if needed, check it and load it; or say why it cannot be served."""
        try:
            for stored, path in ((version.file, model_path(version)), (version.report, report_path(version))):
                if not _is_intact(path, stored.sha256):
                    github.download(registries.repository(), version.id, stored.name, stored.sha256, stored.bytes, path)
            self.store.try_out(version.model, ModelFile(model_path(version), version.file.sha256))
        except github.WrongFingerprint as error:
            raise VersionUnusable(
                f"Version {version.id} refusée : l'empreinte de {error} n'est pas celle du registre, il n'a pas été ouvert"
            ) from error
        except ModelUnavailable as error:
            raise VersionUnusable(f"Version {version.id} refusée : {error}") from error
        except (github.GitHubError, OSError) as error:
            raise VersionUnusable(f"La version {version.id} n'a pas pu être téléchargée ({error})") from error

    # ------------------------------------------------------------ the Administrator's changes

    def publish(self, version_id: str, confirmed: bool) -> None:
        self._change_published(
            version_id, lambda registry: registries.publish(registry, version_id, confirmed), f"Publish {version_id}"
        )

    def roll_back(self, version_id: str) -> None:
        self._change_published(
            version_id, lambda registry: registries.roll_back(registry, version_id), f"Roll back to {version_id}"
        )

    def set_frequency(self, frequency: Frequency) -> None:
        if not registries.repository():
            raise RegistryError(NO_REGISTRY)
        with self._change:
            self._update(lambda registry: registries.set_frequency(registry, frequency), f"Training frequency: {frequency}")
            self._save()

    def _update(self, change: Callable[[Registry], None], message: str) -> None:
        self.registry = registries.update(change, message)
        self._changed_at = time.time()
        self.registry_problem = None

    def _change_published(self, version_id: str, change: Callable[[Registry], None], message: str) -> None:
        """The version is ready to answer before the registry says it is published: whatever fails
        on the way, the version in service stays."""
        if not registries.repository():
            raise RegistryError(NO_REGISTRY)
        registries.require_token()
        with self._change:
            registry = registries.fetch()
            version = registry.version(version_id)
            change(registry)  # on this copy only: refuses before anything is downloaded
            self._prepare(version)
            self._update(change, message)
            self._serving[version.model] = version
            self._failed.pop(version.model, None)
            self.version_problems.pop(version.model, None)
            self._save()

    # ------------------------------------------------------------ the last known state

    def _save(self) -> None:
        state = SavedState(registry=self.registry, serving=self._serving)
        path = _state_path()
        staging = path.with_name(path.name + ".part")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            staging.write_text(state.model_dump_json(), encoding="utf-8")
            staging.replace(path)
        except OSError as error:  # only a restart without GitHub would need it
            print(f"State not saved: {error}", file=sys.stderr, flush=True)

    def _restore(self) -> None:
        if not registries.repository():
            return
        try:
            state = SavedState.model_validate_json(_state_path().read_text(encoding="utf-8"))
        except (OSError, ValidationError):
            return
        self.registry = state.registry
        self._serving = {
            key: version
            for key, version in state.serving.items()
            if _is_complete(version)
        }


def model_path(version: ModelVersion) -> Path:
    return paths.VERSIONS_DIR / version.id / MODEL_FILES[version.model].name


def report_path(version: ModelVersion) -> Path:
    return paths.VERSIONS_DIR / version.id / "report.json"


def _file(key: str, version: ModelVersion | None) -> ModelFile | None:
    if version:
        return ModelFile(model_path(version), version.file.sha256)
    return None if registries.repository() else ModelFile(MODEL_FILES[key])


def _report(key: str, version: ModelVersion | None) -> dict | None:
    """The results of this version; None without a report, or if its file was altered."""
    if version is None:
        return read_report(key)
    try:
        content = report_path(version).read_bytes()
    except FileNotFoundError:
        return None
    return json.loads(content) if hashlib.sha256(content).hexdigest() == version.report.sha256 else None


def _is_complete(version: ModelVersion) -> bool:
    return _is_intact(model_path(version), version.file.sha256) and _is_intact(report_path(version), version.report.sha256)


def _state_path() -> Path:
    return paths.VERSIONS_DIR / "state.json"


def _is_intact(path: Path, sha256: str) -> bool:
    return path.is_file() and fingerprint(path) == sha256
