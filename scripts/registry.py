"""The registry: one JSON document in GitHub that says which Model Versions exist, which ones are
published, and when the next planned training is. It survives the restarts that wipe Render's disk,
and each change of it is a commit.

It is alone on its own branch, so that changing it deploys nothing. The training CI and the admin
page both change it: see update().

Settings, environment variables read again at every call:
  MODEL_REGISTRY  the GitHub repository (owner/name) that holds the registry and the Model Versions.
                  Empty: no registry, the app serves the files of models/ (local development)
  GITHUB_TOKEN    needed to change the registry (permission on that repository: Contents, read and
                  write) and to start a training (Actions, read and write: see trainings.py); also
                  raises GitHub's limit on reads
"""

import calendar
import os
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

import github
from evaluation import PRECISION_TARGETS
from paths import MODEL_NAMES

DEFAULT_REPOSITORY = "MaximeMorotti/Poc_to_Prod_lab1"
BRANCH, FILE = "registry", "registry.json"
NO_REGISTRY = "Ce serveur n'utilise pas de registre : réglez MODEL_REGISTRY"
MAX_ATTEMPTS = 5  # to write over a registry that others are changing

# Also names a folder and a release: nothing that could lead elsewhere.
VersionId = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=80)]


class RegistryError(Exception):
    """The registry cannot be read or changed now; the message is shown to the Administrator."""


class ChangeRefused(Exception):
    """The registry does not allow this change; the message is shown to the Administrator."""


class UnknownVersion(ChangeRefused):
    pass


class _Entry(BaseModel):
    model_config = ConfigDict(extra="allow")  # what a newer writer added is kept when writing back


class StoredFile(_Entry):
    """A file of a Model Version's release."""

    name: str
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    bytes: int


class SplitMetrics(_Entry):
    precision: float | None  # None: no Tag was suggested
    coverage: float | None
    recall: float | None


def _with_offset(moment: str) -> str:
    if datetime.fromisoformat(moment).tzinfo is None:
        raise ValueError("a date needs its UTC offset")  # dates with and without one cannot be compared
    return moment


class ModelVersion(_Entry):
    """One training's immutable result. Its files are in the GitHub release named after its id."""

    id: VersionId
    model: Literal["classic", "bert"]
    trained_at: Annotated[str, AfterValidator(_with_offset)]
    threshold: float
    metrics: dict[Literal["validation", "test"], SplitMetrics]
    file: StoredFile
    report: StoredFile

    @property
    def below_target(self) -> bool:
        precision = self.metrics["test"].precision
        return precision is None or precision < PRECISION_TARGETS[self.model]


class Publication(_Entry):
    published: VersionId | None = None
    previous: VersionId | None = None


Frequency = Literal["none", "weekly", "monthly"]


class Schedule(_Entry):
    """The trainings the CI starts by itself (scheduled_training.py)."""

    frequency: Frequency = "none"
    next_training: date | None = None  # in UTC, as the CI's clock; None: nothing is planned
    day_of_month: int | None = None  # monthly: the usual day, found again after a shorter month


class Registry(_Entry):
    versions: dict[VersionId, ModelVersion]
    models: dict[Literal["classic", "bert"], Publication]
    schedule: Schedule = Schedule()
    changes: int = 0  # how many times update() wrote it: tells an outdated registry from the last one

    def publication(self, key: str) -> Publication:
        return self.models.get(key) or Publication()

    def published(self, key: str) -> ModelVersion | None:
        return self.versions.get(self.publication(key).published)

    def previous(self, key: str) -> ModelVersion | None:
        return self.versions.get(self.publication(key).previous)

    def candidates(self, key: str) -> list[ModelVersion]:
        """Every version that can be published: all but the published one, the most recent first."""
        others = [v for v in self.versions.values() if v.model == key and v.id != self.publication(key).published]
        return sorted(others, key=lambda v: datetime.fromisoformat(v.trained_at), reverse=True)

    def version(self, version_id: str) -> ModelVersion:
        if version_id not in self.versions:
            raise UnknownVersion(f"La version {version_id} n'est pas dans le registre")
        return self.versions[version_id]


# ---------------------------------------------------------------- the changes


def add(registry: Registry, version: ModelVersion) -> None:
    """The new version is a Candidate: nothing else publishes it."""
    if version.id in registry.versions:
        raise ChangeRefused(f"La version {version.id} est déjà dans le registre")
    registry.versions[version.id] = version


def publish(registry: Registry, version_id: str, confirmed: bool) -> None:
    version = registry.version(version_id)
    current = registry.publication(version.model)
    if current.published == version_id:
        raise ChangeRefused(f"La version {version_id} est déjà publiée")
    if version.below_target and not confirmed:
        raise ChangeRefused(
            f"La version {version_id} est sous le Precision Target du {MODEL_NAMES[version.model]} "
            f"({PRECISION_TARGETS[version.model]:.0%}) : sa publication demande une confirmation explicite"
        )
    _set_published(registry, version, current)


def roll_back(registry: Registry, version_id: str) -> None:
    """Publish the previous version again. The caller names it: clicking twice, or after somebody
    else's change, does not bring back another version."""
    version = registry.version(version_id)
    current = registry.publication(version.model)
    if current.previous != version_id:
        raise ChangeRefused(f"La version {version_id} n'est plus la version précédente du {MODEL_NAMES[version.model]}")
    _set_published(registry, version, current)


def _set_published(registry: Registry, version: ModelVersion, current: Publication) -> None:
    registry.models[version.model] = current.model_copy(update={"published": version.id, "previous": current.published})


def today() -> date:
    return datetime.fromtimestamp(time.time(), UTC).date()


def set_frequency(registry: Registry, frequency: Frequency) -> None:
    """The first training comes one period after the choice. The same choice again postpones nothing."""
    if registry.schedule.frequency != frequency:
        _plan(registry, frequency, today(), today().day)


def training_due(registry: Registry) -> bool:
    planned = registry.schedule.next_training
    return registry.schedule.frequency != "none" and planned is not None and planned <= today()


def plan_next_training(registry: Registry) -> None:
    """The planned training was started. A late start keeps the usual day; after more than one missed
    date, the pace starts again from today. Nothing to do if an Administrator changed it meanwhile."""
    if training_due(registry):
        schedule = registry.schedule
        _plan(registry, schedule.frequency, schedule.next_training, schedule.day_of_month or schedule.next_training.day)
        if training_due(registry):
            _plan(registry, schedule.frequency, today(), today().day)


def _plan(registry: Registry, frequency: Frequency, after: date, day_of_month: int) -> None:
    """Plan the training one period after this day; on the month's last day when it is too short."""
    planned = None
    if frequency == "weekly":
        planned = after + timedelta(weeks=1)
    elif frequency == "monthly":
        year, month = (after.year, after.month + 1) if after.month < 12 else (after.year + 1, 1)
        planned = date(year, month, min(day_of_month, calendar.monthrange(year, month)[1]))
    registry.schedule = registry.schedule.model_copy(
        update={"frequency": frequency, "next_training": planned, "day_of_month": day_of_month if frequency == "monthly" else None}
    )


# ---------------------------------------------------------------- in GitHub


def repository() -> str | None:
    """The repository of the registry; None when this app does not use one."""
    return os.environ.get("MODEL_REGISTRY", "").strip() or None


def token() -> str | None:
    return os.environ.get("GITHUB_TOKEN", "").strip() or None


def require_token() -> None:
    if not token():
        raise RegistryError("Le réglage GITHUB_TOKEN manque : le registre ne peut pas être modifié")


def fetch() -> Registry:
    return _fetch()[0]


def _fetch() -> tuple[Registry, str]:
    try:
        content, revision = github.read_file(repository(), BRANCH, FILE, token())
        return Registry.model_validate_json(content), revision
    except github.GitHubError as error:
        raise RegistryError(f"Le registre est inaccessible sur GitHub ({error})") from error
    except ValidationError as error:
        raise RegistryError(f"Le registre est illisible ({error.error_count()} erreurs)") from error


def update(change: Callable[[Registry], None], message: str) -> Registry:
    """Apply the change to the registry in GitHub and return the result.

    GitHub refuses a write based on an outdated registry: the change is then applied again to the
    new one, so two simultaneous changes are both kept, or the second is refused by its own rules.
    """
    require_token()
    for attempt in range(MAX_ATTEMPTS):
        time.sleep(0.2 * attempt)
        registry, revision = _fetch()
        change(registry)
        registry.changes += 1
        content = registry.model_dump_json(indent=2).encode()
        try:
            github.write_file(repository(), BRANCH, FILE, content, revision, message, token())
        except github.Conflict:
            continue
        except github.GitHubError as error:
            raise RegistryError(f"GitHub n'a pas confirmé la modification du registre ({error})") from error
        return registry
    raise RegistryError("Le registre est modifié par d'autres en ce moment. Réessayez dans un instant.")
