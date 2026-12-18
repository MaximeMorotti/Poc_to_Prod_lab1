"""The trainings: started by an Administrator, run by GitHub Actions (.github/workflows/train.yml),
never on this server. Each trained model is added to the registry as a Candidate by that workflow.

It runs in the registry's repository (MODEL_REGISTRY), with the code of its default branch. Starting
one needs GITHUB_TOKEN with the permission Actions, read and write.
"""

from typing import Literal

from pydantic import BaseModel

import github
import registry as registries
from paths import MODEL_NAMES
from registry import NO_REGISTRY

WORKFLOW, BRANCH = "train.yml", "main"
MAX_LISTED = 5


class TrainingError(Exception):
    """The trainings cannot be started or read now; the message is shown to the Administrator."""


class Training(BaseModel):
    models: list[Literal["classic", "bert"]]
    state: Literal["running", "succeeded", "failed"]  # running: also waiting for a machine
    started_at: str
    url: str  # its run on GitHub


def start(keys: list[str]) -> None:
    """Ask GitHub for one training of these models. It takes a few seconds to appear in recent()."""
    models = " ".join(key for key in MODEL_NAMES if key in keys)  # as the workflow's choices are written
    repository, token = _repository(), registries.token()
    if not token:
        raise TrainingError("Le réglage GITHUB_TOKEN manque : aucun entraînement ne peut être lancé")
    try:
        github.start_workflow(repository, WORKFLOW, BRANCH, {"models": models}, token)
    except github.Refused as error:
        raise TrainingError(
            f"GitHub n'a pas lancé l'entraînement ({error}). Vérifiez que GITHUB_TOKEN a la permission Actions "
            f"(lecture et écriture) et que {WORKFLOW} est sur la branche {BRANCH}"
        ) from error
    except github.GitHubError as error:  # it may have received the request
        raise TrainingError(
            f"GitHub n'a pas confirmé le lancement ({error}). Regardez dans une minute si l'entraînement est dans "
            "la liste avant de le relancer"
        ) from error


def recent() -> list[Training]:
    """The last trainings, whoever or whatever started them, the most recent first."""
    try:
        runs = github.workflow_runs(_repository(), WORKFLOW, MAX_LISTED, registries.token())
    except github.GitHubError as error:
        raise TrainingError(f"Les entraînements sont illisibles sur GitHub ({error})") from error
    return [
        Training(
            # The workflow names each run after its models.
            models=[key for key in MODEL_NAMES if key in run["display_title"].split()],
            state=_state(run["status"], run["conclusion"]),
            started_at=run["created_at"],
            url=run["html_url"],
        )
        for run in runs
    ]


def _state(status: str, conclusion: str | None) -> str:
    if status != "completed":
        return "running"
    return "succeeded" if conclusion == "success" else "failed"


def _repository() -> str:
    repository = registries.repository()
    if not repository:
        raise TrainingError(NO_REGISTRY)
    return repository
