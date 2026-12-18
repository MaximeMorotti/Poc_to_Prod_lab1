"""The frequency of the trainings, chosen from the admin routes, and what the CI does with it each
day: `run_if_due` is all that .github/workflows/schedule.yml runs. GitHub is fake."""

import json
from datetime import datetime

import pytest
from fake_github import REPOSITORY, TOKEN
from fastapi.testclient import TestClient
from test_sign_in import sign_in

import api
import paths
import registry as registries
from published import PublishedModels
from scheduled_training import run_if_due
from trainings import TrainingError


@pytest.fixture
def github_settings(fake_github, monkeypatch):
    monkeypatch.setenv("MODEL_REGISTRY", REPOSITORY)
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    return fake_github


@pytest.fixture
def on(monkeypatch):
    """on(day): the clock shows 3:23 UTC that day, when the CI looks at the schedule."""

    def move(day: str) -> None:
        moment = datetime.fromisoformat(f"{day}T03:23:00+00:00").timestamp()
        monkeypatch.setattr(registries.time, "time", lambda: moment)

    return move


@pytest.fixture
def admin(github_settings, on, client):
    on("2026-12-18")
    sign_in(client, github_settings)
    return client


def choose(client, frequency: str):
    return client.put("/api/admin/schedule", json={"frequency": frequency})


def schedule(client) -> tuple[str, str | None]:
    state = client.get("/api/admin/registry").json()["schedule"]
    return state["frequency"], state["next_training"]


def written(fake_github) -> dict:
    return json.loads(fake_github.registry)["schedule"]


# ---------------------------------------------------------------- choosing


def test_no_training_is_planned_until_an_administrator_chooses(admin):
    assert schedule(admin) == ("none", None)


@pytest.mark.parametrize(("frequency", "day"), [("weekly", "2026-12-25"), ("monthly", "2027-01-18"), ("none", None)])
def test_the_chosen_frequency_gives_the_date_of_the_next_training(admin, frequency, day):
    answer = choose(admin, frequency)
    assert answer.status_code == 200, answer.text
    assert answer.json()["schedule"] == {"frequency": frequency, "next_training": day}
    assert schedule(admin) == (frequency, day)


def test_the_frequency_survives_a_restart(admin, github_settings, monkeypatch, tmp_path):
    choose(admin, "weekly")
    monkeypatch.setattr(paths, "VERSIONS_DIR", tmp_path / "another-empty-disk")
    monkeypatch.setattr(api, "published", PublishedModels())
    with TestClient(api.app, base_url="http://127.0.0.1:8000", follow_redirects=False) as browser:
        sign_in(browser, github_settings)
        assert schedule(browser) == ("weekly", "2026-12-25")


def test_choosing_the_same_frequency_again_does_not_postpone_the_training(admin, github_settings, on):
    choose(admin, "weekly")
    on("2026-12-20")
    sign_in(admin, github_settings)  # the session of two days ago has expired
    assert choose(admin, "weekly").status_code == 200
    assert schedule(admin) == ("weekly", "2026-12-25")


def test_choosing_none_cancels_the_planned_training(admin):
    choose(admin, "weekly")
    choose(admin, "none")
    assert schedule(admin) == ("none", None)


def test_an_unknown_frequency_is_refused(admin, github_settings):
    before = github_settings.registry
    assert choose(admin, "daily").status_code == 400
    assert github_settings.registry == before


def test_visitors_cannot_choose_the_frequency(github_settings, client):
    before = github_settings.registry
    assert choose(client, "weekly").status_code == 401
    assert github_settings.registry == before


@pytest.mark.parametrize("missing", ["GITHUB_TOKEN", "MODEL_REGISTRY"])
def test_a_missing_setting_is_a_clear_error(admin, monkeypatch, missing):
    monkeypatch.delenv(missing)
    refused = choose(admin, "weekly")
    assert refused.status_code == 503
    assert missing in refused.json()["error"]


def test_github_down_is_a_clear_error(admin, github_settings):
    github_settings.down = True
    refused = choose(admin, "weekly")
    assert refused.status_code == 503
    assert "GitHub" in refused.json()["error"]


# ---------------------------------------------------------------- the CI, each day


def test_without_a_frequency_the_ci_never_trains(github_settings, on):
    on("2030-01-01")
    run_if_due()
    assert github_settings.trainings == []
    assert github_settings.commits == []


def test_the_ci_does_not_train_once_the_frequency_is_none_again(admin, github_settings, on):
    choose(admin, "weekly")
    choose(admin, "none")
    on("2027-03-01")
    run_if_due()
    assert github_settings.trainings == []


def test_the_ci_trains_both_models_on_the_day_and_not_before(admin, github_settings, on):
    choose(admin, "weekly")
    before = github_settings.registry
    on("2026-12-24")
    run_if_due()
    assert github_settings.trainings == []
    assert github_settings.registry == before
    on("2026-12-25")
    run_if_due()
    assert [run["display_title"] for run in github_settings.trainings] == ["Train classic bert"]


def test_a_planned_training_is_started_once_then_the_next_one_is_planned(admin, github_settings, on):
    choose(admin, "weekly")
    on("2026-12-25")
    run_if_due()
    run_if_due()
    assert len(github_settings.trainings) == 1
    assert written(github_settings)["next_training"] == "2027-01-01"


def test_a_planned_training_publishes_nothing(admin, github_settings, on):
    choose(admin, "weekly")
    before = json.loads(github_settings.registry)
    on("2026-12-25")
    run_if_due()
    after = json.loads(github_settings.registry)
    assert (after["models"], after["versions"]) == (before["models"], before["versions"])
    assert github_settings.releases == {}


def test_a_day_late_does_not_shift_the_following_trainings(admin, github_settings, on):
    choose(admin, "weekly")
    on("2026-12-26")
    run_if_due()
    assert written(github_settings)["next_training"] == "2027-01-01"


def test_trainings_missed_for_months_are_not_caught_up(admin, github_settings, on):
    """GitHub had disabled the schedule: one training, then the usual pace."""
    choose(admin, "weekly")
    on("2027-06-10")
    run_if_due()
    assert len(github_settings.trainings) == 1
    assert written(github_settings)["next_training"] == "2027-06-17"


def test_a_training_that_github_does_not_start_is_tried_again_the_next_day(admin, github_settings, on):
    choose(admin, "weekly")
    on("2026-12-25")
    github_settings.has_workflow = False
    with pytest.raises(TrainingError):
        run_if_due()
    assert written(github_settings)["next_training"] == "2026-12-25"
    github_settings.has_workflow = True
    on("2026-12-26")
    run_if_due()
    assert len(github_settings.trainings) == 1


def test_a_frequency_chosen_while_the_ci_starts_a_training_is_kept(admin, github_settings, on):
    choose(admin, "weekly")
    on("2026-12-25")
    github_settings.before_write = lambda: registries.update(lambda r: registries.set_frequency(r, "none"), "elsewhere")
    run_if_due()
    assert (written(github_settings)["frequency"], written(github_settings)["next_training"]) == ("none", None)


@pytest.mark.parametrize(
    ("chosen", "frequency", "expected"),
    [
        ("2026-12-31", "monthly", ["2027-01-31", "2027-02-28", "2027-03-31", "2027-04-30", "2027-05-31"]),
        ("2028-01-30", "monthly", ["2028-02-29", "2028-03-30"]),
        ("2026-12-21", "weekly", ["2026-12-28", "2027-01-04"]),
    ],
)
def test_the_trainings_keep_their_usual_day(github_settings, client, on, chosen, frequency, expected):
    on(chosen)
    sign_in(client, github_settings)
    choose(client, frequency)
    for count, day in enumerate(expected):
        assert written(github_settings)["next_training"] == day
        on(day)
        run_if_due()
        assert len(github_settings.trainings) == count + 1
