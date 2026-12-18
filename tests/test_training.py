"""Starting a training in the CI from the admin routes, following it, and what its result must pass
to become a Candidate. GitHub is fake: the training itself only runs in the real CI."""

import json

import pytest
from fake_github import REPOSITORY, TOKEN
from test_sign_in import sign_in

import register
from predict import MODELS
from report import write_report


@pytest.fixture
def github_settings(fake_github, monkeypatch):
    monkeypatch.setenv("MODEL_REGISTRY", REPOSITORY)
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    return fake_github


@pytest.fixture
def admin(github_settings, client):
    sign_in(client, github_settings)
    return client


def train(client, *models: str):
    return client.post("/api/admin/trainings", json={"models": models})


def trainings(client) -> list[dict]:
    answer = client.get("/api/admin/trainings")
    assert answer.status_code == 200, answer.text
    return answer.json()


# ---------------------------------------------------------------- starting and following


@pytest.mark.parametrize("models", [["classic"], ["bert"], ["classic", "bert"]])
def test_an_administrator_starts_a_training_of_one_model_or_both(admin, models):
    assert train(admin, *models).status_code == 202
    [training] = trainings(admin)
    assert (training["models"], training["state"]) == (models, "running")


def test_the_order_and_repetition_of_the_models_do_not_matter(admin):
    assert train(admin, "bert", "classic", "bert").status_code == 202
    assert trainings(admin)[0]["models"] == ["classic", "bert"]


@pytest.mark.parametrize("models", [[], ["other"]])
def test_a_training_of_no_known_model_is_refused(admin, github_settings, models):
    assert train(admin, *models).status_code == 400
    assert github_settings.trainings == []


@pytest.mark.parametrize(
    ("status", "conclusion", "state"),
    [
        ("queued", None, "running"),
        ("in_progress", None, "running"),
        ("completed", "success", "succeeded"),
        ("completed", "failure", "failed"),
        ("completed", "timed_out", "failed"),
        ("completed", "cancelled", "failed"),
    ],
)
def test_the_state_of_a_training_comes_with_a_link_to_its_run(admin, github_settings, status, conclusion, state):
    github_settings.add_training("bert", status, conclusion)
    [training] = trainings(admin)
    assert training["state"] == state
    assert training["url"] == f"{github_settings.url}/{REPOSITORY}/actions/runs/1"
    assert training["started_at"] == "2026-12-18T10:00:01Z"


def test_only_the_last_trainings_are_listed_the_most_recent_first(admin, github_settings):
    for _ in range(12):
        github_settings.add_training("classic", "completed", "success")
    dates = [training["started_at"] for training in trainings(admin)]
    assert dates[0] == "2026-12-18T10:00:12Z"
    assert dates == sorted(dates, reverse=True)
    assert len(dates) < 12


def test_visitors_cannot_start_a_training(github_settings, client):
    assert train(client, "classic").status_code == 401
    assert github_settings.trainings == []


def test_starting_a_training_changes_neither_the_registry_nor_what_is_published(admin, github_settings):
    before = github_settings.registry
    train(admin, "classic", "bert")
    assert github_settings.registry == before
    assert github_settings.releases == {}


# ---------------------------------------------------------------- when it cannot start


def test_without_a_token_a_training_is_a_clear_error(admin, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN")
    refused = train(admin, "classic")
    assert refused.status_code == 503
    assert "GITHUB_TOKEN" in refused.json()["error"]


def test_without_a_registry_there_is_no_training(admin, monkeypatch):
    monkeypatch.delenv("MODEL_REGISTRY")
    for refused in (train(admin, "classic"), admin.get("/api/admin/trainings")):
        assert refused.status_code == 503
        assert "MODEL_REGISTRY" in refused.json()["error"]


def test_a_missing_workflow_or_permission_is_a_clear_error(admin, github_settings):
    github_settings.has_workflow = False
    refused = train(admin, "classic")
    assert refused.status_code == 503
    assert "Actions" in refused.json()["error"] and "404" in refused.json()["error"]


def test_an_unconfirmed_start_does_not_invite_to_start_again(admin, github_settings):
    github_settings.down = True
    error = train(admin, "classic").json()["error"]
    assert "pas confirmé" in error and "permission" not in error


def test_github_down_is_a_clear_error(admin, github_settings):
    github_settings.down = True
    for refused in (train(admin, "classic"), admin.get("/api/admin/trainings")):
        assert refused.status_code == 503
        assert "GitHub" in refused.json()["error"]


# ---------------------------------------------------------------- the checks before a Candidate


def test_a_trained_model_becomes_a_candidate_with_its_results(admin, github_settings, small_models):
    small_models.save_small_bert(history=[{"epoch": 1, "train_loss": 0.5}])
    write_report("bert", MODELS["bert"]())
    version = register.register("bert")

    bert = admin.get("/api/admin/registry").json()["models"]["bert"]
    assert bert["published"] is None
    [candidate] = bert["candidates"]
    assert candidate["id"] == version.id
    assert set(candidate["metrics"]) == {"validation", "test"}
    assert candidate["url"] == f"{github_settings.url}/{REPOSITORY}/releases/tag/{version.id}"
    assert candidate["below_target"]  # its weights are random: kept, and flagged
    report = json.loads(github_settings.releases[version.id]["bert_model.report.json"])
    assert report["training"]["history"] == [{"epoch": 1, "train_loss": 0.5}]
    assert "settings" in report["training"]


@pytest.mark.parametrize("drift", [0.5, None])
def test_a_bert_model_whose_numpy_scores_drift_is_not_a_candidate(github_settings, small_models, drift):
    small_models.save_small_bert(numpy_drift=drift)
    write_report("bert", MODELS["bert"]())
    assert_refused(github_settings, "bert", "NumPy")


def test_a_file_too_big_for_the_server_is_not_a_candidate(github_settings, small_models, monkeypatch):
    write_report("classic", MODELS["classic"]())
    monkeypatch.setitem(register.MAX_FILE_BYTES, "classic", 10)
    assert_refused(github_settings, "classic", "MB")


def assert_refused(fake_github, key: str, reason: str) -> None:
    before = fake_github.registry
    with pytest.raises(register.ModelRefused, match=reason):
        register.register(key)
    assert fake_github.registry == before
    assert fake_github.releases == {}
