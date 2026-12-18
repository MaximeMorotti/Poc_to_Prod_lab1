"""Publishing a Candidate and going back, with the registry and the Model Versions in (a fake) GitHub."""

import hashlib
import json
import shutil
from contextlib import contextmanager

import pytest
from fake_github import REPOSITORY, TOKEN
from fastapi.testclient import TestClient
from test_sign_in import sign_in

import api
import paths
import registry as registries
from predict import MODELS
from published import PublishedModels
from register import register
from report import write_report

V1, V2, WEAK = "classic-20261201-100000", "classic-20261202-100000", "classic-20261203-100000"
BERT = "bert-20261218-100000"
# Each version of the Classic Model is recognised by its Confidence Threshold.
THRESHOLDS = {V1: 0.5, V2: 0.6, WEAK: 0.0}  # at 0 every Tag is suggested: half of them are wrong


@pytest.fixture
def in_github(fake_github, small_models, monkeypatch):
    """GitHub holds V1 and BERT, published, and two Candidates: V2 and WEAK. Nothing is on the server."""
    monkeypatch.setenv("MODEL_REGISTRY", REPOSITORY)
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    write_report("bert", MODELS["bert"]())
    register("bert")  # its weights are random, so it is below its Precision Target
    registries.update(lambda registry: registries.publish(registry, BERT, confirmed=True), "first BERT Model")
    for day, (version, threshold) in enumerate(THRESHOLDS.items(), start=1):
        small_models.save_small_classic(threshold, f"2026-12-{day:02}")
        write_report("classic", MODELS["classic"]())
        assert register("classic", publish=version == V1).id == version
    for file in paths.MODEL_FILES.values():
        file.unlink()
        file.with_suffix(".report.json").unlink()
    return fake_github


@pytest.fixture
def admin(in_github, client):
    """The browser of a signed-in Administrator."""
    sign_in(client, in_github)
    return client


@contextmanager
def restarted(monkeypatch, *, wiped: bool):
    """Another start of the app; `wiped`: on an empty disk, as on Render."""
    if wiped:
        shutil.rmtree(paths.VERSIONS_DIR, ignore_errors=True)
    monkeypatch.setattr(api, "published", PublishedModels())
    with TestClient(api.app) as browser:
        yield browser


def publish(client, version: str, **more):
    return client.post("/api/admin/publish", json={"version": version, **more})


def roll_back(client, version: str):
    return client.post("/api/admin/rollback", json={"version": version})


def ask(client, model: str = "classic"):
    return client.post("/predict", json={"title": "csharp question", "model": model})


def assert_served(client, version: str) -> None:
    """Predictions, results and statistics all come from this version."""
    answer = ask(client)
    assert answer.status_code == 200, answer.text
    assert answer.json()["model_threshold"] == THRESHOLDS[version]
    assert client.get("/api/models").json()["classic"]["version"] == version
    assert client.get("/api/stats/classic").json()["threshold"] == THRESHOLDS[version]


def registry_of(fake_github) -> dict:
    return json.loads(fake_github.registry)


# ---------------------------------------------------------------- publishing and going back


def test_a_registered_model_is_a_candidate_that_authors_do_not_get(admin):
    state = admin.get("/api/admin/registry").json()
    classic = state["models"]["classic"]
    assert state["problem"] is None
    assert (classic["published"]["id"], classic["serving"], classic["previous"]) == (V1, V1, None)
    assert [candidate["id"] for candidate in classic["candidates"]] == [WEAK, V2]
    assert [candidate["below_target"] for candidate in classic["candidates"]] == [True, False]
    assert classic["candidates"][1]["metrics"]["test"]["precision"] == 1
    assert_served(admin, V1)


def test_a_published_candidate_is_served_without_a_restart_with_its_own_results(admin):
    assert_served(admin, V1)
    answer = publish(admin, V2)
    assert answer.status_code == 200
    classic = answer.json()["models"]["classic"]
    assert (classic["published"]["id"], classic["previous"]["id"], classic["serving"]) == (V2, V1, V2)
    assert_served(admin, V2)
    assert admin.get("/api/models").json()["classic"]["trained_at"].startswith("2026-12-02")
    assert admin.get("/api/models").json()["bert"]["version"] == BERT


def test_going_back_serves_the_previous_version(admin):
    publish(admin, V2)
    assert roll_back(admin, V1).status_code == 200
    assert_served(admin, V1)


def test_clicking_twice_on_go_back_does_not_bring_the_bad_version_back(admin):
    publish(admin, V2)
    roll_back(admin, V1)
    assert roll_back(admin, V1).status_code == 409
    assert_served(admin, V1)


def test_without_a_previous_version_there_is_nothing_to_go_back_to(admin):
    assert roll_back(admin, V2).status_code == 409
    assert_served(admin, V1)


def test_a_candidate_below_its_precision_target_needs_an_explicit_confirmation(admin):
    refused = publish(admin, WEAK)
    assert refused.status_code == 409
    assert "Precision Target" in refused.json()["error"]
    assert_served(admin, V1)

    assert publish(admin, WEAK, confirm_below_target=True).status_code == 200
    assert_served(admin, WEAK)


def test_an_unknown_or_already_published_version_is_refused(admin):
    assert publish(admin, "classic-unknown").status_code == 404
    assert publish(admin, V1).status_code == 409
    assert_served(admin, V1)


def test_visitors_cannot_publish_nor_go_back(in_github, client):
    assert publish(client, V2).status_code == 401
    assert roll_back(client, V1).status_code == 401
    assert_served(client, V1)


def test_publishing_without_a_token_is_a_clear_error(admin, monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN")
    refused = publish(admin, V2)
    assert refused.status_code == 503
    assert "GITHUB_TOKEN" in refused.json()["error"]
    assert_served(admin, V1)


def test_a_server_without_a_registry_says_so(client, fake_github, small_models):
    sign_in(client, fake_github)
    assert "MODEL_REGISTRY" in client.get("/api/admin/registry").json()["error"]
    assert publish(client, V2).status_code == 503
    assert ask(client).status_code == 200


# ---------------------------------------------------------------- files that are not the expected ones


@pytest.fixture
def opened(monkeypatch) -> list[str]:
    """The versions whose file was opened."""
    versions = []
    load = MODELS["classic"]

    def spy(path):
        versions.append(path.parent.name)
        return load(path)

    monkeypatch.setitem(MODELS, "classic", spy)
    return versions


@pytest.mark.parametrize("name", ["classic_model.joblib", "classic_model.report.json"])
@pytest.mark.parametrize("change", [lambda content: content[:-1] + b"?", lambda content: content + b"?", lambda content: b""])
def test_a_file_with_another_fingerprint_is_never_opened(in_github, opened, admin, name, change):
    in_github.releases[V2][name] = change(in_github.releases[V2][name])
    refused = publish(admin, V2)
    assert refused.status_code == 502
    assert "empreinte" in refused.json()["error"]
    assert V2 not in opened
    assert registry_of(in_github)["models"]["classic"]["published"] == V1
    assert_served(admin, V1)


def test_a_file_altered_on_the_server_is_never_opened(admin, opened):
    ask(admin, "bert")  # releases the Classic Model
    file = paths.VERSIONS_DIR / V1 / "classic_model.joblib"
    file.write_bytes(file.read_bytes() + b"?")
    opened.clear()
    assert ask(admin).status_code == 503
    assert opened == []
    assert ask(admin, "bert").status_code == 200


@pytest.mark.parametrize("altered", ["classic_model.joblib", "report.json"])
def test_a_file_altered_on_the_server_is_neither_shown_nor_sent_then_repaired(admin, altered):
    ask(admin, "bert")
    file = paths.VERSIONS_DIR / V1 / altered
    file.write_bytes(file.read_bytes()[:-1])
    if altered == "report.json":
        assert admin.get("/api/models").json()["classic"]["precision"] is None
        assert admin.get("/api/stats/classic").status_code == 404
    else:
        assert admin.get("/api/models/classic/download").status_code == 503
    api.published.sync(thorough=True)  # what the app does every 5 minutes
    assert_served(admin, V1)
    assert admin.get("/api/models/classic/download").status_code == 200


def test_a_version_repaired_in_github_ends_up_served(in_github, admin):
    good = in_github.releases[V2]["classic_model.joblib"]
    in_github.releases[V2]["classic_model.joblib"] = good + b"?"
    assert publish(admin, V2).status_code == 502
    registries.update(lambda registry: registries.publish(registry, V2, False), "from elsewhere")
    assert "empreinte" in admin.get("/api/admin/registry").json()["models"]["classic"]["problem"]
    in_github.releases[V2]["classic_model.joblib"] = good
    api.published.sync(thorough=True)
    assert admin.get("/api/admin/registry").json()["models"]["classic"]["problem"] is None
    assert_served(admin, V2)


def test_a_version_that_does_not_load_is_not_published(in_github, admin):
    in_github.releases[V2]["classic_model.joblib"] = content = b"not a model"
    registry = registry_of(in_github)
    registry["versions"][V2]["file"].update(sha256=hashlib.sha256(content).hexdigest(), bytes=len(content))
    in_github.registry = json.dumps(registry).encode()
    assert publish(admin, V2).status_code == 502
    assert registry_of(in_github)["models"]["classic"]["published"] == V1
    assert_served(admin, V1)


def test_a_version_published_elsewhere_with_a_wrong_file_leaves_the_one_in_service(in_github, admin):
    in_github.releases[V2]["classic_model.joblib"] += b"?"
    registries.update(lambda registry: registries.publish(registry, V2, False), "from elsewhere")
    for _ in range(2):
        classic = admin.get("/api/admin/registry").json()["models"]["classic"]
        assert (classic["published"]["id"], classic["serving"]) == (V2, V1)
        assert "empreinte" in classic["problem"]
    assert_served(admin, V1)


# ---------------------------------------------------------------- GitHub unavailable


def test_the_app_keeps_its_last_known_state_while_github_is_down(in_github, admin):
    publish(admin, V2)
    in_github.down = True
    assert_served(admin, V2)
    assert ask(admin, "bert").status_code == 200
    state = admin.get("/api/admin/registry")
    assert state.status_code == 200
    assert state.json()["problem"]
    assert state.json()["models"]["classic"]["published"]["id"] == V2

    for refused in (publish(admin, WEAK, confirm_below_target=True), roll_back(admin, V1)):
        assert refused.status_code == 503
        assert "GitHub" in refused.json()["error"]
    assert_served(admin, V2)


def test_github_failing_in_the_middle_of_a_publication_leaves_the_version_in_service(in_github, admin):
    in_github.before_write = lambda: setattr(in_github, "down", True)
    assert publish(admin, V2).status_code == 503
    assert_served(admin, V1)


def test_an_outdated_answer_of_github_does_not_undo_a_publication(in_github, admin, later):
    before = in_github.registry
    publish(admin, V2)
    in_github.registry = before
    assert admin.get("/api/admin/registry").json()["models"]["classic"]["published"]["id"] == V2
    assert_served(admin, V2)
    later(120)  # it is no longer a late answer: somebody put the old registry back
    admin.get("/api/admin/registry")
    assert_served(admin, V1)


@pytest.mark.parametrize("content", [b'{"versions": []}', b"{}", b""])
def test_an_unreadable_registry_leaves_the_versions_in_service(in_github, admin, content):
    in_github.registry = content
    assert admin.get("/api/admin/registry").json()["problem"]
    assert_served(admin, V1)


# ---------------------------------------------------------------- simultaneous changes


def test_two_simultaneous_changes_are_both_kept(in_github, admin):
    """The training CI adds a Candidate while an Administrator publishes."""
    new = registries.fetch().version(V2).model_copy(update={"id": "classic-20261219-100000"})
    in_github.before_write = lambda: registries.update(lambda registry: registries.add(registry, new), "from the CI")
    assert publish(admin, V2).status_code == 200
    assert in_github.commits[-2:] == ["from the CI", f"Publish {V2}"]
    after = registry_of(in_github)
    assert new.id in after["versions"]
    assert after["models"]["classic"]["published"] == V2


def test_a_change_made_impossible_by_a_simultaneous_one_is_refused(in_github, admin):
    publish(admin, V2)
    in_github.before_write = lambda: registries.update(lambda registry: registries.roll_back(registry, V1), "elsewhere")
    assert roll_back(admin, V1).status_code == 409
    assert registry_of(in_github)["models"]["classic"] == {"published": V1, "previous": V2}


def test_what_this_version_of_the_app_does_not_know_stays_in_the_registry(in_github, admin):
    registry = registry_of(in_github)
    registry["training_frequency"] = "weekly"
    in_github.registry = json.dumps(registry).encode()
    publish(admin, V2)
    assert registry_of(in_github)["training_frequency"] == "weekly"


# ---------------------------------------------------------------- restarts


def test_after_a_restart_on_an_empty_disk_the_published_versions_are_served(admin, monkeypatch):
    publish(admin, V2)
    with restarted(monkeypatch, wiped=True) as client:
        assert_served(client, V2)
        assert ask(client, "bert").status_code == 200


def test_a_restart_without_github_serves_the_last_known_versions(in_github, admin, monkeypatch):
    publish(admin, V2)
    in_github.down = True
    with restarted(monkeypatch, wiped=False) as client:
        assert_served(client, V2)


def test_a_restart_without_github_does_not_open_a_file_altered_meanwhile(in_github, admin, opened, monkeypatch):
    (paths.VERSIONS_DIR / V1 / "classic_model.joblib").write_bytes(b"altered")
    in_github.down = True
    opened.clear()
    with restarted(monkeypatch, wiped=False) as client:
        assert ask(client).status_code == 503
        assert ask(client, "bert").status_code == 200
    assert opened == []


def test_a_restart_repairs_an_altered_file(admin, monkeypatch):
    (paths.VERSIONS_DIR / V1 / "classic_model.joblib").write_bytes(b"altered")
    with restarted(monkeypatch, wiped=False) as client:
        assert_served(client, V1)


# ---------------------------------------------------------------- download


def test_an_author_downloads_each_published_version(in_github, client):
    for key, version, name in (("classic", V1, "classic_model.joblib"), ("bert", BERT, "bert_model.npz")):
        answer = client.get(f"/api/models/{key}/download")
        assert answer.status_code == 200
        assert answer.content == in_github.releases[version][name]
        assert version in answer.headers["content-disposition"]


def test_the_download_follows_the_publication(in_github, admin):
    publish(admin, V2)
    assert admin.get("/api/models/classic/download").content == in_github.releases[V2]["classic_model.joblib"]


def test_a_model_that_is_not_on_the_server_cannot_be_downloaded(client):
    assert client.get("/api/models/classic/download").status_code == 503


def test_downloads_are_limited_per_visitor(in_github, client):
    statuses = [client.get("/api/models/bert/download").status_code for _ in range(6)]
    assert statuses == [200] * 5 + [429]
