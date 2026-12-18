"""Choosing a model: its results, its Tag Suggestions, and what stays in memory."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from small_models import write_reports

import api
import paths

TITLE = "csharp question"


def loaded(client) -> list[str]:
    """The models in memory, as the API tells them."""
    return [key for key, model in client.get("/api/models").json().items() if model["loaded"]]


def move_mtime(key: str, seconds: float) -> None:
    """Make the model file look newer (or older) than it is."""
    moved = paths.MODEL_FILES[key].stat().st_mtime + seconds
    os.utime(paths.MODEL_FILES[key], (moved, moved))


def ask(client, model: str | None = None, **more):
    return client.post("/predict", json={"title": TITLE, **({"model": model} if model else {}), **more})


# ---------------------------------------------------------------- Tag Suggestions


def test_the_classic_model_answers_by_default(client, small_models):
    answer = ask(client)
    assert answer.status_code == 200
    assert answer.json()["key"] == "classic"
    assert answer.json()["name"] == "Classic Model"
    assert answer.json()["tags"][0]["tag"] == "c#"


def test_only_the_requested_model_answers(client, small_models):
    assert ask(client, "bert").json()["key"] == "bert"
    assert loaded(client) == ["bert"]


def test_a_batch_is_answered_by_the_requested_model_only(client, small_models):
    titles = ["csharp question", "pandas question", "pandas"]
    assert client.post("/predict/batch", json={"titles": titles}).json()["key"] == "classic"
    answer = client.post("/predict/batch", json={"titles": titles, "model": "bert"}).json()
    assert answer["key"] == "bert"
    assert len(answer["rows"]) == len(titles)


def test_the_author_threshold_replaces_the_model_s(client, small_models):
    own = ask(client).json()
    assert own["threshold"] == own["model_threshold"] == 0.5
    chosen = ask(client, threshold=1).json()
    assert (chosen["threshold"], chosen["model_threshold"]) == (1, 0.5)
    assert not any(tag["suggested"] for tag in chosen["tags"])


@pytest.mark.parametrize(("path", "body"), [("/predict", {"title": TITLE}), ("/predict/batch", {"titles": [TITLE]})])
def test_an_unknown_or_unavailable_model_is_a_clear_error(client, path, body):
    unknown = client.post(path, json={**body, "model": "gpt"})
    assert unknown.status_code == 400
    assert "classic" in unknown.json()["error"] and "bert" in unknown.json()["error"]

    unavailable = client.post(path, json={**body, "model": "bert"})
    assert unavailable.status_code == 503
    assert "BERT Model" in unavailable.json()["error"]


def test_the_size_of_a_batch_is_limited(client, small_models):
    assert client.post("/predict/batch", json={"titles": [TITLE] * 1000}).status_code == 200
    assert client.post("/predict/batch", json={"titles": [TITLE] * 1001}).status_code == 400


def test_the_length_of_a_title_is_limited(client, small_models):
    assert ask(client, title="a" * 1000).status_code == 200
    assert ask(client, title="a" * 1001).status_code == 400
    assert client.post("/predict/batch", json={"titles": [TITLE, "a" * 1001]}).status_code == 400


def test_an_unreadable_model_is_a_clear_error_and_the_other_still_answers(client, small_models):
    paths.MODEL_FILES["bert"].write_bytes(b"not a model")
    refused = ask(client, "bert")
    assert refused.status_code == 503
    assert "BERT Model" in refused.json()["error"]
    assert ask(client, "classic").status_code == 200


def test_predictions_waiting_for_their_turn_do_not_block_the_rest(client, small_models):
    def one(i: int) -> int:
        return client.post("/predict", json={"title": TITLE}, headers={"X-Client-IP": f"crowd-{i}"}).status_code

    with ThreadPoolExecutor(60) as crowd:
        with api.published.store.use("classic"):  # a long prediction
            answers = [crowd.submit(one, i) for i in range(60)]
            while sum(answer.done() for answer in answers) < 60 - 10:  # refused at once: too many are waiting
                time.sleep(0.01)
            assert client.get("/api/models").status_code == 200
        statuses = sorted(answer.result() for answer in answers)
    assert statuses == [200] * 10 + [503] * 50


# ---------------------------------------------------------------- memory


def test_asking_for_the_other_model_releases_the_first(client, small_models):
    for model in ("classic", "bert", "classic"):
        assert ask(client, model).status_code == 200
        assert loaded(client) == [model]


def test_a_setting_keeps_both_models(client, small_models, monkeypatch):
    monkeypatch.setenv("MAX_LOADED_MODELS", "2")
    ask(client, "classic")
    ask(client, "bert")
    assert loaded(client) == ["classic", "bert"]


def test_an_unavailable_model_does_not_release_the_one_in_memory(client, small_models):
    ask(client, "classic")
    paths.MODEL_FILES["bert"].unlink()
    assert ask(client, "bert").status_code == 503
    assert loaded(client) == ["classic"]


def test_a_new_model_file_is_served_without_a_restart(client, small_models):
    assert ask(client).json()["model_threshold"] == 0.5
    small_models.save_small_classic(confidence_threshold=0.6)
    move_mtime("classic", 100)
    assert ask(client).json()["model_threshold"] == 0.6


# ---------------------------------------------------------------- results


def test_the_results_of_each_model_are_public_and_load_none(client, small_models):
    write_reports()
    models = client.get("/api/models").json()

    assert [models[key]["name"] for key in ("classic", "bert")] == ["Classic Model", "BERT Model"]
    assert [models[key]["precision_target"] for key in ("classic", "bert")] == [0.85, 0.75]
    assert [models[key]["trained_at"][:10] for key in ("classic", "bert")] == ["2026-12-01", "2026-12-18"]
    assert models["classic"]["precision"] == 1
    assert models["classic"]["coverage"] == 1
    for key in models:
        stats = client.get(f"/api/stats/{key}")
        assert stats.status_code == 200
        assert stats.json()["metrics"]["test"]["n_posts"] == 12
        assert stats.json()["threshold_curve"]
        assert stats.json()["training"]["trained_at"] == models[key]["trained_at"]
    assert loaded(client) == []


def test_a_model_without_a_report_answers_but_shows_no_results(client, small_models):
    model = client.get("/api/models").json()["classic"]
    assert model["status"] == "present"
    assert model["precision"] is None
    stats = client.get("/api/stats/classic")
    assert stats.status_code == 404
    assert "report.py" in stats.json()["error"]
    assert ask(client).status_code == 200


def test_the_report_of_a_replaced_model_is_not_shown(client, small_models):
    write_reports()
    move_mtime("classic", 100)
    assert client.get("/api/models").json()["classic"]["precision"] is None
    assert client.get("/api/stats/classic").status_code == 404


def test_the_report_of_another_model_is_not_shown_for_an_older_file(client, small_models):
    write_reports()
    with paths.MODEL_FILES["classic"].open("ab") as file:
        file.write(b"another model")
    move_mtime("classic", -1000)
    assert client.get("/api/stats/classic").status_code == 404


def test_the_results_of_an_absent_model_are_refused(client):
    assert client.get("/api/models").json()["bert"]["status"] == "absent"
    assert client.get("/api/stats/bert").status_code == 404
