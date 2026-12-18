"""What anybody can, and can no longer, ask the API."""

import pytest

TITLE = {"title": "How do I parse JSON in C#?"}
BATCH = {"titles": ["How do I parse JSON in C#?"]}


def visitor(ip: str) -> dict:
    """The header the proxy (or the web app, for its visitors) adds to say who is asking."""
    return {"X-Client-IP": ip}


@pytest.mark.parametrize("path", ["/api/train/classic", "/api/train/bert", "/api/download/classic", "/api/download/bert"])
def test_nobody_can_start_a_training_or_a_download_on_the_server(client, path):
    assert client.post(path).status_code == 404


def test_the_presence_of_each_model_is_public(client):
    models = client.get("/api/models").json()
    assert {key: model["status"] for key, model in models.items()} == {"classic": "absent", "bert": "absent"}


@pytest.mark.parametrize(("path", "body", "limit"), [("/predict", TITLE, 30), ("/predict/batch", BATCH, 5)])
def test_predictions_are_limited_per_visitor_and_per_minute(client, small_models, later, path, body, limit):
    busy, other = visitor(f"busy{path}"), visitor(f"other{path}")
    for _ in range(limit):
        assert client.post(path, json=body, headers=busy).status_code == 200

    refused = client.post(path, json=body, headers=busy)
    assert refused.status_code == 429
    assert "Trop de requêtes" in refused.json()["error"]
    assert 1 <= int(refused.headers["retry-after"]) <= 60
    assert client.post(path, json=body, headers=other).status_code == 200

    later(61)
    assert client.post(path, json=body, headers=busy).status_code == 200


def test_changing_address_inside_one_ipv6_network_does_not_escape_the_limit(client, small_models):
    """A subscriber is given a whole /64: billions of addresses."""
    answers = [client.post("/predict/batch", json=BATCH, headers=visitor(f"2001:db8:1:2::{i}")) for i in range(6)]
    assert [answer.status_code for answer in answers] == [200] * 5 + [429]
    assert client.post("/predict/batch", json=BATCH, headers=visitor("2001:db8:1:3::1")).status_code == 200
