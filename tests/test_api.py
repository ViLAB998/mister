from fakes import FakeForecasts, FakeModels
from fastapi.testclient import TestClient
import pytest

from mister.adapters.inbound.api import create_app


@pytest.fixture
def client():
    return TestClient(create_app(FakeForecasts(), FakeModels()))


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predictions_for_the_next_round(client):
    response = client.get("/predictions")

    assert response.status_code == 200
    body = response.json()
    assert (body["season"], body["round"]) == (2026, 16)
    assert [p["player_key"] for p in body["players"]] == ["p1", "p3", "p2", "p4"]
    lautaro = body["players"][0]
    assert lautaro["team"] == "Inter"
    assert lautaro["opponent"] == "Lecce"
    assert lautaro["kickoff"] == "2026-12-21T19:45:00Z"
    assert lautaro["exp_points"] > lautaro["exp_points_goalkeeper"]


def test_predictions_can_be_filtered(client):
    by_team = client.get("/predictions", params={"team": "inter", "limit": 1}).json()
    by_name = client.get("/predictions", params={"player": "sommer"}).json()

    assert [p["player_key"] for p in by_team["players"]] == ["p1"]
    assert [p["player_key"] for p in by_name["players"]] == ["p2"]


def test_invalid_limit_is_rejected(client):
    assert client.get("/predictions", params={"limit": 0}).status_code == 422


def test_single_player(client):
    assert client.get("/predictions/p3").json()["name"] == "Nikola Krstović"
    missing = client.get("/predictions/nobody")
    assert missing.status_code == 404
    assert "nobody" in missing.json()["detail"]


def test_models(client):
    models = client.get("/models").json()

    assert [m["target"] for m in models] == ["played", "sent_off"]
    assert models[0] == {
        "target": "played",
        "model": "lightgbm",
        "version": "2",
        "skill": 0.5129,
        "score": 0.12183,
        "rows": 126152,
        "seasons": "2021-2026",
    }


def test_missing_data_is_a_503():
    client = TestClient(create_app(FakeForecasts(None), FakeModels(None)))

    assert client.get("/predictions").status_code == 503
    assert client.get("/models").status_code == 503
    assert client.get("/health").status_code == 200


def test_openapi_documents_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert set(paths) == {"/health", "/predictions", "/predictions/{player_key}", "/models"}
