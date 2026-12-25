from dataclasses import replace

from fakes import MARKET, SQUAD, FakeChecks, FakeForecasts, FakeModels, FakeProjections
from fastapi.testclient import TestClient
import pytest

from mister.adapters.inbound.api import create_app
from mister.adapters.inbound.main import build_app, use_cases
from mister.application.ports.inbound import PlayerQuery, RankNextRound, RoundPoints
from mister.domain.scoring import Role


@pytest.fixture
def client():
    return TestClient(build_app(FakeForecasts(), FakeModels(), FakeProjections(), FakeChecks()))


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
    assert lautaro["role"] == "A"
    assert body["players"][3]["role"] is None


def test_predictions_can_be_filtered(client):
    by_team = client.get("/predictions", params={"team": "inter", "limit": 1}).json()
    by_name = client.get("/predictions", params={"player": "sommer"}).json()

    assert [p["player_key"] for p in by_team["players"]] == ["p1"]
    assert [p["player_key"] for p in by_name["players"]] == ["p2"]


def test_predictions_by_role(client):
    goalkeepers = client.get("/predictions", params={"role": "P"}).json()

    assert [p["player_key"] for p in goalkeepers["players"]] == ["p2"]


def test_invalid_parameters_are_rejected(client):
    assert client.get("/predictions", params={"limit": 0}).status_code == 422
    assert client.get("/predictions", params={"role": "X"}).status_code == 422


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
    client = TestClient(
        build_app(FakeForecasts(None), FakeModels(None), FakeProjections(None), FakeChecks(None))
    )

    assert client.get("/predictions").status_code == 503
    assert client.get("/models").status_code == 503
    assert client.get("/projections").status_code == 503
    assert client.get("/checks").status_code == 503
    assert client.get("/health").status_code == 200


def test_openapi_documents_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]

    assert set(paths) == {
        "/health",
        "/predictions",
        "/predictions/{player_key}",
        "/projections",
        "/lineup",
        "/auction/prices",
        "/auction/advice",
        "/auction/similar/{player_key}",
        "/models",
        "/checks",
        "/checks/latest",
        "/checks/{round_number}",
    }


class RecordingRanking(RankNextRound):
    def __init__(self):
        self.queries = []

    def execute(self, query):
        self.queries.append(query)
        return RoundPoints(season=2026, round=16, players=[])


def test_the_api_only_turns_parameters_into_a_query():
    ranking = RecordingRanking()
    wired = replace(
        use_cases(FakeForecasts(), FakeModels(), FakeProjections(), FakeChecks()),
        rank_next_round=ranking,
    )
    client = TestClient(create_app(wired))

    body = client.get("/predictions", params={"team": "Inter", "role": "D", "limit": 5}).json()

    assert ranking.queries == [PlayerQuery(team="Inter", role=Role.DEFENDER, limit=5)]
    assert body == {"season": 2026, "round": 16, "players": []}


@pytest.fixture
def squad_client():
    return TestClient(
        build_app(FakeForecasts(SQUAD), FakeModels(), FakeProjections(), FakeChecks())
    )


def test_best_lineup(squad_client):
    keys = [p.player_key for p in SQUAD.players]

    response = squad_client.post("/lineup", json={"players": keys, "formations": ["4-4-2"]})

    assert response.status_code == 200
    body = response.json()
    assert body["formation"] == "4-4-2"
    assert [p["role"] for p in body["starters"]] == ["P"] + ["D"] * 4 + ["C"] * 4 + ["A"] * 2
    assert len(body["bench"]) == len(keys) - 11
    assert body["exp_points"] == pytest.approx(sum(p["exp_points"] for p in body["starters"]))


def test_lineup_errors_name_the_players(squad_client):
    keys = [p.player_key for p in SQUAD.players]

    response = squad_client.post("/lineup", json={"players": [*keys, "nobody"]})

    assert response.status_code == 422
    assert response.json()["players"] == ["nobody"]


def test_lineup_request_is_validated(squad_client):
    keys = [p.player_key for p in SQUAD.players]

    assert squad_client.post("/lineup", json={"players": keys[:5]}).status_code == 422
    assert (
        squad_client.post("/lineup", json={"players": keys, "roles": {"s00": "X"}}).status_code
        == 422
    )
    assert (
        squad_client.post("/lineup", json={"players": keys, "max_per_team": 0}).status_code == 422
    )


def test_rest_of_season_projections(client):
    body = client.get("/projections", params={"role": "A"}).json()

    assert (body["season"], body["from_round"]) == (2026, 16)
    lautaro = body["players"][0]
    assert [p["player_key"] for p in body["players"]] == ["p1", "p3"]
    assert lautaro["matches"] == 20
    assert lautaro["exp_appearances"] == 18.0
    assert lautaro["exp_points"] == pytest.approx(18 * 6 + 11 * 3 + 2 - 1.5 - 0.1)


@pytest.fixture
def market_client():
    return TestClient(
        build_app(FakeForecasts(), FakeModels(), FakeProjections(MARKET), FakeChecks())
    )


def test_auction_prices_with_league_settings(market_client):
    body = market_client.get(
        "/auction/prices", params={"teams": 2, "credits": 100, "role": "A", "limit": 2}
    ).json()

    assert body["league"]["teams"] == 2
    assert body["league"]["budget_forwards"] == 45
    assert [p["player_key"] for p in body["players"]] == ["A00", "A01"]
    assert all(p["low"] <= p["price"] <= p["high"] for p in body["players"])


def test_auction_advice(market_client):
    league = {"teams": 2, "credits": 100}
    body = market_client.post(
        "/auction/advice", json={"league": league, "owned": ["A00"], "credits_left": 70}
    ).json()

    assert [p["player_key"] for p in body["owned"]] == ["A00"]
    assert len(body["buy"]) == 24
    assert body["remaining"] == body["credits_left"] - body["spent"] >= 0
    assert len(body["starters"]) == 11
    assert body["formation"] in {"3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1"}

    error = market_client.post("/auction/advice", json={"league": league, "owned": ["nobody"]})
    assert error.status_code == 422
    assert error.json()["players"] == ["nobody"]
    bad = market_client.post("/auction/advice", json={"league": {"teams": 1}})
    assert bad.status_code == 422
    budgets = {"budget_forwards": 50}
    assert market_client.post("/auction/advice", json={"league": budgets}).status_code == 422
    assert market_client.get("/auction/prices", params=budgets).status_code == 422


def test_cheaper_similar_players(market_client):
    found = market_client.get("/auction/similar/C03", params={"teams": 2, "credits": 100}).json()

    assert len(found) == 5
    assert all(f["player"]["role"] == "C" for f in found)
    assert market_client.get("/auction/similar/nobody").status_code == 404


def test_checks_list_every_round_played_with_its_source(client):
    rounds = client.get("/checks").json()

    assert [(r["round"], r["source"]) for r in rounds] == [(14, "walk-forward"), (15, "live")]
    assert rounds[0]["metrics"]["players"] == 3
    assert rounds[0]["metrics"]["played_accuracy"] == 1.0
    assert "players" not in rounds[0]


def test_a_round_check_compares_expected_and_scored_points(client):
    check = client.get("/checks/15").json()

    lautaro = next(p for p in check["players"] if p["player_key"] == "p1")
    assert lautaro["points"] == 6 + 2 * 3
    assert lautaro["exp_points"] == pytest.approx(0.9 * 6 + 0.5 * 3 + 0.1 - 0.025)
    assert [p["exp_points"] for p in check["players"]] == sorted(
        (p["exp_points"] for p in check["players"]), reverse=True
    )
    assert check["metrics"]["goals"] == 2


def test_the_latest_check_is_the_last_round_played(client):
    assert client.get("/checks/latest").json()["round"] == 15


def test_a_round_not_played_is_not_found(client):
    response = client.get("/checks/30")

    assert response.status_code == 404
    assert response.json() == {"detail": "No check for round 30"}
