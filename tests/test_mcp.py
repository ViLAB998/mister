from fakes import MARKET, SQUAD, FakeChecks, FakeForecasts, FakeModels, FakeProjections
from fastapi.testclient import TestClient
from mcp import Client
import pytest

from mister.adapters.inbound.main import build_app, public_hosts, use_cases
from mister.adapters.inbound.mcp_server import create_mcp

TOOLS = {
    "next_round_predictions",
    "player_forecast",
    "season_projections",
    "best_lineup",
    "auction_prices",
    "auction_advice",
    "similar_players",
    "champion_models",
    "prediction_checks",
    "round_check",
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def server(forecasts=None, projections=None):
    return create_mcp(
        use_cases(
            forecasts or FakeForecasts(),
            FakeModels(),
            projections or FakeProjections(),
            FakeChecks(),
        )
    )


async def call(mcp, tool, arguments=None):
    async with Client(mcp) as client:
        return await client.call_tool(tool, arguments or {})


@pytest.mark.anyio
async def test_every_use_case_is_a_read_only_tool():
    async with Client(server()) as client:
        tools = (await client.list_tools()).tools

    assert {tool.name for tool in tools} == TOOLS
    assert all(tool.description for tool in tools)
    assert all(tool.annotations.read_only_hint for tool in tools)


@pytest.mark.anyio
async def test_next_round_predictions():
    result = await call(server(), "next_round_predictions", {"team": "inter", "limit": 1})

    assert not result.is_error
    players = result.structured_content["players"]
    assert [p["player_key"] for p in players] == ["p1"]


@pytest.mark.anyio
async def test_best_lineup_and_its_errors():
    keys = [p.player_key for p in SQUAD.players]
    mcp = server(forecasts=FakeForecasts(SQUAD))

    lineup = await call(mcp, "best_lineup", {"players": keys, "formations": ["4-4-2"]})
    assert lineup.structured_content["formation"] == "4-4-2"

    unknown = await call(mcp, "best_lineup", {"players": [*keys, "nobody"]})
    assert unknown.is_error
    assert "nobody" in unknown.content[0].text

    short = await call(mcp, "best_lineup", {"players": keys[:3]})
    assert short.is_error


@pytest.mark.anyio
async def test_auction_tools():
    mcp = server(projections=FakeProjections(MARKET))
    league = {"teams": 2, "credits": 100}

    prices = await call(mcp, "auction_prices", {"role": "A", "limit": 2, "league": league})
    assert [p["player_key"] for p in prices.structured_content["players"]] == ["A00", "A01"]

    advice = await call(mcp, "auction_advice", {"league": league})
    assert len(advice.structured_content["buy"]) == 25

    similar = await call(mcp, "similar_players", {"player_key": "C03", "league": league})
    assert len(similar.structured_content["result"]) == 5

    wrong = await call(mcp, "auction_prices", {"league": {"budget_forwards": 50}})
    assert wrong.is_error


@pytest.mark.anyio
async def test_missing_data_is_a_tool_error():
    result = await call(server(forecasts=FakeForecasts(None)), "next_round_predictions")

    assert result.is_error
    assert "No predictions yet" in result.content[0].text


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}
HEADERS = {"Accept": "application/json, text/event-stream"}


def initialize(base_url, public_hosts=(), origin=None):
    app = build_app(FakeForecasts(), FakeModels(), FakeProjections(), FakeChecks(), public_hosts)
    headers = HEADERS | ({"Origin": origin} if origin else {})
    with TestClient(app, base_url=base_url) as client:
        return client.post("/mcp", json=INITIALIZE, headers=headers)


def test_the_api_serves_mcp_at_mcp():
    app = build_app(FakeForecasts(), FakeModels(), FakeProjections(), FakeChecks())

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post("/mcp", json=INITIALIZE, headers=HEADERS)
        assert client.get("/health").json() == {"status": "ok"}

    assert response.status_code == 200
    assert '"name":"Mister"' in response.text.replace(" ", "")


@pytest.mark.anyio
async def test_the_checks_say_how_the_predictions_did():
    summary = await call(server(), "prediction_checks")
    detail = await call(server(), "round_check", {"round_number": 14, "limit": 2})

    rounds = summary.structured_content["result"]
    assert [(r["round"], r["source"]) for r in rounds] == [(14, "walk-forward"), (15, "live")]
    assert detail.structured_content["round"] == 14
    assert len(detail.structured_content["players"]) == 2


@pytest.mark.anyio
async def test_a_round_not_played_is_a_tool_error():
    result = await call(server(), "round_check", {"round_number": 30})

    assert result.is_error
    assert "No check for round 30" in result.content[0].text


def test_the_public_host_reaches_the_mcp_server():
    response = initialize(
        "https://mister.onrender.com", ["mister.onrender.com"], "https://mister.onrender.com"
    )

    assert response.status_code == 200


def test_an_unknown_host_is_refused():
    assert initialize("https://elsewhere.example.com", ["mister.onrender.com"]).status_code == 421


def test_an_unknown_origin_is_refused():
    response = initialize(
        "https://mister.onrender.com", ["mister.onrender.com"], "https://evil.example.com"
    )

    assert response.status_code == 403


def test_public_hosts_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("PUBLIC_HOSTS", " mister.onrender.com, mister.example.org ,")

    assert public_hosts() == ["mister.onrender.com", "mister.example.org"]
