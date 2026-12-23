from fakes import MARKET, SQUAD, FakeForecasts, FakeModels, FakeProjections
from fastapi.testclient import TestClient
from mcp import Client
import pytest

from mister.adapters.inbound.main import build_app, use_cases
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
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def server(forecasts=None, projections=None):
    return create_mcp(
        use_cases(forecasts or FakeForecasts(), FakeModels(), projections or FakeProjections())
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


def test_the_api_serves_mcp_at_mcp():
    app = build_app(FakeForecasts(), FakeModels(), FakeProjections())
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "test", "version": "1"},
        },
    }
    headers = {"Accept": "application/json, text/event-stream"}

    with TestClient(app, base_url="http://127.0.0.1:8000") as client:
        response = client.post("/mcp", json=initialize, headers=headers)
        assert client.get("/health").json() == {"status": "ok"}

    assert response.status_code == 200
    assert '"name":"Mister"' in response.text.replace(" ", "")
