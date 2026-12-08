from datetime import date

import pytest

from mister.adapters.outbound.goal_api import GoalApiClient, GoalApiError, rounds_status


class FakeResponse:
    def __init__(self, payload, remaining="990"):
        self._payload = payload
        self.headers = {"x-ratelimit-remaining": remaining}

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class FakeSession:
    """Returns the queued payloads in order and records the calls."""

    def __init__(self, *payloads):
        self.headers = {}
        self.payloads = list(payloads)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return FakeResponse(self.payloads.pop(0))


def fixture(fixture_id, round_number, status="FINISHED"):
    return {"id": fixture_id, "matchRound": str(round_number), "matchStatus": status}


def test_rounds_status_separates_finished_and_pending():
    fixtures = [
        fixture("a", 12),
        fixture("b", 12),
        fixture("c", 13),
        fixture("d", 13, status="SCHEDULED"),
        {"id": "e", "matchRound": None, "matchStatus": "FINISHED"},
    ]

    rounds = rounds_status(fixtures)

    assert list(rounds) == [12, 13]
    assert rounds[12].complete
    assert not rounds[13].complete
    assert rounds[13].finished == ["c"]
    assert rounds[13].pending == ["d"]


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("GOAL_API_KEY", raising=False)
    with pytest.raises(GoalApiError):
        GoalApiClient()


def test_unsuccessful_payload_raises():
    session = FakeSession({"success": False, "error": "Invalid API key"})
    client = GoalApiClient(api_key="test", session=session)
    with pytest.raises(GoalApiError, match="Invalid API key"):
        client.fixture("x")


def test_league_fixtures_follows_pagination():
    session = FakeSession(
        {"success": True, "data": [fixture("a", 1)], "pagination": {"hasMore": True}},
        {"success": True, "data": [fixture("b", 1)], "pagination": {"hasMore": False}},
    )
    client = GoalApiClient(api_key="test", session=session)

    fixtures = client.league_fixtures("serie-a", date(2026, 7, 1), date(2026, 12, 5))

    assert [f["id"] for f in fixtures] == ["a", "b"]
    assert client.requests_made == 2
    assert client.requests_remaining == 990
    assert session.calls[1][1]["offset"] == 100
    assert session.calls[0][1]["from"] == "2026-07-01"
    assert session.headers["Authorization"] == "Bearer test"
