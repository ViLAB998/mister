from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
import os
from typing import Any

import requests

BASE_URL = "https://api.goal-api.com/v1"
SERIE_A_ID = "cmr77dvpd006yrx06zig7907g"
PAGE_SIZE = 100
FINISHED = "FINISHED"


class GoalApiError(RuntimeError):
    pass

@dataclass
class RoundStatus:

    finished: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return bool(self.finished) and not self.pending


def rounds_status(fixtures: list[dict[str, Any]]) -> dict[int, RoundStatus]:
    rounds: dict[int, RoundStatus] = defaultdict(RoundStatus)
    for fixture in fixtures:
        round_label = str(fixture.get("matchRound") or "")
        if not round_label.isdigit():
            continue
        status = rounds[int(round_label)]
        if fixture["matchStatus"] == FINISHED:
            status.finished.append(fixture["id"])
        else:
            status.pending.append(fixture["id"])
    return dict(sorted(rounds.items()))


class GoalApiClient:

    def __init__(self, api_key: str | None = None, session: requests.Session | None = None):
        api_key = api_key or os.environ.get("GOAL_API_KEY")
        if not api_key:
            raise GoalApiError("GOAL_API_KEY is not set: add it to the .env file")
        self.session = session or requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        self.requests_made = 0
        self.requests_remaining: int | None = None

    def get(self, path: str, **params: Any) -> dict[str, Any]:
        response = self.session.get(f"{BASE_URL}{path}", params=params, timeout=30)
        response.raise_for_status()
        self.requests_made += 1
        remaining = response.headers.get("x-ratelimit-remaining")
        if remaining is not None:
            self.requests_remaining = int(remaining)
        payload = response.json()
        if payload.get("success") is False:
            raise GoalApiError(f"{path}: {payload}")
        return payload

    def league_fixtures(
        self, league_id: str, date_from: date, date_to: date
    ) -> list[dict[str, Any]]:
        fixtures: list[dict[str, Any]] = []
        offset = 0
        while True:
            payload = self.get(
                f"/leagues/{league_id}/fixtures",
                **{
                    "from": date_from.isoformat(),
                    "to": date_to.isoformat(),
                    "limit": PAGE_SIZE,
                    "offset": offset,
                },
            )
            fixtures += payload["data"]
            if not payload.get("pagination", {}).get("hasMore"):
                return fixtures
            offset += PAGE_SIZE

    def fixture(self, fixture_id: str) -> dict[str, Any]:
        return self.get(f"/fixtures/{fixture_id}")["data"]