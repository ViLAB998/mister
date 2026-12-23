from datetime import date
import json

import pytest

from mister.adapters.outbound.goal_api import RoundStatus
from mister.dataset import (
    download_next_round,
    download_season,
    next_round,
    not_played,
    rounds_to_download,
    season_code,
    season_dir,
    season_over,
    season_window,
)

TODAY = date(2026, 12, 9)


class FakeClient:
    def __init__(self, fixtures, remaining=None):
        self.fixtures = fixtures
        self.requests_made = 0
        self.requests_remaining = remaining
        self.listed = []

    def league_fixtures(self, league_id, date_from, date_to):
        self.requests_made += 1
        self.listed.append((date_from, date_to))
        return self.fixtures

    def fixture(self, fixture_id):
        self.requests_made += 1
        return {"id": fixture_id}


def fixtures_for(rounds, per_round=2, pending_round=None):
    fixtures = []
    for number in rounds:
        fixtures.extend(
            {"id": f"{number}-{i}", "matchRound": str(number), "matchStatus": "FINISHED"}
            for i in range(per_round)
        )
        if number == pending_round:
            fixtures.append(
                {"id": f"{number}-late", "matchRound": str(number), "matchStatus": "POSTPONED"}
            )
    return fixtures


@pytest.mark.parametrize(
    ("start_year", "expected"),
    [(1993, "9394"), (1999, "9900"), (2000, "0001"), (2025, "2526")],
)
def test_season_code(start_year, expected):
    assert season_code(start_year) == expected


def test_season_dir():
    assert season_dir(2021) == "2021-2022"


def test_season_window_stops_at_today_for_the_current_season():
    assert season_window(2021, TODAY) == (date(2021, 7, 1), date(2022, 6, 30))
    assert season_window(2026, TODAY) == (date(2026, 7, 1), TODAY)


def test_season_over():
    assert season_over(2025, TODAY)
    assert not season_over(2026, TODAY)


def test_rounds_to_download():
    status = {
        1: RoundStatus(finished=["a"]),
        2: RoundStatus(finished=["b"], pending=["c"]),
        3: RoundStatus(pending=["d"]),
    }
    assert rounds_to_download(status, over=False) == [1]
    assert rounds_to_download(status, over=True) == [1, 2]
    assert rounds_to_download(status, over=False, rounds=[3]) == [3]


def test_download_season_saves_rounds_and_skips_existing(tmp_path):
    client = FakeClient(fixtures_for([1, 2]))
    (tmp_path / "round_01.json").write_text("[]")

    assert download_season(client, 2021, tmp_path, 900, TODAY)

    assert (tmp_path / "round_01.json").read_text() == "[]"
    saved = json.loads((tmp_path / "round_02.json").read_text())
    assert [m["id"] for m in saved] == ["2-0", "2-1"]
    assert client.requests_made == 3


def test_download_season_keeps_rounds_with_a_stale_entry_in_closed_seasons(tmp_path):
    client = FakeClient(fixtures_for([1], pending_round=1))

    assert download_season(client, 2025, tmp_path, 900, TODAY)

    assert len(json.loads((tmp_path / "round_01.json").read_text())) == 2


def test_download_season_stops_at_the_budget(tmp_path):
    client = FakeClient(fixtures_for([1, 2, 3]))

    assert not download_season(client, 2021, tmp_path, 6, TODAY)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["round_01.json", "round_02.json"]
    assert client.requests_made == 5


def test_download_season_stops_when_the_daily_quota_is_low(tmp_path):
    client = FakeClient(fixtures_for([1]), remaining=1)

    assert not download_season(client, 2021, tmp_path, 900, TODAY)
    assert not (tmp_path / "round_01.json").exists()


def test_download_season_skips_complete_closed_seasons_without_requests(tmp_path):
    for number in range(1, 39):
        (tmp_path / f"round_{number:02d}.json").write_text("[]")
    client = FakeClient(fixtures_for([1]))

    assert download_season(client, 2021, tmp_path, 900, TODAY)
    assert client.requests_made == 0


def test_next_round_skips_rounds_with_a_postponed_match():
    status = {
        1: RoundStatus(finished=["a", "b"], pending=["c"]),
        2: RoundStatus(finished=["d"], pending=["e", "f"]),
        3: RoundStatus(pending=["g", "h", "i"]),
    }

    assert next_round(status) == 2
    assert next_round({1: RoundStatus(finished=["a"])}) is None


def test_download_next_round_saves_the_pending_fixtures(tmp_path):
    fixtures = fixtures_for([14, 15]) + [
        {"id": f"16-{i}", "matchRound": "16", "matchStatus": "SCHEDULED"} for i in range(3)
    ]
    client = FakeClient(fixtures)
    dest = tmp_path / "fixtures" / "next_round.json"

    assert download_next_round(client, 2026, dest) == 16
    saved = json.loads(dest.read_text(encoding="utf-8"))
    assert saved["season"] == 2026
    assert saved["round"] == 16
    assert [fixture["id"] for fixture in saved["fixtures"]] == ["16-0", "16-1", "16-2"]
    assert client.listed == [(date(2026, 7, 1), date(2027, 6, 30))]
    assert client.requests_made == 4
    season = json.loads((tmp_path / "fixtures" / "season.json").read_text(encoding="utf-8"))
    assert season["season"] == 2026
    assert [fixture["id"] for fixture in season["fixtures"]] == ["16-0", "16-1", "16-2"]


def test_the_season_file_keeps_every_fixture_not_played():
    fixtures = [
        *fixtures_for([1], pending_round=1),
        {"id": "2-0", "matchRound": "2", "matchStatus": "SCHEDULED"},
        {"id": "x", "matchRound": "Final", "matchStatus": "SCHEDULED"},
    ]

    assert [fixture["id"] for fixture in not_played(fixtures)] == ["1-late", "2-0"]


def test_download_next_round_at_the_end_of_the_season(tmp_path):
    dest = tmp_path / "next_round.json"

    assert download_next_round(FakeClient(fixtures_for([37, 38])), 2025, dest) is None
    assert not dest.exists()
    assert not dest.with_name("season.json").exists()
