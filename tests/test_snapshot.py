import json

import pandas as pd
import pytest

from mister.snapshot import (
    SnapshotParams,
    build_snapshots,
    listings,
    load_params,
    main,
    rosters,
    team_matches,
)


def schedule(n, teams=("A", "B")):
    """n matches between two teams, one week apart, alternating home side."""
    rows = []
    for i in range(n):
        home, away = (teams[0], teams[1]) if i % 2 == 0 else (teams[1], teams[0])
        rows.append(
            {
                "match_id": f"m{i}",
                "season": 2021 if i < n // 2 else 2022,
                "round": i + 1,
                "kickoff_utc": pd.Timestamp("2021-08-21", tz="UTC") + pd.Timedelta(weeks=i),
                "home_team_id": home,
                "away_team_id": away,
            }
        )
    return pd.DataFrame(rows)


def appearance(match, team, player, started=True, minutes=90, goals=0, assists=0, **extra):
    return {
        "match_id": match,
        "team_id": team,
        "player_key": player,
        "player_name": f"Player {player}",
        "started": started,
        "played": minutes > 0 or started,
        "minutes": minutes,
        "goals": goals,
        "assists": assists,
        "yellow_card": extra.get("yellow_card", False),
        "sent_off": extra.get("sent_off", False),
    }


def snapshot(rows, match, player):
    return rows[(rows["match_id"] == match) & (rows["player_key"] == player)].iloc[0]


# ---------------------------------------------------------------- rosters


def test_team_matches_are_numbered_per_team():
    team = team_matches(schedule(3))

    assert len(team) == 6
    assert team[team["team_id"] == "A"]["team_match"].tolist() == [0, 1, 2]
    assert team[team["team_id"] == "A"]["home"].tolist() == [True, False, True]


def test_roster_keeps_players_listed_in_the_last_matches_only():
    matches = schedule(6)
    team = team_matches(matches)
    appearances = pd.DataFrame([appearance("m0", "A", "p1")])

    roster = rosters(listings(appearances, team), team, window=3)

    assert sorted(roster[roster["team_id"] == "A"]["match_id"]) == ["m1", "m2", "m3"]


def test_roster_drops_a_player_listed_by_another_team():
    matches = schedule(4)
    team = team_matches(matches)
    appearances = pd.DataFrame([appearance("m0", "A", "p1"), appearance("m1", "B", "p1")])

    roster = rosters(listings(appearances, team), team, window=10)

    assert set(zip(roster["team_id"], roster["match_id"], strict=True)) == {
        ("A", "m1"),
        ("B", "m2"),
        ("B", "m3"),
    }


# ---------------------------------------------------------------- snapshots


def test_players_not_called_up_stay_in_the_roster_with_zero_outcomes():
    appearances = pd.DataFrame(
        [
            appearance("m0", "A", "p1", goals=1),
            appearance("m1", "A", "p1"),
            appearance("m0", "A", "p2"),
        ]
    )
    rows = build_snapshots(schedule(3), appearances, SnapshotParams(roster_window=10))

    p2 = snapshot(rows, "m1", "p2")
    assert (p2["listed"], p2["played"], p2["minutes"]) == (False, False, 0)
    assert p2["player_name"] == "Player p2"
    assert "m0" not in set(rows["match_id"])  # first listings are not roster rows


def test_features_use_earlier_matches_only():
    appearances = pd.DataFrame(
        [
            appearance("m0", "A", "p1", goals=2),
            appearance("m1", "A", "p1", started=False, minutes=0),
            appearance("m2", "A", "p1", goals=1),
            appearance("m3", "A", "p1", goals=5),
        ]
    )
    rows = build_snapshots(schedule(4), appearances, SnapshotParams(form_windows=[2]))

    m3 = snapshot(rows, "m3", "p1")
    assert m3["goals"] == 5  # target of the match
    assert m3["goals_last2"] == pytest.approx(0.5)  # m1 and m2 only
    assert m3["started_last2"] == pytest.approx(0.5)
    assert m3["history_matches"] == 3
    assert m3["last_started"] == 1.0
    assert m3["career_minutes"] == 180
    assert m3["career_goals_per90"] == pytest.approx(1.5)


def test_season_totals_restart_each_season():
    appearances = pd.DataFrame(
        [appearance(f"m{i}", "A", "p1", goals=1) for i in range(4)]  # seasons: m0-m1, m2-m3
    )
    rows = build_snapshots(schedule(4), appearances, SnapshotParams())

    assert snapshot(rows, "m1", "p1")["season_goals"] == 1
    assert snapshot(rows, "m2", "p1")["season_goals"] == 0
    assert snapshot(rows, "m3", "p1")["season_goals"] == 1
    assert snapshot(rows, "m3", "p1")["career_minutes"] == 270


def test_benched_player_has_low_form_and_days_since_played():
    appearances = pd.DataFrame(
        [appearance("m0", "A", "p1")]
        + [appearance(f"m{i}", "A", "p1", started=False, minutes=0) for i in range(1, 4)]
    )
    rows = build_snapshots(schedule(5), appearances, SnapshotParams(form_windows=[3]))

    m4 = snapshot(rows, "m4", "p1")
    assert m4["played_last3"] == 0.0
    assert m4["days_since_played"] == 28


def test_sending_off_is_visible_in_the_next_match():
    appearances = pd.DataFrame(
        [appearance("m0", "A", "p1"), appearance("m1", "A", "p1", sent_off=True)]
    )
    rows = build_snapshots(schedule(3), appearances, SnapshotParams())

    assert snapshot(rows, "m1", "p1")["last_sent_off"] == 0.0
    assert snapshot(rows, "m2", "p1")["last_sent_off"] == 1.0
    assert snapshot(rows, "m1", "p1")["days_since_played"] == 7


# ---------------------------------------------------------------- stage


def test_load_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("snapshots:\n  roster_window: 5\n  form_windows: [2, 4]\n", encoding="utf-8")

    assert load_params(path) == SnapshotParams(roster_window=5, form_windows=[2, 4])
    assert load_params(tmp_path / "missing.yaml") == SnapshotParams()


def test_main_writes_snapshots_and_report(tmp_path):
    matches = schedule(4)
    matches.to_parquet(tmp_path / "matches.parquet")
    pd.DataFrame(
        [appearance(f"m{i}", "A", "p1") for i in range(4)]
        + [appearance("m0", "B", "p2"), appearance("m2", "B", "p2")]
    ).to_parquet(tmp_path / "appearances.parquet")

    main(
        input_dir=tmp_path,
        output_dir=tmp_path,
        params_path=tmp_path / "params.yaml",
        report_path=tmp_path / "snapshots.json",
    )

    rows = pd.read_parquet(tmp_path / "player_snapshots.parquet")
    report = json.loads((tmp_path / "snapshots.json").read_text(encoding="utf-8"))
    assert len(rows) == 6  # p1: m1-m3, p2: m1-m3
    assert report["share_played_when_listed"] == 1.0
    assert report["share_listed"] == pytest.approx(4 / 6, abs=1e-4)  # p2 not listed in m1 and m3
