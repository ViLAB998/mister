import json

import pandas as pd
import pytest
import synthetic_data

from mister import clean
from mister.domain.roles import lines, role
from mister.domain.scoring import Role
from mister.roles import load_seasons, main, player_roles, recent_starts, summary


def roles_of(system):
    return "".join(str(role(slot, system) or "-") for slot in range(1, 12))


@pytest.mark.parametrize(
    ("system", "expected"),
    [
        ("4-3-3", "PDDDDCCCAAA"),
        ("4-4-2", "PDDDDCCCCAA"),
        ("4-2-3-1", "PDDDDCCCCCA"),
        ("3-5-2", "PDDDDCCCDAA"),
        ("3-4-2-1", "PDDDDCCDCCA"),
        ("5-3-2", "PDDDDDCCCAA"),
    ],
)
def test_slots_follow_the_lines_of_the_system(system, expected):
    assert roles_of(system) == expected


@pytest.mark.parametrize("system", [None, "", "4-4", "4-4-3", "4-x-2", "0-6-4"])
def test_an_unreadable_system_only_tells_the_goalkeeper(system):
    assert lines(system) is None
    assert roles_of(system) == "P----------"


def test_slots_outside_the_eleven_have_no_role():
    assert role(0, "4-3-3") is None
    assert role(12, "4-3-3") is None
    assert role(None, "4-3-3") is None


def slots(*rows):
    return pd.DataFrame(
        [
            {
                "match_id": f"m{i}",
                "season": season,
                "kickoff_utc": pd.Timestamp(f"{season}-10-01", tz="UTC") + pd.Timedelta(days=i),
                "player_key": key,
                "slot": slot,
                "system": system,
            }
            for i, (key, season, slot, system) in enumerate(rows)
        ]
    )


def test_the_role_is_the_most_frequent_among_the_starts():
    starts = recent_starts(
        slots(
            ("p1", 2026, 6, "4-3-3"),
            ("p1", 2026, 6, "4-3-3"),
            ("p1", 2026, 9, "4-3-3"),
            ("p2", 2026, 1, None),
        ),
        seasons=2,
    )

    found = player_roles(starts).set_index("player_key")
    assert found.loc["p1", "role"] == "C"
    assert found.loc["p1", "starts"] == 2
    assert found.loc["p1", "share"] == pytest.approx(0.667)
    assert found.loc["p2", "role"] == "P"


def test_ties_go_to_the_latest_role():
    starts = recent_starts(
        slots(("p1", 2026, 3, "4-3-3"), ("p1", 2026, 9, "4-3-3")),
        seasons=2,
    )

    assert player_roles(starts)["role"].tolist() == ["A"]


def test_only_the_last_seasons_count_and_starts_without_role_are_ignored():
    starts = recent_starts(
        slots(
            ("old", 2023, 1, "4-3-3"),
            ("p1", 2025, 2, "4-3-3"),
            ("p1", 2026, 2, "bad"),
        ),
        seasons=2,
    )

    found = player_roles(starts)
    assert found["player_key"].tolist() == ["p1"]
    report = summary(found, starts)
    assert report["seasons"] == [2025, 2026]
    assert (report["starts"], report["starts_without_role"]) == (2, 1)
    assert report["by_role"] == {"P": 0, "D": 1, "C": 0, "A": 0}


def test_load_seasons(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("roles:\n  seasons: 3\n", encoding="utf-8")

    assert load_seasons(path) == 3
    assert load_seasons(tmp_path / "missing.yaml") == 2


def test_the_stage_finds_the_true_roles_of_the_synthetic_players(tmp_path, monkeypatch):
    leagues = []
    new_league = synthetic_data.new_league

    def remembered(seed):
        leagues.append(new_league(seed))
        return leagues[-1]

    monkeypatch.setattr(synthetic_data, "new_league", remembered)
    synthetic_data.generate(tmp_path / "raw", history_seasons=(2024,), seasons=(2025, 2026))
    raw = tmp_path / "raw"
    clean.main(raw / "goal_api", raw / "datahub", tmp_path / "interim", tmp_path / "cleaning.json")

    main(
        tmp_path / "interim" / "lineup_slots.parquet",
        tmp_path / "params.yaml",
        tmp_path / "roles.parquet",
        tmp_path / "roles.json",
    )

    found = pd.read_parquet(tmp_path / "roles.parquet")
    truth = {player.key: player.role for player in leagues[0].players}
    assert (found["role"] == found["player_key"].map(truth)).all()
    report = json.loads((tmp_path / "roles.json").read_text(encoding="utf-8"))
    assert report["players"] == len(found)
    assert set(report["by_role"]) == {r.value for r in Role}
