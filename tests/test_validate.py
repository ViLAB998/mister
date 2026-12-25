import json
import shutil

import pandas as pd
import pytest
import typer

from mister.validate import (
    checks,
    events_table,
    formations_table,
    lineups_table,
    main,
    matches_table,
    rounds_table,
    starters_table,
    tables,
    validate,
)


@pytest.fixture
def raw(pipeline, tmp_path):
    shutil.copytree(pipeline / "raw", tmp_path / "raw")
    return tmp_path / "raw"


def first_round(raw):
    return next(iter(sorted((raw / "goal_api").glob("*/round_01.json"))))


def edit_first_match(raw, change):
    path = first_round(raw)
    matches = json.loads(path.read_text(encoding="utf-8"))
    change(matches)
    path.write_text(json.dumps(matches), encoding="utf-8")


def run(raw, tmp_path):
    report_path = tmp_path / "validation.json"
    main(raw / "goal_api", raw / "datahub", report_path)
    return json.loads(report_path.read_text(encoding="utf-8"))


def test_the_synthetic_data_meets_every_expectation(raw, tmp_path):
    report = run(raw, tmp_path)

    assert report["failed"] == []
    assert report["warnings"] == []
    assert report["tables"]["matches"]["rows"] == 168
    assert all(
        check["success"]
        for table in report["tables"].values()
        for check in table["checks"].values()
    )


def test_a_match_against_itself_stops_the_pipeline(raw, tmp_path):
    def same_teams(matches):
        matches[0]["awayTeamId"] = matches[0]["homeTeamId"]

    edit_first_match(raw, same_teams)

    with pytest.raises(typer.Exit) as stopped:
        run(raw, tmp_path)
    assert stopped.value.exit_code == 1
    report = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert report["failed"] == ["matches.teams_differ"]


def test_an_impossible_score_stops_the_pipeline(raw, tmp_path):
    def impossible(matches):
        matches[0]["homeTeamFtScore"] = "21"

    edit_first_match(raw, impossible)

    with pytest.raises(typer.Exit):
        run(raw, tmp_path)


def test_rare_anomalies_are_warnings(raw, tmp_path):
    def twelve_starters_and_a_copy(matches):
        lineups = matches[0]["lineups"]
        substitute = next(entry for entry in lineups if entry["type"] == "substitutes")
        substitute["type"] = "starting_lineups"
        matches.append(dict(matches[0]))

    edit_first_match(raw, twelve_starters_and_a_copy)
    report = run(raw, tmp_path)

    assert report["failed"] == []
    assert report["warnings"] == [
        "formations.slots_complete",
        "matches.id_unique",
        "matches.one_match_per_pair_and_season",
        "starters.eleven_starters",
    ]
    assert report["tables"]["starters"]["checks"]["eleven_starters"]["success"]


def test_a_score_that_disagrees_with_the_goals_is_a_warning(raw, tmp_path):
    def one_more_goal(matches):
        matches[0]["homeTeamFtScore"] = str(int(matches[0]["homeTeamFtScore"]) + 1)

    edit_first_match(raw, one_more_goal)
    report = run(raw, tmp_path)

    assert report["failed"] == []
    assert report["warnings"] == ["matches.goal_events_match_score"]


def test_an_unreadable_system_is_a_warning(raw, tmp_path):
    def no_system(matches):
        matches[0]["homeTeamSystem"] = "4-4-3"

    edit_first_match(raw, no_system)
    report = run(raw, tmp_path)

    assert report["failed"] == []
    assert report["warnings"] == ["formations.system_readable"]


def test_too_many_anomalies_are_still_only_warnings(raw):
    data = tables(raw / "goal_api", raw / "datahub")
    data["starters"].loc[data["starters"].index[:20], "starters"] = 10

    report = validate(data, checks())

    assert report["failed"] == []
    assert "starters.eleven_starters" in report["warnings"]
    assert not report["tables"]["starters"]["checks"]["eleven_starters"]["success"]


def test_tables_flatten_the_raw_matches():
    raw = [
        {
            "id": "m1",
            "leagueYear": "2023-2024",
            "matchRound": "3",
            "matchStatus": "FINISHED",
            "kickoffUtc": "2023-09-03T16:00:00Z",
            "homeTeamId": "H",
            "awayTeamId": "A",
            "homeTeamFtScore": "2",
            "awayTeamFtScore": "",
            "lineups": [
                {"playerKey": "h1", "team": "home", "type": "starting_lineups"},
                {"playerKey": "a1", "team": "away", "type": "substitutes"},
            ],
            "events": [{"type": "GOAL", "time": "45+2"}, {"type": "OTHER", "time": "3"}],
            "cards": [{"card": "yellow card", "time": "Pen 90+3"}],
            "substitutions": [{"time": None}],
        }
    ]

    match = matches_table(raw).iloc[0]
    assert (match["season"], match["round"], match["home_goals"]) == (2023, 3, 2)
    assert match["kickoff_in_season"]
    assert not match["same_teams"]
    assert not match["goals_match_score"]
    assert matches_table(raw)["away_goals"].isna().all()
    starters = starters_table(lineups_table(raw)).set_index("side")["starters"]
    assert starters.to_dict() == {"home": 1, "away": 0}
    formations = formations_table(raw, lineups_table(raw)).set_index("side")
    assert not formations["system_readable"].any()
    assert not formations["slots_complete"].any()
    events = events_table(raw)
    assert events["kind"].tolist() == ["goal", "card", "substitution"]
    assert events["minute"].tolist()[:2] == [45, 90]


def test_a_round_missing_in_the_middle_stops_the_pipeline(raw, tmp_path):
    rounds = sorted((raw / "goal_api").glob("*/round_03.json"))
    rounds[-1].unlink()

    with pytest.raises(typer.Exit):
        run(raw, tmp_path)
    report = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert report["failed"] == ["rounds.no_round_missing"]


def test_rounds_list_every_round_up_to_the_last_downloaded():
    matches = pd.DataFrame({"season": [2026, 2026, 2026, 2025], "round": [1, 2, 4, 2]})
    rounds = rounds_table(matches)

    current = rounds[rounds["season"] == 2026]
    assert current["round"].tolist() == [1, 2, 3, 4]
    assert current["downloaded"].tolist() == [True, True, False, True]
    assert rounds[rounds["season"] == 2025]["downloaded"].tolist() == [False, True]
