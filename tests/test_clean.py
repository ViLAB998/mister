import json

import pandas as pd
import pytest

from mister.clean import (
    Report,
    appearance_rows,
    clean_matches,
    deduplicate,
    main,
    minute,
    number,
    results_history,
    slot_rows,
    split_suffix,
    team_stat_rows,
    unique_goals,
)


def player(key, side="home", kind="starting_lineups", number="9"):
    return {
        "playerKey": key,
        "lineupPlayer": f"Player {key}",
        "lineupNumber": number,
        "team": side,
        "type": kind,
    }


def goal(side, scorer, time="10", score="1 - 0", assist=None, info=None, suffix=""):
    other = "away" if side == "home" else "home"
    return {
        "type": "GOAL",
        "time": time,
        "score": score,
        "info": info,
        f"{side}Scorer": f"P. {scorer}{suffix}",
        f"{side}ScorerId": scorer,
        f"{side}Assist": f"P. {assist}" if assist else None,
        f"{side}AssistId": assist,
        f"{other}Scorer": None,
        f"{other}ScorerId": None,
    }


def make_match(match_id="m1", home_goals=1, away_goals=0, events=None, **extra):
    match = {
        "id": match_id,
        "leagueYear": "2022/2023",
        "matchRound": "5",
        "kickoffUtc": "2022-09-10T16:00:00.000Z",
        "updatedAt": "2022-09-10T18:00:00.000Z",
        "homeTeamId": "H",
        "homeTeamName": "Home FC",
        "awayTeamId": "A",
        "awayTeamName": "Away FC",
        "homeTeamFtScore": str(home_goals),
        "awayTeamFtScore": str(away_goals),
        "lineups": [
            {"playerKey": "c1", "lineupPlayer": "Coach", "team": "home", "type": "coach"},
            player("h1"),
            player("h2"),
            player("h3", kind="substitutes"),
            player("h4", kind="substitutes"),
            player("a1", side="away"),
            player("a2", side="away", kind="substitutes"),
        ],
        "events": events if events is not None else [goal("home", "h1", assist="h2")],
        "cards": [],
        "substitutions": [],
        "statistics": [],
    }
    match.update(extra)
    return match


def rows_by_key(match, report=None):
    report = report or Report()
    return {
        r["player_key"]: r for r in appearance_rows(match, unique_goals(match, report), report)
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [("45", 45), ("45+2", 45), ("Pen 90+3", 90), ("-5", None), (None, None), ("", None)],
)
def test_minute(value, expected):
    assert minute(value) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("J. Doe (o.g.)", ("J. Doe", "o.g.")),
        ("J. Doe (PG)", ("J. Doe", "PG")),
        ("J. Doe", ("J. Doe", None)),
    ],
)
def test_split_suffix(name, expected):
    assert split_suffix(name) == expected


def test_number():
    assert number("55%") == 55.0
    assert number("12") == 12.0
    assert number("n/a") is None


def test_repeated_goals_are_removed_even_with_a_bracketed_score():
    report = Report()
    events = [goal("home", "h1", score="1 - 0"), goal("home", "h1", score="[1 - 0]")]

    assert len(unique_goals(make_match(events=events), report)) == 1
    assert report.counts["repeated goals removed"] == 1


def test_deduplicate_keeps_the_copy_consistent_with_the_final_score():
    report = Report()
    wrong = make_match(
        "dup-a", events=[goal("home", "h1"), goal("home", "h2", time="50", score="2 - 0")]
    )
    right = make_match("dup-b", updatedAt="2022-09-01T00:00:00.000Z")

    kept = deduplicate([wrong, right, make_match("other", homeTeamId="X")], report)

    assert sorted(m["id"] for m in kept) == ["dup-b", "other"]
    assert report.counts["duplicate matches removed"] == 1


def test_deduplicate_breaks_ties_with_the_latest_update():
    old = make_match("old", updatedAt="2022-09-10T18:00:00.000Z")
    new = make_match("new", updatedAt="2022-09-11T09:00:00.000Z")

    assert [m["id"] for m in deduplicate([old, new], Report())] == ["new"]


def test_goals_assists_and_penalties():
    events = [
        goal("home", "h1", assist="h2"),
        goal("home", "h1", time="30", score="2 - 0", info="Penalty"),
        goal("home", "h2", time="60", score="3 - 0", suffix=" (PG)"),
    ]
    rows = rows_by_key(make_match(home_goals=3, events=events))

    assert (rows["h1"]["goals"], rows["h1"]["penalty_goals"], rows["h1"]["assists"]) == (2, 1, 0)
    assert (rows["h2"]["goals"], rows["h2"]["penalty_goals"], rows["h2"]["assists"]) == (1, 1, 1)


def test_own_goal_is_charged_to_the_player_of_the_other_team():
    events = [goal("home", "a1", suffix=" (o.g.)", assist="h2")]
    rows = rows_by_key(make_match(events=events))

    assert (rows["a1"]["goals"], rows["a1"]["own_goals"]) == (0, 1)
    assert rows["h2"]["assists"] == 0


def test_minutes_from_substitutions():
    match = make_match(
        substitutions=[
            {"time": "60", "substitutionPlayerId": "h2 | h3"},
            {"time": "80", "substitutionPlayerId": "h3 | h4"},
            {"time": "70", "substitutionPlayerId": "h1 | h2"},
        ]
    )
    report = Report()
    rows = rows_by_key(match, report)

    assert (rows["h1"]["minutes"], rows["h1"]["minute_out"]) == (90, 90)
    assert (rows["h2"]["minute_in"], rows["h2"]["minute_out"], rows["h2"]["minutes"]) == (
        0,
        60,
        60,
    )
    assert (rows["h3"]["started"], rows["h3"]["played"], rows["h3"]["minutes"]) == (
        False,
        True,
        20,
    )
    assert (rows["h4"]["minutes"], rows["h4"]["minute_out"]) == (10, 90)
    assert (rows["a2"]["played"], rows["a2"]["minutes"], rows["a2"]["minute_out"]) == (
        False,
        0,
        None,
    )
    assert "c1" not in rows
    assert report.counts["substitutions dropped"] == 1


def test_second_yellow_without_red_is_a_sending_off():
    cards = [
        {"card": "yellow card", "homePlayerId": "h1", "time": "20"},
        {"card": "yellow card", "homePlayerId": "h1", "time": "55"},
        {"card": "yellow card", "awayPlayerId": "a1", "time": "30"},
    ]
    rows = rows_by_key(make_match(cards=cards))

    assert (rows["h1"]["sent_off"], rows["h1"]["yellow_card"], rows["h1"]["minutes"]) == (
        True,
        False,
        55,
    )
    assert (rows["a1"]["sent_off"], rows["a1"]["yellow_card"]) == (False, True)


def test_cards_to_coaches_are_counted_apart():
    cards = [
        {"card": "yellow card", "homePlayerId": "c1", "time": "70"},
        {"card": "yellow card", "awayPlayerId": "zz", "time": "75"},
    ]
    report = Report()
    rows = rows_by_key(make_match(cards=cards), report)

    assert "c1" not in rows
    assert report.counts["cards to coaches"] == 1
    assert report.counts["cards with unknown player"] == 1


def test_team_goals_and_goals_conceded():
    rows = rows_by_key(make_match(home_goals=2, away_goals=1, events=[]))

    assert (rows["h1"]["team_goals"], rows["h1"]["goals_conceded"]) == (2, 1)
    assert (rows["a1"]["team_goals"], rows["a1"]["goals_conceded"], rows["a1"]["home"]) == (
        1,
        2,
        False,
    )


def test_team_stats_keep_full_match_values_only():
    statistics = [
        {"type": "Ball Possession", "home": "55%", "away": "45%", "half": "full"},
        {"type": "Ball Possession", "home": "60%", "away": "40%", "half": "1half"},
        {"type": "Shots Total", "home": "12", "away": "n/a", "half": "full"},
    ]
    rows = team_stat_rows(make_match(statistics=statistics))

    assert {(r["team_id"], r["stat"], r["value"]) for r in rows} == {
        ("H", "ball_possession", 55.0),
        ("A", "ball_possession", 45.0),
        ("H", "shots_total", 12.0),
    }


def test_results_history_reads_seasons_up_to_the_last(tmp_path):
    header = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\n"
    (tmp_path / "season-1920.csv").write_text(header + "I1,24/08/2019,Parma,Juventus,0,1\n")
    (tmp_path / "season-2021.csv").write_text(header + "I1,19/09/20,Fiorentina,Torino,1,0\n")
    (tmp_path / "season-2122.csv").write_text(header + "I1,21/08/2021,Inter,Genoa,4,0\n")

    history = results_history(tmp_path, last_season=2020)

    assert history["season"].tolist() == [2019, 2020]
    assert history["date"].dt.year.tolist() == [2019, 2020]
    assert history["away_goals"].tolist() == [1, 0]


def test_clean_matches_flags_score_mismatches():
    report = Report()
    tables = clean_matches([make_match(), make_match("m2", homeTeamId="X", home_goals=3)], report)

    matches = tables["matches"].set_index("match_id")
    assert matches.loc["m2", "score_mismatch"]
    assert not matches.loc["m1", "score_mismatch"]
    assert isinstance(matches["kickoff_utc"].dtype, pd.DatetimeTZDtype)
    assert str(matches["kickoff_utc"].dt.tz) == "UTC"
    assert report.counts["score mismatches flagged"] == 1
    assert set(tables["appearances"]["season"]) == {2022}


def test_slots_and_systems_of_the_starters_are_kept():
    match = make_match(homeTeamSystem="3-5-2", awayTeamSystem=None)
    for entry, slot in zip(match["lineups"][1:], ["1", "2", "0", "0", "", "0"], strict=True):
        entry["lineupPosition"] = slot
    report = Report()

    rows = slot_rows(match, report)

    assert [(row["player_key"], row["slot"], row["system"]) for row in rows] == [
        ("h1", 1, "3-5-2"),
        ("h2", 2, "3-5-2"),
        ("a1", None, None),
    ]
    assert report.counts["starters without slot"] == 1


def test_main_writes_parquet_tables_and_report(tmp_path):
    season_dir = tmp_path / "goal_api" / "2022-2023"
    season_dir.mkdir(parents=True)
    rounds = [make_match(), make_match("m1-copy")]
    (season_dir / "round_05.json").write_text(json.dumps(rounds), encoding="utf-8")
    (tmp_path / "datahub").mkdir()

    main(
        goal_api_dir=tmp_path / "goal_api",
        datahub_dir=tmp_path / "datahub",
        output_dir=tmp_path / "interim",
        report_path=tmp_path / "cleaning.json",
    )

    assert len(pd.read_parquet(tmp_path / "interim" / "matches.parquet")) == 1
    assert len(pd.read_parquet(tmp_path / "interim" / "appearances.parquet")) == 6
    assert len(pd.read_parquet(tmp_path / "interim" / "lineup_slots.parquet")) == 3
    report = json.loads((tmp_path / "cleaning.json").read_text(encoding="utf-8"))
    assert report["duplicate_matches_removed"] == 1
