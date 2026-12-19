from collections import Counter

import pandas as pd
import pytest
from test_clean import goal, make_match, player, rows_by_key

from mister.clean import Report, clean_matches, load_rounds


def test_a_goal_by_a_player_not_in_the_lineups_is_counted_and_credited_to_no_one():
    report = Report()
    rows = rows_by_key(make_match(events=[goal("home", "zz", assist="h2")]), report)

    assert report.counts["goals with unknown scorer"] == 1
    assert sum(row["goals"] for row in rows.values()) == 0
    assert rows["h2"]["assists"] == 0


def test_an_assist_by_an_unknown_player_keeps_the_goal():
    report = Report()
    rows = rows_by_key(make_match(events=[goal("home", "h1", assist="zz")]), report)

    assert rows["h1"]["goals"] == 1
    assert report.counts["assists with unknown player"] == 1


def test_away_events_go_to_away_players():
    match = make_match(
        home_goals=0,
        away_goals=1,
        events=[goal("away", "a1", score="0 - 1", assist="a2")],
        cards=[{"card": "red card", "awayPlayerId": "a1", "time": "80"}],
    )
    rows = rows_by_key(match)

    assert (rows["a1"]["goals"], rows["a1"]["sent_off"], rows["a1"]["minutes"]) == (1, True, 80)
    assert rows["a2"]["assists"] == 1
    assert rows["a1"]["team_id"] == "A"
    assert sum(rows[key]["goals"] for key in ("h1", "h2", "h3", "h4")) == 0


def test_a_player_listed_twice_keeps_the_first_entry():
    match = make_match()
    match["lineups"].append(player("h1", kind="substitutes", number="21"))
    rows = rows_by_key(match)

    assert sum(1 for key in rows if key == "h1") == 1
    assert (rows["h1"]["started"], rows["h1"]["shirt_number"]) == (True, 9)


def test_lineup_entries_without_a_key_are_ignored():
    match = make_match()
    match["lineups"].append({"playerKey": None, "team": "home", "type": "substitutes"})

    assert set(rows_by_key(match)) == {"h1", "h2", "h3", "h4", "a1", "a2"}


@pytest.mark.parametrize(
    "substitution",
    [
        {"time": "60", "substitutionPlayerId": "h2 | zz"},
        {"time": "60", "substitutionPlayerId": "zz | h3"},
        {"time": "60", "substitutionPlayerId": "h2"},
        {"time": None, "substitutionPlayerId": "h2 | h3"},
        {"time": "60", "substitutionPlayerId": "h3 | h1"},
    ],
)
def test_substitutions_that_cannot_be_matched_are_dropped(substitution):
    report = Report()
    rows = rows_by_key(make_match(substitutions=[substitution]), report)

    assert report.counts["substitutions dropped"] == 1
    assert (rows["h2"]["minutes"], rows["h3"]["played"]) == (90, False)


def test_every_event_of_the_synthetic_data_reaches_its_player(pipeline):
    raw = load_rounds(pipeline / "raw" / "goal_api")
    report = Report()
    appearances = clean_matches(raw, report)["appearances"].set_index(["match_id", "player_key"])

    goals, assists, yellows, reds = Counter(), Counter(), Counter(), Counter()
    for match in raw:
        for event in match["events"]:
            side = "home" if "homeScorerId" in event else "away"
            goals[(match["id"], event[f"{side}ScorerId"])] += 1
            if event.get(f"{side}AssistId"):
                assists[(match["id"], event[f"{side}AssistId"])] += 1
        for card in match["cards"]:
            key = (match["id"], card.get("homePlayerId") or card.get("awayPlayerId"))
            (reds if card["card"] == "red card" else yellows)[key] += 1

    assert sum(goals.values()) > 300
    for column, counts in (("goals", goals), ("assists", assists)):
        expected = pd_series(counts, appearances.index)
        assert appearances[column].astype(int).equals(expected)
    assert appearances["sent_off"].equals(pd_series(reds, appearances.index) > 0)
    assert appearances["yellow_card"].equals(pd_series(yellows, appearances.index) > 0)
    assert not any(name.startswith(("goals with", "cards with")) for name in report.counts)


def pd_series(counts, index):
    return pd.Series([counts.get(key, 0) for key in index], index=index, dtype=int)
