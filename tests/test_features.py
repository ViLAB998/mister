import json

import pandas as pd
import pytest

from mister.features import build_features, feature_columns, main, team_context
from mister.snapshot import OUTCOMES, SnapshotParams, build_snapshots


def make_matches(scores):
    rows = []
    for i, (a_goals, b_goals) in enumerate(scores):
        a_home = i % 2 == 0
        rows.append(
            {
                "match_id": f"m{i}",
                "season": 2021,
                "round": i + 1,
                "kickoff_utc": pd.Timestamp("2021-08-21", tz="UTC") + pd.Timedelta(weeks=i),
                "home_team_id": "A" if a_home else "B",
                "away_team_id": "B" if a_home else "A",
                "home_goals": a_goals if a_home else b_goals,
                "away_goals": b_goals if a_home else a_goals,
            }
        )
    return pd.DataFrame(rows)


def make_elo(matches, home=1550.0, away=1450.0, expected=0.6):
    return pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "elo_home": home,
            "elo_away": away,
            "elo_expected_home": expected,
        }
    )


def make_appearances(matches):
    rows = []
    for match_id in matches["match_id"]:
        for team, player in (("A", "a1"), ("B", "b1")):
            rows.append(
                {
                    "match_id": match_id,
                    "team_id": team,
                    "player_key": player,
                    "player_name": player,
                    "started": True,
                    "played": True,
                    "minutes": 90,
                    "goals": 0,
                    "assists": 0,
                    "yellow_card": False,
                    "sent_off": False,
                }
            )
    return pd.DataFrame(rows)


def test_team_context_takes_the_side_of_each_team():
    matches = make_matches([(2, 0), (1, 1)])
    context = team_context(matches, make_elo(matches)).set_index(["match_id", "team_id"])

    assert context.loc[("m0", "A"), "team_elo"] == 1550
    assert context.loc[("m0", "B"), "team_elo"] == 1450
    assert context.loc[("m0", "A"), "team_elo_expected"] == pytest.approx(0.6)
    assert context.loc[("m0", "B"), "team_elo_expected"] == pytest.approx(0.4)
    assert context.loc[("m1", "A"), "team_elo"] == 1450


def test_recent_goals_use_earlier_matches_only():
    matches = make_matches([(2, 0), (4, 1), (0, 0)])
    context = team_context(matches, make_elo(matches)).set_index(["match_id", "team_id"])

    assert pd.isna(context.loc[("m0", "A"), "team_goals_for_recent"])
    assert context.loc[("m1", "A"), "team_goals_for_recent"] == 2
    assert context.loc[("m2", "A"), "team_goals_for_recent"] == 3
    assert context.loc[("m2", "B"), "team_goals_against_recent"] == 3


def test_features_join_team_and_opponent_context():
    matches = make_matches([(2, 0), (1, 0), (3, 3)])
    snapshots = build_snapshots(matches, make_appearances(matches), SnapshotParams())
    table = build_features(snapshots, matches, make_elo(matches))

    row = table[(table["match_id"] == "m2") & (table["player_key"] == "a1")].iloc[0]
    assert (row["home"], row["team_elo"], row["opponent_elo"]) == (1, 1550, 1450)
    assert row["elo_diff"] == 100
    assert row["opponent_goals_for_recent"] == 0
    assert row["new_season"] == 1


def test_feature_columns_exclude_ids_and_outcomes():
    matches = make_matches([(1, 0), (0, 1)])
    snapshots = build_snapshots(matches, make_appearances(matches), SnapshotParams())
    features = feature_columns(build_features(snapshots, matches, make_elo(matches)))

    assert "team_elo" in features
    assert "played_last3" in features
    assert not set(features) & set(OUTCOMES)
    assert not {"career_minutes", "career_goals", "career_assists", "history_matches"} & set(
        features
    )
    assert "player_key" not in features
    assert "match_id" not in features


def test_auxiliary_totals_stay_in_the_table():
    matches = make_matches([(1, 0), (0, 1)])
    snapshots = build_snapshots(matches, make_appearances(matches), SnapshotParams())
    table = build_features(snapshots, matches, make_elo(matches))

    assert {"career_minutes", "career_goals", "career_assists", "history_matches"} <= set(
        table.columns
    )


def test_main_writes_features_and_report(tmp_path):
    matches = make_matches([(1, 0), (2, 2), (0, 1)])
    matches.to_parquet(tmp_path / "matches.parquet")
    make_elo(matches).to_parquet(tmp_path / "team_elo.parquet")
    build_snapshots(matches, make_appearances(matches), SnapshotParams()).to_parquet(
        tmp_path / "player_snapshots.parquet"
    )

    main(input_dir=tmp_path, output_dir=tmp_path, report_path=tmp_path / "features.json")

    table = pd.read_parquet(tmp_path / "features.parquet")
    report = json.loads((tmp_path / "features.json").read_text(encoding="utf-8"))
    assert len(table) == 4
    assert report["features"] == len(report["feature_names"])
