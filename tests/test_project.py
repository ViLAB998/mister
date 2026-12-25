import json
import math

import pandas as pd
import pytest

from mister.domain.forecasts import season_totals
from mister.domain.scoring import Forecast, Role, ScoreEngine
from mister.elo import load_params as load_elo_params
from mister.modeling.predict import fixture_rows, upcoming_features
from mister.modeling.project import match_features, season_rows, totals
from mister.snapshot import load_params as load_snapshot_params


def fixtures(pipeline, name):
    payload = json.loads((pipeline / "raw" / "fixtures" / name).read_text(encoding="utf-8"))
    return fixture_rows(payload["fixtures"])


@pytest.fixture
def season(pipeline):
    interim = {
        name: pd.read_parquet(pipeline / "interim" / f"{name}.parquet")
        for name in ("matches", "appearances", "team_elo", "team_ratings")
    }
    params = pipeline / "params.yaml"
    home_advantage = load_elo_params(params).home_advantage
    table = upcoming_features(
        fixtures(pipeline, "next_round.json"),
        interim["matches"],
        interim["appearances"],
        interim["team_elo"],
        interim["team_ratings"],
        load_snapshot_params(params),
        home_advantage,
    )
    ratings = interim["team_ratings"].set_index("team_id")["rating"]
    games = match_features(fixtures(pipeline, "season.json"), table, ratings, home_advantage)
    return table, season_rows(table, games)


def test_the_next_round_rows_are_the_prediction_rows(season):
    table, rows = season

    first = rows[rows["match_id"].isin(table["match_id"])]
    order = ["match_id", "player_key"]
    pd.testing.assert_frame_equal(
        first.sort_values(order, ignore_index=True),
        table.sort_values(order, ignore_index=True),
        check_dtype=False,
    )


def test_every_player_gets_every_remaining_match_of_his_team(season):
    table, rows = season

    assert sorted(rows["round"].unique()) == [7, 8, 9, 10]
    assert rows.groupby("player_key")["match_id"].nunique().eq(4).all()
    assert rows["player_key"].nunique() == table["player_key"].nunique()
    one = rows[rows["player_key"] == rows["player_key"].iloc[0]]
    assert one["team_id"].nunique() == 1
    assert one["opponent_id"].nunique() == 4
    assert one["minutes_last5"].nunique() == 1


def test_home_and_away_share_the_expected_result(season):
    _, rows = season

    per_side = rows.groupby(["match_id", "home"])["team_elo_expected"].first().unstack()
    assert (per_side[0] + per_side[1]).round(9).eq(1).all()


def test_season_totals_give_back_the_sum_of_the_match_points():
    scores = pd.DataFrame(
        {
            "season": 2026,
            "player_key": "gk",
            "player_name": "Keeper",
            "team_id": "t",
            "team": "T",
            "role": "P",
            "match_id": ["m1", "m2"],
            "p_played": [0.9, 0.5],
            "exp_goals": [0.0, 0.01],
            "exp_assists": [0.01, 0.0],
            "p_yellow_card": [0.05, 0.02],
            "p_sent_off": [0.001, 0.002],
            "exp_goals_conceded": [1.4, 0.6],
        }
    )
    engine = ScoreEngine()
    per_match = [
        engine.expected_points(
            Forecast(
                p_played=row["p_played"],
                exp_goals=row["exp_goals"],
                exp_assists=row["exp_assists"],
                p_yellow_card=row["p_yellow_card"],
                p_sent_off=row["p_sent_off"],
                exp_goals_conceded=row["exp_goals_conceded"],
            ),
            Role.GOALKEEPER,
        )
        for row in scores.to_dict("records")
    ]
    scores["exp_points"] = per_match

    projection = totals(scores, from_round=16)

    row = projection.iloc[0]
    assert (row["matches"], row["from_round"]) == (2, 16)
    assert row["exp_goals_conceded"] == pytest.approx((0.9 * 1.4 + 0.5 * 0.6) / 1.4)
    assert row["exp_clean_sheets"] == pytest.approx(0.9 * math.exp(-1.4) + 0.5 * math.exp(-0.6))
    assert engine.season_points(season_totals(row), Role.GOALKEEPER) == pytest.approx(
        sum(per_match)
    )
    assert row["exp_points"] == pytest.approx(sum(per_match))


def test_the_projection_stage_covers_the_rest_of_the_season(pipeline):
    projection = pd.read_parquet(pipeline / "processed" / "projection.parquet")
    predictions = pd.read_parquet(pipeline / "processed" / "predictions.parquet")
    report = json.loads((pipeline / "reports" / "projection.json").read_text(encoding="utf-8"))

    assert set(projection["player_key"]) == set(predictions["player_key"])
    assert projection["matches"].eq(4).all()
    assert projection["from_round"].eq(7).all()
    assert (projection["exp_appearances"] <= projection["matches"]).all()
    assert projection["exp_points"].is_monotonic_decreasing
    assert (report["from_round"], report["last_round"], report["matches"]) == (7, 10, 12)
    assert report["players"] == len(projection)
