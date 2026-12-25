import json
import math

import pandas as pd
import pytest

from mister.domain.scoring import ScoreEngine, ScoringRules
from mister.modeling.score import goals_conceded, load_rules, main, score, summary


def make_predictions():
    rows = []
    for team, opponent, goals in (("A", "B", [0.5, 0.3, 0.0]), ("B", "A", [0.4, 0.2, 0.0])):
        for i, exp_goals in enumerate(goals):
            rows.append(
                {
                    "match_id": "f1",
                    "round": 16,
                    "team_id": team,
                    "opponent_id": opponent,
                    "player_key": f"{team.lower()}{i}",
                    "p_played": 0.9 if i < 2 else 0.1,
                    "exp_goals": exp_goals,
                    "exp_assists": 0.1,
                    "p_yellow_card": 0.05,
                    "p_sent_off": 0.002,
                }
            )
    return pd.DataFrame(rows)


def make_roles():
    return pd.DataFrame(
        {
            "player_key": ["a0", "a1", "a2", "b0", "b1"],
            "role": ["A", "C", "P", "A", "D"],
            "starts": [30, 25, 20, 30, 28],
            "share": [1.0, 0.9, 1.0, 0.8, 1.0],
        }
    )


def test_goals_conceded_are_the_goals_expected_from_the_opponent():
    conceded = goals_conceded(make_predictions())

    assert conceded.round(3).tolist() == [0.6] * 3 + [0.8] * 3


def test_score_ranks_players_by_expected_points():
    scores = score(make_predictions(), make_roles(), ScoreEngine())

    assert scores["player_key"].iloc[0] == "a0"
    assert scores["exp_points"].is_monotonic_decreasing
    assert scores["exp_points"].iloc[0] == pytest.approx(0.9 * 6 + 0.5 * 3 + 0.1 - 0.025 - 0.002)


def test_goalkeepers_lose_points_for_the_goals_conceded():
    scores = score(make_predictions(), make_roles(), ScoreEngine()).set_index("player_key")

    outfield = 0.1 * 6 + 0.1 - 0.025 - 0.002
    assert scores.loc["a2", "role"] == "P"
    assert scores.loc["a2", "exp_points"] == pytest.approx(
        outfield - 0.1 * 0.6 + 0.1 * math.exp(-0.6)
    )
    assert scores.loc["b2", "role"] is None
    assert scores.loc["b2", "exp_points"] == pytest.approx(outfield)


def test_summary():
    rules = ScoringRules()
    report = summary(score(make_predictions(), make_roles(), ScoreEngine(rules)), rules)

    assert (report["round"], report["players"]) == (16, 6)
    assert report["rules"]["goal"] == 3.0
    assert report["mean_exp_goals_conceded"] == pytest.approx(0.7)
    assert report["roles"] == {"P": 1, "D": 1, "C": 1, "A": 2, "unknown": 1}


def test_load_rules(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("scoring:\n  goal: 4\n  base_vote: 6\n", encoding="utf-8")

    assert load_rules(path) == ScoringRules(goal=4)
    assert load_rules(tmp_path / "missing.yaml") == ScoringRules()


def test_main_writes_scores_and_report(tmp_path):
    make_predictions().to_parquet(tmp_path / "predictions.parquet")
    make_roles().to_parquet(tmp_path / "roles.parquet")

    main(
        input_path=tmp_path / "predictions.parquet",
        roles_path=tmp_path / "roles.parquet",
        params_path=tmp_path / "params.yaml",
        output_path=tmp_path / "scores.parquet",
        report_path=tmp_path / "scores.json",
    )

    scores = pd.read_parquet(tmp_path / "scores.parquet")
    assert len(scores) == 6
    assert scores["role"].isna().sum() == 1
    report = json.loads((tmp_path / "scores.json").read_text(encoding="utf-8"))
    assert report["players"] == 6
