import json
from pathlib import Path

import pandas as pd
import pytest

from mister.modeling.backtest import predict_round
from mister.modeling.evaluate import load_params

REPORTS = [
    "validation",
    "cleaning",
    "roles",
    "elo",
    "snapshots",
    "features",
    "evaluation",
    "ablation",
    "train",
    "backtest",
]


def report(root: Path, name: str) -> dict:
    return json.loads((root / "reports" / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", REPORTS)
def test_every_stage_writes_its_report(pipeline, name):
    assert report(pipeline, name)


def test_data_stages_keep_every_match(pipeline):
    assert report(pipeline, "cleaning")["matches"] == 168
    assert report(pipeline, "elo")["matches"] == 168
    assert report(pipeline, "elo")["brier_skill"] > 0


def test_models_beat_the_constant_where_there_is_signal(pipeline):
    evaluation = report(pipeline, "evaluation")

    assert set(evaluation) == {"played", "goals", "assists", "yellow_card", "sent_off"}
    assert evaluation["played"]["lightgbm"]["skill"] > 0
    assert evaluation["goals"]["rate_x_minutes"]["skill"] > 0


def test_every_target_has_a_champion(pipeline):
    trained = report(pipeline, "train")

    assert {values["champion_version"] for values in trained.values()} == {"1"}
    assert len(list((pipeline / "models").glob("*.joblib"))) == 5


def test_predictions_and_scores_cover_the_next_round(pipeline):
    predictions = pd.read_parquet(pipeline / "processed" / "predictions.parquet")
    scores = pd.read_parquet(pipeline / "processed" / "scores.parquet")

    assert report(pipeline, "predictions")["round"] == 7
    assert predictions["match_id"].nunique() == 3
    assert predictions["p_played"].between(0, 1).all()
    assert len(scores) == len(predictions)
    assert scores["exp_points"].is_monotonic_decreasing
    assert set(scores["role"].dropna()) == {"P", "D", "C", "A"}


def test_the_backtest_checks_every_round_of_the_current_season(pipeline):
    checked = pd.read_parquet(pipeline / "processed" / "backtest.parquet")
    summary = report(pipeline, "backtest")

    assert summary["season"] == 2026
    assert sorted(summary["by_round"]) == ["1", "2", "3", "4", "5", "6"]
    assert set(checked["round"]) == {1, 2, 3, 4, 5, 6}
    assert checked["p_played"].between(0, 1).all()
    assert (checked.loc[~checked["played"], "points"] == 0).all()
    assert (checked.loc[checked["played"], "points"] >= 6 - 1 - 10).all()


def test_the_model_ranks_players_better_than_chance(pipeline):
    mean = report(pipeline, "backtest")["mean"]

    assert mean["model"]["rank_correlation"] > 0.3
    assert mean["model"]["top_points"] > mean["average_points"]
    assert mean["best_points"] >= mean["model"]["top_points"]


def test_the_backtest_report_names_no_player(pipeline):
    checked = pd.read_parquet(pipeline / "processed" / "backtest.parquet")
    text = (pipeline / "reports" / "backtest.json").read_text(encoding="utf-8")

    assert not any(name in text for name in checked["player_name"].unique())


def test_a_backtest_round_sees_only_earlier_rounds(pipeline):
    table = pd.read_parquet(pipeline / "processed" / "features.parquet")
    chosen = {"played": "lightgbm", "goals": "rate_x_minutes"}
    params = load_params(pipeline / "params.yaml")
    earlier = table[(table["season"] < 2026) | (table["round"] <= 3)]

    full = predict_round(table, 2026, 3, chosen, params)
    cut = predict_round(earlier, 2026, 3, chosen, params)

    pd.testing.assert_series_equal(full["p_played"], cut["p_played"])
    pd.testing.assert_series_equal(full["exp_goals"], cut["exp_goals"])
