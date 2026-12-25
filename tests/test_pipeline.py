import json
from pathlib import Path

from mlflow import MlflowClient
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
    "monitoring",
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


def test_monitoring_reports_drift_alerts_and_the_trend(pipeline):
    monitoring = report(pipeline, "monitoring")
    backtest = report(pipeline, "backtest")
    players = pd.read_parquet(pipeline / "processed" / "backtest.parquet")["player_name"]
    text = (pipeline / "reports" / "monitoring.json").read_text(encoding="utf-8")

    assert monitoring["round"] == max(int(r) for r in backtest["by_round"])
    assert monitoring["next_round"] == monitoring["round"] + 1
    assert monitoring["drift"]["feature"]
    assert set(monitoring["drift"]["prediction"]) == {
        "p_played",
        "exp_goals",
        "exp_assists",
        "p_yellow_card",
        "p_sent_off",
    }
    assert all(alert["value"] != alert["threshold"] for alert in monitoring["alerts"])
    assert not any(name in text for name in players.unique())
    assert (pipeline / "reports" / "figures" / "monitoring.png").stat().st_size > 0


def test_monitoring_is_logged_to_mlflow(pipeline):
    client = MlflowClient(tracking_uri=f"sqlite:///{(pipeline / 'mlflow.db').as_posix()}")
    experiment = client.get_experiment_by_name("monitoring")
    [run] = client.search_runs([experiment.experiment_id])
    history = client.get_metric_history(run.info.run_id, "rank_correlation")
    rounds = report(pipeline, "backtest")["by_round"]

    assert sorted(metric.step for metric in history) == sorted(int(r) for r in rounds)
    assert "max_feature_psi" in run.data.metrics
    assert int(run.data.tags["alerts"]) == len(report(pipeline, "monitoring")["alerts"])
