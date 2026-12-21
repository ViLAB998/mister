import json
from pathlib import Path

import pandas as pd
import pytest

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
