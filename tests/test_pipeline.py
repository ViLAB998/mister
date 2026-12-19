import json
from pathlib import Path

import pandas as pd
import pytest
from synthetic_data import generate

from mister import clean, elo, features, snapshot
from mister.config import PROJ_ROOT
from mister.modeling import ablation, evaluate, predict, score, train

REPORTS = ["cleaning", "elo", "snapshots", "features", "evaluation", "ablation", "train"]


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    params = root / "params.yaml"
    params.write_text(
        (PROJ_ROOT / "params.yaml")
        .read_text(encoding="utf-8")
        .replace("n_estimators: 300", "n_estimators: 50")
        .replace("min_child_samples: 100", "min_child_samples: 20"),
        encoding="utf-8",
    )
    raw, interim, processed, reports = (
        root / name for name in ("raw", "interim", "processed", "reports")
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup = evaluate.setup_mlflow
    for module in (train, predict):
        monkeypatch.setattr(
            module, "setup_mlflow", lambda experiment: setup(root=root, experiment=experiment)
        )

    generate(raw)
    clean.main(raw / "goal_api", raw / "datahub", interim, reports / "cleaning.json")
    elo.main(interim, interim, params, reports / "elo.json")
    snapshot.main(interim, interim, params, reports / "snapshots.json")
    features.main(interim, processed, reports / "features.json")
    table = processed / "features.parquet"
    evaluate.main(table, params, reports / "evaluation.json", track=False)
    ablation.main(table, params, reports / "ablation.json", track=False)
    train.main(table, reports / "evaluation.json", params, root / "models", reports / "train.json")
    predict.main(
        raw / "fixtures" / "next_round.json",
        interim,
        params,
        processed / "predictions.parquet",
        reports / "predictions.json",
    )
    score.main(
        processed / "predictions.parquet",
        params,
        processed / "scores.parquet",
        reports / "scores.json",
    )
    monkeypatch.undo()
    return root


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
