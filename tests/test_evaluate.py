import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from mister.modeling.evaluate import (
    MODELS,
    BoostingBinary,
    BoostingCount,
    CareerRate,
    Constant,
    EvaluationParams,
    Logistic,
    PlayedRate,
    Poisson,
    RecentShare,
    artifact_location,
    calibration_error,
    evaluate,
    folds,
    is_binary,
    load_params,
    log_runs,
    main,
    report,
    score,
    setup_mlflow,
)


def make_table(seasons=(2021, 2022, 2023), rows_per_season=200, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for season in seasons:
        n = rows_per_season
        form = rng.uniform(0, 1, n)
        played = rng.uniform(0, 1, n) < form
        minutes = np.where(played, rng.integers(10, 91, n), 0)
        goal_rate = rng.uniform(0, 0.6, n)
        assist_rate = rng.uniform(0, 1.0, n)
        aggression = rng.uniform(0, 0.5, n)
        no_minutes = rng.uniform(0, 1, n) < 0.1
        career_goals = np.where(no_minutes, 0, np.round(goal_rate * 3000 / 90))
        career_assists = np.where(no_minutes, 0, np.round(assist_rate * 3000 / 90))
        parts.append(
            pd.DataFrame(
                {
                    "season": season,
                    "played_last10": form,
                    "minutes_last10": form * 80,
                    "yellow_card_last10": form * aggression,
                    "career_minutes": np.where(no_minutes, 0, 3000),
                    "career_goals": career_goals,
                    "career_assists": career_assists,
                    "career_goals_per90": career_goals / 3900 * 90,
                    "career_assists_per90": career_assists / 3900 * 90,
                    "played": played,
                    "minutes": minutes,
                    "goals": rng.poisson(goal_rate * minutes / 90),
                    "assists": rng.poisson(assist_rate * minutes / 90),
                    "yellow_card": played & (rng.uniform(0, 1, n) < aggression),
                    "sent_off": played & (rng.uniform(0, 1, n) < aggression),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_folds_train_on_earlier_seasons_only():
    params = EvaluationParams(first_test_season=2022, last_test_season=2024)

    assert folds([2021, 2022, 2023, 2024, 2025], params) == [
        ([2021], 2022),
        ([2021, 2022], 2023),
        ([2021, 2022, 2023], 2024),
    ]
    assert folds([2022, 2023], EvaluationParams(first_test_season=2022)) == [([2022], 2023)]


def test_score_metrics():
    y = np.array([1, 0, 1, 1])
    assert score("played", y, np.array([1, 0, 1, 1])) == 0
    assert score("played", y, np.full(4, 0.5)) == pytest.approx(0.25)
    assert score("goals", np.array([0, 1]), np.array([0, 1])) == pytest.approx(0, abs=1e-4)


def test_models():
    table = make_table(seasons=(2021,))
    assert (
        Constant().fit(table, "played").predict(table[:3]).tolist() == [table["played"].mean()] * 3
    )
    assert np.allclose(RecentShare().fit(table, "played").predict(table), table["played_last10"])
    assert np.allclose(
        RecentShare().fit(table, "yellow_card").predict(table), table["yellow_card_last10"]
    )


def test_played_rate_scales_the_rate_per_appearance_by_recent_form():
    train = pd.DataFrame({"played": [True, True, True, False], "sent_off": [1, 0, 0, 0]})
    test = pd.DataFrame({"played_last10": [0.0, 0.5, 1.0]})

    model = PlayedRate().fit(train, "sent_off")
    assert model.predict(test).tolist() == pytest.approx([0, 1 / 6, 1 / 3])


def test_career_rate_is_shrunk_towards_the_average():
    model = CareerRate().fit(make_table(seasons=(2021,)), "assists")
    model.average_rate = 0.15
    players = pd.DataFrame(
        {
            "career_minutes": [0, 10, 1800, 9000],
            "career_assists": [0, 1, 10, 40],
            "minutes_last10": [90, 90, 90, 90],
        }
    )

    rates = model.rate(players)
    assert rates.round(3).tolist() == [0.15, 0.247, 0.383, 0.377]
    assert model.predict(players)[0] == pytest.approx(0.15)


def test_baselines_beat_the_constant_on_informative_data():
    results = evaluate(
        make_table(rows_per_season=1000),
        EvaluationParams(first_test_season=2022, last_test_season=2023),
    )
    summary = report(results)

    assert set(results["test_season"]) == {2022, 2023}
    assert set(summary) == set(MODELS)
    assert summary["played"]["constant"]["skill"] == 0
    assert summary["played"]["recent_form"]["skill"] > 0
    assert summary["goals"]["rate_x_minutes"]["skill"] > 0
    assert summary["assists"]["rate_x_minutes"]["skill"] > 0
    assert summary["yellow_card"]["rate_x_played"]["skill"] > 0
    assert summary["sent_off"]["rate_x_played"]["skill"] > 0


@pytest.mark.parametrize(
    ("model_class", "target"),
    [
        (Logistic, "played"),
        (BoostingBinary, "played"),
        (Poisson, "goals"),
        (BoostingCount, "goals"),
        (Poisson, "assists"),
        (BoostingCount, "assists"),
        (Logistic, "yellow_card"),
        (BoostingBinary, "yellow_card"),
        (Logistic, "sent_off"),
        (BoostingBinary, "sent_off"),
    ],
)
def test_learned_models_beat_the_constant(model_class, target):
    train = make_table(seasons=(2021, 2022), rows_per_season=3000, seed=1)
    test = make_table(seasons=(2023,), rows_per_season=3000, seed=2)
    params = EvaluationParams(lightgbm={"n_estimators": 50, "min_child_samples": 20})

    model = model_class(params).fit(train, target)
    prediction = model.predict(test)
    constant = Constant().fit(train, target).predict(test)

    assert model.features == [
        "played_last10",
        "minutes_last10",
        "yellow_card_last10",
        "career_goals_per90",
        "career_assists_per90",
    ]
    assert score(target, test[target].to_numpy(), prediction) < score(
        target, test[target].to_numpy(), constant
    )
    if is_binary(target):
        assert ((prediction >= 0) & (prediction <= 1)).all()


def test_calibration_error():
    y_true = np.array([1, 1, 0, 0])
    assert calibration_error(y_true, np.array([1.0, 1.0, 0.0, 0.0])) == 0
    assert calibration_error(y_true, np.full(4, 0.5)) == 0
    assert calibration_error(y_true, np.array([0.9, 0.9, 0.9, 0.9])) == pytest.approx(0.4)


def test_runs_are_logged_to_mlflow(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup_mlflow(root=tmp_path)
    results = evaluate(
        make_table(), EvaluationParams(first_test_season=2022, last_test_season=2023)
    )

    log_runs(results, EvaluationParams())

    runs = mlflow.search_runs(experiment_names=["walk-forward"])
    parents = runs[runs["tags.mlflow.parentRunId"].isna()]
    assert len(parents) == 20
    assert len(runs) == 20 + 20 * 2
    boosting = parents[parents["tags.model"] == "lightgbm"].iloc[0]
    assert boosting["params.learning_rate"] == "0.05"
    assert (tmp_path / "mlflow.db").exists()


def test_load_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text(
        "evaluation:\n  first_test_season: 2023\nlightgbm:\n  n_estimators: 50\n",
        encoding="utf-8",
    )

    params = load_params(path)
    assert params.first_test_season == 2023
    assert params.lightgbm == {"n_estimators": 50}
    assert load_params(tmp_path / "missing.yaml") == EvaluationParams()


def test_main_writes_the_report(tmp_path):
    make_table().to_parquet(tmp_path / "features.parquet")

    main(
        input_path=tmp_path / "features.parquet",
        params_path=tmp_path / "params.yaml",
        report_path=tmp_path / "evaluation.json",
        track=False,
    )

    summary = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"))
    assert set(summary) == {"played", "goals", "assists", "yellow_card", "sent_off"}
    assert set(summary["goals"]) == {"constant", "rate_x_minutes", "poisson", "lightgbm"}
    assert set(summary["sent_off"]) == {"constant", "rate_x_played", "logistic", "lightgbm"}
    assert "calibration_error" in summary["yellow_card"]["logistic"]
    assert "calibration_error" not in summary["assists"]["poisson"]


def test_artifacts_stay_local_without_a_shared_root(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_ARTIFACT_ROOT", raising=False)

    assert artifact_location(tmp_path, "training") == (tmp_path / "mlruns").as_uri()


def test_a_shared_root_keeps_one_folder_per_experiment(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", "s3://mister-dvc/mlflow/")

    assert artifact_location(tmp_path, "training") == "s3://mister-dvc/mlflow/training"
