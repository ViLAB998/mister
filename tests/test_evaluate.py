import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from mister.modeling.evaluate import (
    Constant,
    EvaluationParams,
    GoalRate,
    RecentPlayed,
    evaluate,
    folds,
    load_params,
    log_runs,
    main,
    report,
    score,
    setup_mlflow,
)


def make_table(seasons=(2021, 2022, 2023), rows_per_season=200, seed=0):
    """Synthetic feature table where recent form drives playing and minutes drive goals."""
    rng = np.random.default_rng(seed)
    parts = []
    for season in seasons:
        form = rng.uniform(0, 1, rows_per_season)
        played = rng.uniform(0, 1, rows_per_season) < form
        minutes = np.where(played, rng.integers(10, 91, rows_per_season), 0)
        rate = rng.uniform(0, 0.6, rows_per_season)
        goals = rng.poisson(rate * minutes / 90)
        no_minutes = rng.uniform(0, 1, rows_per_season) < 0.1
        parts.append(
            pd.DataFrame(
                {
                    "season": season,
                    "played_last10": form,
                    "minutes_last10": form * 80,
                    "career_minutes": np.where(no_minutes, 0, 3000),
                    "career_goals_per90": np.where(no_minutes, np.nan, rate),
                    "played": played,
                    "minutes": minutes,
                    "goals": goals,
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
    assert np.allclose(RecentPlayed().fit(table, "played").predict(table), table["played_last10"])


def test_goal_rate_is_shrunk_towards_the_average():
    model = GoalRate()
    model.average_rate = 0.15
    players = pd.DataFrame(
        {
            "career_minutes": [0, 10, 1800, 9000],
            "career_goals_per90": [np.nan, 9.0, 0.5, 0.4],
            "minutes_last10": [90, 90, 90, 90],
        }
    )

    rates = model.rate(players)
    assert rates.round(3).tolist() == [0.15, 0.247, 0.383, 0.377]
    assert model.predict(players)[0] == pytest.approx(0.15)


def test_baselines_beat_the_constant_on_informative_data():
    results = evaluate(
        make_table(), EvaluationParams(first_test_season=2022, last_test_season=2023)
    )
    summary = report(results)

    assert set(results["test_season"]) == {2022, 2023}
    assert summary["played"]["constant"]["skill"] == 0
    assert summary["played"]["recent_form"]["skill"] > 0
    assert summary["goals"]["rate_x_minutes"]["skill"] > 0


def test_runs_are_logged_to_mlflow(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup_mlflow(root=tmp_path)
    results = evaluate(
        make_table(), EvaluationParams(first_test_season=2022, last_test_season=2023)
    )

    log_runs(results, EvaluationParams())

    runs = mlflow.search_runs(experiment_names=["walk-forward"])
    parents = runs[runs["tags.mlflow.parentRunId"].isna()]
    assert len(parents) == 4  # 2 targets x 2 models
    assert len(runs) == 4 + 4 * 2  # plus one nested run per fold
    assert (tmp_path / "mlflow.db").exists()


def test_load_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("evaluation:\n  first_test_season: 2023\n", encoding="utf-8")

    assert load_params(path) == EvaluationParams(first_test_season=2023)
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
    assert set(summary) == {"played", "goals"}
    assert set(summary["goals"]) == {"constant", "rate_x_minutes"}
