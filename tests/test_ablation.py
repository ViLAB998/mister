import json

import mlflow
import numpy as np
import pandas as pd
import pytest

from mister.features import feature_group, feature_groups
from mister.modeling.ablation import ablate, log_runs, main, report
from mister.modeling.evaluate import EvaluationParams, setup_mlflow

PARAMS = EvaluationParams(
    first_test_season=2022,
    last_test_season=2023,
    lightgbm={"n_estimators": 30, "min_child_samples": 20},
)


def make_table(seasons=(2021, 2022, 2023), rows_per_season=600, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for season in seasons:
        n = rows_per_season
        form = rng.uniform(0, 1, n)
        played = rng.uniform(0, 1, n) < form
        minutes = np.where(played, 90, 0)
        rate = rng.uniform(0, 0.8, n)
        parts.append(
            pd.DataFrame(
                {
                    "season": season,
                    "played_last10": form,
                    "season_played": rng.uniform(0, 1, n),
                    "career_goals_per90": rate,
                    "team_elo": rng.normal(1500, 50, n),
                    "opponent_elo": rng.normal(1500, 50, n),
                    "home": rng.integers(0, 2, n),
                    "played": played,
                    "goals": rng.poisson(rate * minutes / 90),
                    "assists": rng.poisson(rate * minutes / 180),
                    "yellow_card": played & (rng.uniform(0, 1, n) < 0.2),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def test_feature_groups():
    assert feature_group("played_last10") == "form"
    assert feature_group("last_started") == "form"
    assert feature_group("days_since_played") == "form"
    assert feature_group("season_goals") == "season"
    assert feature_group("career_goals_per90") == "career"
    assert feature_group("team_elo_expected") == "team"
    assert feature_group("opponent_elo") == "opponent"
    assert feature_group("elo_diff") == "opponent"
    assert feature_group("new_season") == "context"
    assert feature_groups(make_table(seasons=(2021,))) == {
        "form": ["played_last10"],
        "season": ["season_played"],
        "career": ["career_goals_per90"],
        "team": ["team_elo"],
        "opponent": ["opponent_elo"],
        "context": ["home"],
    }


def test_ablation_drops_one_group_at_a_time():
    results = ablate(make_table(), PARAMS)

    assert len(results) == 2 * 4 * 7
    played = results[(results["target"] == "played") & (results["test_season"] == 2022)]
    assert played.set_index("dropped")["features"].to_dict() == {
        "none": 6,
        "form": 5,
        "season": 5,
        "career": 5,
        "team": 5,
        "opponent": 5,
        "context": 5,
    }


def test_report_shows_which_groups_matter():
    summary = report(ablate(make_table(), PARAMS))

    assert set(summary) == {"played", "goals", "assists", "yellow_card"}
    assert summary["played"]["model"] == "lightgbm"
    assert summary["yellow_card"]["model"] == "logistic"
    played = summary["played"]["skill_change_without"]
    goals = summary["goals"]["skill_change_without"]
    assert next(iter(played)) == "form"
    assert played["form"] < -0.1
    assert goals["career"] < -0.05
    assert abs(played["opponent"]) < 0.02


def test_runs_are_logged_to_mlflow(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup_mlflow(root=tmp_path, experiment="ablation")
    results = ablate(make_table(), PARAMS)

    log_runs(results, PARAMS)

    runs = mlflow.search_runs(experiment_names=["ablation"])
    assert len(runs) == 4 * 7
    full = runs[(runs["tags.target"] == "played") & (runs["tags.dropped"] == "none")]
    assert full["metrics.skill_change"].iloc[0] == pytest.approx(0)


def test_main_writes_the_report(tmp_path):
    make_table().to_parquet(tmp_path / "features.parquet")
    (tmp_path / "params.yaml").write_text(
        "evaluation:\n  first_test_season: 2022\n  last_test_season: 2023\n"
        "lightgbm:\n  n_estimators: 30\n  min_child_samples: 20\n",
        encoding="utf-8",
    )

    main(
        input_path=tmp_path / "features.parquet",
        params_path=tmp_path / "params.yaml",
        report_path=tmp_path / "ablation.json",
        track=False,
    )

    summary = json.loads((tmp_path / "ablation.json").read_text(encoding="utf-8"))
    assert set(summary["goals"]["skill_change_without"]) == {
        "form",
        "season",
        "career",
        "team",
        "opponent",
        "context",
    }
