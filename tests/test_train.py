import json

import joblib
import mlflow
from mlflow import MlflowClient
import numpy as np
import pandas as pd

from mister.modeling.evaluate import EvaluationParams, setup_mlflow
from mister.modeling.train import (
    CHALLENGER,
    CHAMPION,
    RegistryParams,
    choose_model,
    gate,
    load_registry_params,
    main,
    recent_split,
    register,
    registered_name,
    train,
)

PARAMS = EvaluationParams(lightgbm={"n_estimators": 20, "min_child_samples": 20})


def make_table(rows=400, seed=0):
    rng = np.random.default_rng(seed)
    form = rng.uniform(0, 1, rows)
    played = rng.uniform(0, 1, rows) < form
    minutes = np.where(played, 90, 0)
    rate = rng.uniform(0, 0.6, rows)
    return pd.DataFrame(
        {
            "season": np.repeat([2024, 2025], rows // 2),
            "round": np.tile(np.repeat([1, 2, 3, 4, 5], rows // 10), 2),
            "played_last10": form,
            "minutes_last10": form * 90,
            "yellow_card_last10": form * 0.1,
            "career_minutes": 3000.0,
            "career_goals": np.round(rate * 3000 / 90),
            "career_assists": np.round(rate * 1500 / 90),
            "career_goals_per90": rate,
            "played": played,
            "minutes": minutes,
            "goals": rng.poisson(rate * minutes / 90),
            "assists": rng.poisson(rate * minutes / 180),
            "yellow_card": played & (rng.uniform(0, 1, rows) < 0.2),
            "sent_off": played & (rng.uniform(0, 1, rows) < 0.05),
        }
    )


def scores(**skills):
    return {name: {"score": 1 - skill, "skill": skill} for name, skill in skills.items()}


EVALUATION = {
    "played": scores(constant=0, recent_form=0.38, logistic=0.50, lightgbm=0.51),
    "goals": scores(constant=0, rate_x_minutes=0.19, poisson=0.20, lightgbm=0.22),
    "assists": scores(constant=0, rate_x_minutes=0.12, poisson=0.15, lightgbm=0.15),
    "yellow_card": scores(constant=0, rate_x_played=0.024, logistic=0.039, lightgbm=0.031),
    "sent_off": scores(constant=0, rate_x_played=0.001, logistic=0.0011, lightgbm=-0.003),
}


def test_choose_model_prefers_the_simplest_within_tolerance():
    assert choose_model("played", EVALUATION["played"], 0.005) == "lightgbm"
    assert choose_model("played", EVALUATION["played"], 0.02) == "logistic"
    assert choose_model("assists", EVALUATION["assists"], 0.005) == "poisson"
    assert choose_model("yellow_card", EVALUATION["yellow_card"], 0.005) == "logistic"
    assert choose_model("sent_off", EVALUATION["sent_off"], 0.005) == "rate_x_played"
    assert choose_model("sent_off", EVALUATION["sent_off"], 1.0) == "rate_x_played"


def test_train_fits_the_chosen_model_of_every_target():
    trained = train(make_table(), EVALUATION, PARAMS, RegistryParams())

    assert {target: info["model"] for target, (_, info) in trained.items()} == {
        "played": "lightgbm",
        "goals": "lightgbm",
        "assists": "poisson",
        "yellow_card": "logistic",
        "sent_off": "rate_x_played",
    }
    model, info = trained["played"]
    assert info["rows"] == 400
    assert info["seasons"] == "2024-2025"
    assert model.predict(make_table(rows=10, seed=1)).shape == (10,)


def test_recent_split_holds_out_the_last_rounds_of_the_last_season():
    before, recent = recent_split(make_table(), 2)

    assert set(zip(recent["season"], recent["round"], strict=True)) == {(2025, 4), (2025, 5)}
    assert len(before) + len(recent) == 400
    assert not ((before["season"] == 2025) & (before["round"] >= 4)).any()


def test_gate_compares_challenger_and_champion_on_the_same_recent_rounds():
    table = make_table()

    assert gate("goals", "lightgbm", None, table, PARAMS, RegistryParams()) == {"promoted": True}
    same = gate("goals", "lightgbm", "lightgbm", table, PARAMS, RegistryParams())
    worse = gate("goals", "constant", "lightgbm", table, PARAMS, RegistryParams())
    tolerated = gate(
        "goals", "constant", "lightgbm", table, PARAMS, RegistryParams(gate_tolerance=1)
    )

    assert same["promoted"]
    assert same["recent_score_challenger"] == same["recent_score_champion"]
    assert not worse["promoted"]
    assert worse["recent_score_challenger"] > worse["recent_score_champion"]
    assert worse["champion_model"] == "lightgbm"
    assert worse["recent_rounds"] == 3
    assert tolerated["promoted"]


def test_registry_promotes_only_a_challenger_at_least_as_good(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup_mlflow(root=tmp_path, experiment="training")
    table = make_table()
    model, info = train(table, EVALUATION, PARAMS, RegistryParams())["goals"]
    path = tmp_path / "goals.joblib"
    joblib.dump(model, path)
    registry = RegistryParams()

    first = register("goals", path, info, PARAMS, table, registry)
    worse = register("goals", path, {**info, "model": "constant"}, PARAMS, table, registry)
    again = register("goals", path, info, PARAMS, table, registry)

    assert (first["version"], first["promoted"]) == ("1", True)
    assert (worse["version"], worse["promoted"], worse["champion_version"]) == ("2", False, "1")
    assert (again["version"], again["promoted"]) == ("3", True)
    client = MlflowClient()
    name = registered_name("goals")
    assert str(client.get_model_version_by_alias(name, CHAMPION).version) == "3"
    assert str(client.get_model_version_by_alias(name, CHALLENGER).version) == "3"
    rejected = client.get_run(client.get_model_version(name, "2").run_id)
    assert rejected.data.tags["promoted"] == "False"
    assert (
        rejected.data.metrics["recent_score_challenger"]
        > rejected.data.metrics["recent_score_champion"]
    )

    loaded = mlflow.pyfunc.load_model(f"models:/{name}@{CHAMPION}")
    table = make_table(rows=10, seed=1)
    assert np.allclose(loaded.predict(table), model.predict(table))


def test_load_registry_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("registry:\n  skill_tolerance: 0.01\n  gate_rounds: 5\n", encoding="utf-8")

    assert load_registry_params(path) == RegistryParams(skill_tolerance=0.01, gate_rounds=5)
    assert load_registry_params(tmp_path / "missing.yaml") == RegistryParams()


def test_main_saves_the_models_and_the_report(tmp_path):
    make_table().to_parquet(tmp_path / "features.parquet")
    (tmp_path / "evaluation.json").write_text(json.dumps(EVALUATION), encoding="utf-8")

    main(
        input_path=tmp_path / "features.parquet",
        evaluation_path=tmp_path / "evaluation.json",
        params_path=tmp_path / "params.yaml",
        models_dir=tmp_path / "models",
        report_path=tmp_path / "train.json",
        track=False,
    )

    assert sorted(path.name for path in (tmp_path / "models").iterdir()) == [
        "assists.joblib",
        "goals.joblib",
        "played.joblib",
        "sent_off.joblib",
        "yellow_card.joblib",
    ]
    summary = json.loads((tmp_path / "train.json").read_text(encoding="utf-8"))
    assert summary["sent_off"]["model"] == "rate_x_played"
    assert summary["played"]["features"] == 4
    assert summary["sent_off"]["features"] == 0
    model = joblib.load(tmp_path / "models" / "played.joblib")
    assert model.predict(make_table(rows=10, seed=1)).shape == (10,)
