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
    load_registry_params,
    main,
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


def test_registry_promotes_only_a_challenger_at_least_as_good(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup_mlflow(root=tmp_path, experiment="training")
    model, info = train(make_table(), EVALUATION, PARAMS, RegistryParams())["goals"]
    path = tmp_path / "goals.joblib"
    joblib.dump(model, path)

    first = register("goals", path, info, PARAMS)
    worse = register("goals", path, {**info, "skill": info["skill"] - 0.01}, PARAMS)
    better = register("goals", path, {**info, "skill": info["skill"] + 0.01}, PARAMS)

    assert (first["version"], first["promoted"]) == ("1", True)
    assert (worse["version"], worse["promoted"], worse["champion_version"]) == ("2", False, "1")
    assert (better["version"], better["promoted"]) == ("3", True)
    client = MlflowClient()
    name = registered_name("goals")
    assert str(client.get_model_version_by_alias(name, CHAMPION).version) == "3"
    assert str(client.get_model_version_by_alias(name, CHALLENGER).version) == "3"

    loaded = mlflow.pyfunc.load_model(f"models:/{name}@{CHAMPION}")
    table = make_table(rows=10, seed=1)
    assert np.allclose(loaded.predict(table), model.predict(table))


def test_load_registry_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("registry:\n  skill_tolerance: 0.01\n", encoding="utf-8")

    assert load_registry_params(path).skill_tolerance == 0.01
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
