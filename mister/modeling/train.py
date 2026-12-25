from dataclasses import dataclass
import json
from pathlib import Path

import joblib
from loguru import logger
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
import pandas as pd
import typer
import yaml

from mister.config import MODELS_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.modeling.evaluate import (
    MODELS,
    EvaluationParams,
    Model,
    load_params,
    score,
    setup_mlflow,
)

app = typer.Typer()

EXPERIMENT = "training"
BASELINE = "constant"
CHAMPION = "champion"
CHALLENGER = "challenger"
SKILL_TAG = "walk_forward_skill"
REQUIREMENTS = ["lightgbm", "scikit-learn", "pandas", "numpy", "joblib"]


@dataclass(frozen=True)
class RegistryParams:
    skill_tolerance: float = 0.005
    gate_rounds: int = 3
    gate_tolerance: float = 0.0


class Predictor(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.model = joblib.load(context.artifacts["model"])

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return self.model.predict(model_input)


def registered_name(target: str) -> str:
    return f"mister-{target.replace('_', '-')}"


def choose_model(target: str, scores: dict, tolerance: float) -> str:
    candidates = [
        model.name for model in MODELS[target] if model.name != BASELINE and model.name in scores
    ]
    best = max(scores[name]["skill"] for name in candidates)
    return next(name for name in candidates if scores[name]["skill"] >= best - tolerance)


def model_class(target: str, name: str) -> type[Model]:
    return next(model for model in MODELS[target] if model.name == name)


def train(
    table: pd.DataFrame,
    evaluation: dict,
    params: EvaluationParams,
    registry: RegistryParams,
) -> dict[str, tuple[Model, dict]]:
    trained = {}
    for target in MODELS:
        name = choose_model(target, evaluation[target], registry.skill_tolerance)
        model = model_class(target, name)(params).fit(table, target)
        info = {
            "model": name,
            "skill": evaluation[target][name]["skill"],
            "score": evaluation[target][name]["score"],
            "rows": len(table),
            "seasons": f"{table['season'].min()}-{table['season'].max()}",
            "features": len(getattr(model, "features", [])),
        }
        trained[target] = (model, info)
        logger.info(f"{target:11} {name:15} skill {info['skill']:.4f} on {len(table)} rows")
    return trained


def recent_split(table: pd.DataFrame, rounds: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    season = table["season"].max()
    current = table["season"] == season
    last = sorted(table.loc[current, "round"].unique())[-rounds:]
    recent = current & table["round"].isin(last)
    return table[~recent], table[recent]


def recent_scores(
    target: str, names: list[str], table: pd.DataFrame, params: EvaluationParams, rounds: int
) -> dict[str, float]:
    before, recent = recent_split(table, rounds)
    y_true = recent[target].to_numpy()
    return {
        name: score(
            target, y_true, model_class(target, name)(params).fit(before, target).predict(recent)
        )
        for name in dict.fromkeys(names)
    }


def champion(client: MlflowClient, name: str) -> tuple[str | None, str | None]:
    try:
        version = client.get_model_version_by_alias(name, CHAMPION)
    except MlflowException:
        return None, None
    return str(version.version), version.tags.get("model")


def gate(
    target: str,
    challenger: str,
    current: str | None,
    table: pd.DataFrame,
    params: EvaluationParams,
    registry: RegistryParams,
) -> dict:
    if current is None:
        return {"promoted": True}
    scores = recent_scores(target, [challenger, current], table, params, registry.gate_rounds)
    return {
        "promoted": scores[challenger] <= scores[current] + registry.gate_tolerance,
        "champion_model": current,
        "recent_rounds": registry.gate_rounds,
        "recent_score_challenger": scores[challenger],
        "recent_score_champion": scores[current],
    }


def register(
    target: str,
    path: Path,
    info: dict,
    params: EvaluationParams,
    table: pd.DataFrame,
    registry: RegistryParams,
) -> dict:
    client = MlflowClient()
    name = registered_name(target)
    current, current_model = champion(client, name)
    decision = gate(target, info["model"], current_model, table, params, registry)
    with mlflow.start_run(run_name=f"{target}/{info['model']}"):
        mlflow.set_tags(
            {"target": target, "model": info["model"], "promoted": str(decision["promoted"])}
        )
        mlflow.log_params(
            {
                "rows": info["rows"],
                "seasons": info["seasons"],
                "features": info["features"],
                **(params.lightgbm if info["model"] == "lightgbm" else {}),
            }
        )
        mlflow.log_metrics(
            {
                SKILL_TAG: info["skill"],
                "walk_forward_score": info["score"],
                **{
                    key: value for key, value in decision.items() if key.startswith("recent_score")
                },
            }
        )
        logged = mlflow.pyfunc.log_model(
            name="model",
            python_model=Predictor(),
            artifacts={"model": str(path)},
            pip_requirements=REQUIREMENTS,
            registered_model_name=name,
        )

    version = str(logged.registered_model_version)
    client.set_model_version_tag(name, version, SKILL_TAG, str(info["skill"]))
    client.set_model_version_tag(name, version, "model", info["model"])
    client.set_registered_model_alias(name, CHALLENGER, version)

    if decision["promoted"]:
        client.set_registered_model_alias(name, CHAMPION, version)
    return {
        "registered_model": name,
        "version": version,
        **decision,
        "champion_version": version if decision["promoted"] else current,
    }


def load_registry_params(path: Path) -> RegistryParams:
    if not path.exists():
        return RegistryParams()
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return RegistryParams(**values.get("registry", {}))


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "features.parquet",
    evaluation_path: Path = REPORTS_DIR / "evaluation.json",
    params_path: Path = PROJ_ROOT / "params.yaml",
    models_dir: Path = MODELS_DIR,
    report_path: Path = REPORTS_DIR / "train.json",
    track: bool = typer.Option(True, help="Register the models in MLflow."),
) -> None:
    params = load_params(params_path)
    registry = load_registry_params(params_path)
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    table = pd.read_parquet(input_path)
    trained = train(table, evaluation, params, registry)

    models_dir.mkdir(parents=True, exist_ok=True)
    if track:
        setup_mlflow(experiment=EXPERIMENT)
    summary = {}
    for target, (model, info) in trained.items():
        path = models_dir / f"{target}.joblib"
        joblib.dump(model, path)
        summary[target] = {
            **info,
            **(register(target, path, info, params, table, registry) if track else {}),
        }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    logger.success(f"Trained {len(trained)} models")


if __name__ == "__main__":
    app()
