from dataclasses import dataclass
import json
import os
from pathlib import Path

from loguru import logger
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_poisson_deviance
import typer
import yaml

from mister.config import PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR

app = typer.Typer()

EXPERIMENT = "walk-forward"
MIN_RATE = 1e-6


@dataclass(frozen=True)
class EvaluationParams:
    first_test_season: int = 2022
    last_test_season: int = 2025


class Constant:
    name = "constant"

    def fit(self, train: pd.DataFrame, target: str) -> "Constant":
        self.value = float(train[target].mean())
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return np.full(len(test), self.value)


class RecentPlayed:
    name = "recent_form"

    def fit(self, train: pd.DataFrame, target: str) -> "RecentPlayed":
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test["played_last10"].fillna(0).to_numpy()


class GoalRate:
    name = "rate_x_minutes"
    prior_minutes = 900

    def fit(self, train: pd.DataFrame, target: str) -> "GoalRate":
        played = train[train["minutes"] > 0]
        self.average_rate = float(played["goals"].sum() / played["minutes"].sum() * 90)
        return self

    def rate(self, test: pd.DataFrame) -> pd.Series:
        minutes = test["career_minutes"].fillna(0)
        goals = (test["career_goals_per90"] * minutes / 90).fillna(0)
        prior_goals = self.average_rate * self.prior_minutes / 90
        return (goals + prior_goals) / (minutes + self.prior_minutes) * 90

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        minutes = test["minutes_last10"].fillna(0)
        return (self.rate(test) * minutes / 90).to_numpy()


MODELS = {
    "played": [Constant, RecentPlayed],
    "goals": [Constant, GoalRate],
}


def folds(seasons: list[int], params: EvaluationParams) -> list[tuple[list[int], int]]:
    return [
        ([s for s in seasons if s < test], test)
        for test in seasons
        if params.first_test_season <= test <= params.last_test_season
        and any(s < test for s in seasons)
    ]


def score(target: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if target == "played":
        return float(brier_score_loss(y_true.astype(int), np.clip(y_pred, 0, 1)))
    return float(mean_poisson_deviance(y_true, np.maximum(y_pred, MIN_RATE)))


def evaluate(table: pd.DataFrame, params: EvaluationParams) -> pd.DataFrame:
    rows = []
    for train_seasons, test_season in folds(sorted(table["season"].unique()), params):
        train = table[table["season"].isin(train_seasons)]
        test = table[table["season"] == test_season]
        for target, models in MODELS.items():
            y_true = test[target].to_numpy()
            reference = score(target, y_true, Constant().fit(train, target).predict(test))
            for model_class in models:
                model = model_class().fit(train, target)
                value = score(target, y_true, model.predict(test))
                rows.append(
                    {
                        "target": target,
                        "model": model.name,
                        "test_season": int(test_season),
                        "train_seasons": f"{min(train_seasons)}-{max(train_seasons)}",
                        "rows": len(test),
                        "score": value,
                        "skill": 1 - value / reference,
                    }
                )
    return pd.DataFrame(rows)


def setup_mlflow(root: Path = PROJ_ROOT) -> None:
    default = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)


def log_runs(results: pd.DataFrame, params: EvaluationParams) -> None:
    metric = {"played": "brier", "goals": "poisson_deviance"}
    for (target, model), runs in results.groupby(["target", "model"], sort=False):
        with mlflow.start_run(run_name=f"{target}/{model}"):
            mlflow.set_tags({"target": target, "model": model})
            mlflow.log_params(
                {
                    "first_test_season": params.first_test_season,
                    "last_test_season": params.last_test_season,
                }
            )
            for fold in runs.itertuples():
                with mlflow.start_run(
                    run_name=f"{target}/{model}/{fold.test_season}", nested=True
                ):
                    mlflow.set_tags({"target": target, "model": model})
                    mlflow.log_params(
                        {"test_season": fold.test_season, "train_seasons": fold.train_seasons}
                    )
                    mlflow.log_metrics({metric[target]: fold.score, "skill": fold.skill})
            mlflow.log_metrics(
                {
                    f"mean_{metric[target]}": runs["score"].mean(),
                    "mean_skill": runs["skill"].mean(),
                }
            )


def report(results: pd.DataFrame) -> dict:
    summary = results.groupby(["target", "model"], sort=False).agg(
        score=("score", "mean"), skill=("skill", "mean")
    )
    return {
        target: {
            model: {"score": round(float(row.score), 5), "skill": round(float(row.skill), 4)}
            for (_, model), row in group.iterrows()
        }
        for target, group in summary.groupby(level="target", sort=False)
    }


def load_params(path: Path) -> EvaluationParams:
    if not path.exists():
        return EvaluationParams()
    values = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("evaluation", {})
    return EvaluationParams(**values)


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "features.parquet",
    params_path: Path = PROJ_ROOT / "params.yaml",
    report_path: Path = REPORTS_DIR / "evaluation.json",
    track: bool = typer.Option(True, help="Log the runs to MLflow."),
) -> None:
    params = load_params(params_path)
    results = evaluate(pd.read_parquet(input_path), params)
    if track:
        setup_mlflow()
        log_runs(results, params)

    summary = report(results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for target, models in summary.items():
        for model, values in models.items():
            logger.info(
                f"{target:6} {model:15} score {values['score']:.5f} skill {values['skill']:.3f}"
            )
    logger.success(f"Walk-forward evaluation on {results['test_season'].nunique()} test seasons")


if __name__ == "__main__":
    app()
