from dataclasses import dataclass, field
import json
import os
from pathlib import Path

from lightgbm import LGBMClassifier, LGBMRegressor
from loguru import logger
import mlflow
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import brier_score_loss, mean_poisson_deviance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import typer
import yaml

from mister.config import PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.features import feature_columns

app = typer.Typer()

EXPERIMENT = "walk-forward"
MIN_RATE = 1e-6
SEED = 42
CALIBRATION_BINS = 10


@dataclass(frozen=True)
class EvaluationParams:
    first_test_season: int = 2022
    last_test_season: int = 2025
    lightgbm: dict = field(
        default_factory=lambda: {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 100,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
        }
    )


class Model:
    name = "model"

    def __init__(self, params: EvaluationParams | None = None, drop: list[str] = ()):
        self.params = params or EvaluationParams()
        self.drop = set(drop)

    def hyperparameters(self) -> dict:
        return {}


class Constant(Model):
    name = "constant"

    def fit(self, train: pd.DataFrame, target: str) -> "Constant":
        self.value = float(train[target].mean())
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return np.full(len(test), self.value)


class RecentShare(Model):
    name = "recent_form"

    def fit(self, train: pd.DataFrame, target: str) -> "RecentShare":
        self.column = f"{target}_last10"
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return test[self.column].fillna(0).to_numpy()


class CareerRate(Model):
    name = "rate_x_minutes"
    prior_minutes = 900

    def fit(self, train: pd.DataFrame, target: str) -> "CareerRate":
        played = train[train["minutes"] > 0]
        self.target = target
        self.average_rate = float(played[target].sum() / played["minutes"].sum() * 90)
        return self

    def rate(self, test: pd.DataFrame) -> pd.Series:
        minutes = test["career_minutes"].fillna(0)
        events = test[f"career_{self.target}"].fillna(0)
        prior_events = self.average_rate * self.prior_minutes / 90
        return (events + prior_events) / (minutes + self.prior_minutes) * 90

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        minutes = test["minutes_last10"].fillna(0)
        return (self.rate(test) * minutes / 90).to_numpy()

    def hyperparameters(self) -> dict:
        return {"prior_minutes": self.prior_minutes}


class PlayedRate(Model):
    name = "rate_x_played"

    def fit(self, train: pd.DataFrame, target: str) -> "PlayedRate":
        self.rate = float(train.loc[train["played"].astype(bool), target].astype(float).mean())
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        return (self.rate * test["played_last10"].fillna(0)).to_numpy()


class Learned(Model):
    def build(self):
        raise NotImplementedError

    def fit(self, train: pd.DataFrame, target: str) -> "Learned":
        self.features = [column for column in feature_columns(train) if column not in self.drop]
        self.estimator = self.build()
        self.estimator.fit(train[self.features].astype(float), train[target].astype(float))
        return self

    def predict(self, test: pd.DataFrame) -> np.ndarray:
        features = test[self.features].astype(float)
        if hasattr(self.estimator, "predict_proba"):
            return self.estimator.predict_proba(features)[:, 1]
        return self.estimator.predict(features)


def linear(estimator):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), estimator
    )


class Logistic(Learned):
    name = "logistic"

    def build(self):
        return linear(LogisticRegression(max_iter=1000))


class Poisson(Learned):
    name = "poisson"

    def build(self):
        return linear(PoissonRegressor(alpha=1e-4, max_iter=1000))


class BoostingBinary(Learned):
    name = "lightgbm"

    def build(self):
        return LGBMClassifier(**self.params.lightgbm, random_state=SEED, verbose=-1)

    def hyperparameters(self) -> dict:
        return self.params.lightgbm


class BoostingCount(Learned):
    name = "lightgbm"

    def build(self):
        return LGBMRegressor(
            objective="poisson", **self.params.lightgbm, random_state=SEED, verbose=-1
        )

    def hyperparameters(self) -> dict:
        return self.params.lightgbm


BINARY_TARGETS = ["played", "yellow_card", "sent_off"]
METRICS = {"binary": "brier", "count": "poisson_deviance"}

MODELS = {
    "played": [Constant, RecentShare, Logistic, BoostingBinary],
    "goals": [Constant, CareerRate, Poisson, BoostingCount],
    "assists": [Constant, CareerRate, Poisson, BoostingCount],
    "yellow_card": [Constant, PlayedRate, Logistic, BoostingBinary],
    "sent_off": [Constant, PlayedRate, Logistic, BoostingBinary],
}


def is_binary(target: str) -> bool:
    return target in BINARY_TARGETS


def folds(seasons: list[int], params: EvaluationParams) -> list[tuple[list[int], int]]:
    return [
        ([s for s in seasons if s < test], test)
        for test in seasons
        if params.first_test_season <= test <= params.last_test_season
        and any(s < test for s in seasons)
    ]


def score(target: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if is_binary(target):
        return float(brier_score_loss(y_true.astype(int), np.clip(y_pred, 0, 1)))
    return float(mean_poisson_deviance(y_true, np.maximum(y_pred, MIN_RATE)))


def calibration_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    bins = np.minimum((np.clip(y_pred, 0, 1) * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    frame = pd.DataFrame({"bin": bins, "pred": y_pred, "true": y_true.astype(float)})
    grouped = frame.groupby("bin").agg(
        pred=("pred", "mean"), true=("true", "mean"), n=("pred", "size")
    )
    return float((grouped["pred"] - grouped["true"]).abs().mul(grouped["n"]).sum() / len(frame))


def evaluate(table: pd.DataFrame, params: EvaluationParams) -> pd.DataFrame:
    rows = []
    for train_seasons, test_season in folds(sorted(table["season"].unique()), params):
        train = table[table["season"].isin(train_seasons)]
        test = table[table["season"] == test_season]
        for target, models in MODELS.items():
            y_true = test[target].to_numpy()
            reference = score(target, y_true, Constant().fit(train, target).predict(test))
            for model_class in models:
                model = model_class(params).fit(train, target)
                y_pred = model.predict(test)
                value = score(target, y_true, y_pred)
                rows.append(
                    {
                        "target": target,
                        "model": model.name,
                        "test_season": int(test_season),
                        "train_seasons": f"{min(train_seasons)}-{max(train_seasons)}",
                        "rows": len(test),
                        "score": value,
                        "skill": 1 - value / reference,
                        "calibration_error": (
                            calibration_error(y_true, y_pred) if is_binary(target) else np.nan
                        ),
                        "hyperparameters": model.hyperparameters(),
                    }
                )
    return pd.DataFrame(rows)


def artifact_location(root: Path, experiment: str) -> str:
    shared = os.getenv("MLFLOW_ARTIFACT_ROOT")
    if shared:
        return f"{shared.rstrip('/')}/{experiment}"
    return (root / "mlruns").as_uri()


def setup_mlflow(root: Path = PROJ_ROOT, experiment: str = EXPERIMENT) -> None:
    default = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", default))
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_location(root, experiment))
    mlflow.set_experiment(experiment)


def fold_metrics(target: str, fold) -> dict:
    metric = METRICS["binary" if is_binary(target) else "count"]
    values = {metric: fold.score, "skill": fold.skill}
    if is_binary(target):
        values["calibration_error"] = fold.calibration_error
    return values


def log_runs(results: pd.DataFrame, params: EvaluationParams) -> None:
    for (target, model), runs in results.groupby(["target", "model"], sort=False):
        with mlflow.start_run(run_name=f"{target}/{model}"):
            mlflow.set_tags({"target": target, "model": model})
            mlflow.log_params(
                {
                    "first_test_season": params.first_test_season,
                    "last_test_season": params.last_test_season,
                    **runs["hyperparameters"].iloc[0],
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
                    mlflow.log_metrics(fold_metrics(target, fold))
            means = runs[["score", "skill", "calibration_error"]].mean()
            mlflow.log_metrics(
                {f"mean_{name}": value for name, value in fold_metrics(target, means).items()}
            )


def report(results: pd.DataFrame) -> dict:
    summary = results.groupby(["target", "model"], sort=False).agg(
        score=("score", "mean"),
        skill=("skill", "mean"),
        calibration_error=("calibration_error", "mean"),
    )
    output = {}
    for (target, model), row in summary.iterrows():
        values = {"score": round(float(row.score), 5), "skill": round(float(row.skill), 4)}
        if is_binary(target):
            values["calibration_error"] = round(float(row.calibration_error), 4)
        output.setdefault(target, {})[model] = values
    return output


def load_params(path: Path) -> EvaluationParams:
    if not path.exists():
        return EvaluationParams()
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    evaluation = dict(values.get("evaluation", {}))
    if "lightgbm" in values:
        evaluation["lightgbm"] = values["lightgbm"]
    return EvaluationParams(**evaluation)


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
                f"{target:11} {model:15} score {values['score']:.5f} skill {values['skill']:.3f}"
            )
    logger.success(f"Walk-forward evaluation on {results['test_season'].nunique()} test seasons")


if __name__ == "__main__":
    app()
