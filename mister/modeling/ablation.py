import json
from pathlib import Path

from loguru import logger
import mlflow
import pandas as pd
import typer

from mister.config import PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.features import feature_groups
from mister.modeling.evaluate import (
    BoostingBinary,
    BoostingCount,
    Constant,
    EvaluationParams,
    Logistic,
    folds,
    load_params,
    score,
    setup_mlflow,
)

app = typer.Typer()

EXPERIMENT = "ablation"
ALL_FEATURES = "none"
PRODUCTION_MODELS = {
    "played": BoostingBinary,
    "goals": BoostingCount,
    "assists": BoostingCount,
    "yellow_card": Logistic,
}


def ablate(table: pd.DataFrame, params: EvaluationParams) -> pd.DataFrame:
    variants = {ALL_FEATURES: [], **feature_groups(table)}
    rows = []
    for train_seasons, test_season in folds(sorted(table["season"].unique()), params):
        train = table[table["season"].isin(train_seasons)]
        test = table[table["season"] == test_season]
        for target, model_class in PRODUCTION_MODELS.items():
            y_true = test[target].to_numpy()
            reference = score(target, y_true, Constant().fit(train, target).predict(test))
            for dropped, columns in variants.items():
                model = model_class(params, drop=columns).fit(train, target)
                value = score(target, y_true, model.predict(test))
                rows.append(
                    {
                        "target": target,
                        "model": model.name,
                        "dropped": dropped,
                        "features": len(model.features),
                        "test_season": int(test_season),
                        "score": value,
                        "skill": 1 - value / reference,
                    }
                )
    return pd.DataFrame(rows)


def report(results: pd.DataFrame) -> dict:
    means = results.groupby(["target", "dropped"], sort=False)["skill"].mean()
    output = {}
    for target, runs in results.groupby("target", sort=False):
        full = means[(target, ALL_FEATURES)]
        changes = {
            dropped: round(float(means[(target, dropped)] - full), 4)
            for dropped in runs["dropped"].unique()
            if dropped != ALL_FEATURES
        }
        output[target] = {
            "model": runs["model"].iloc[0],
            "skill": round(float(full), 4),
            "skill_change_without": dict(sorted(changes.items(), key=lambda item: item[1])),
        }
    return output


def log_runs(results: pd.DataFrame, params: EvaluationParams) -> None:
    for (target, dropped), runs in results.groupby(["target", "dropped"], sort=False):
        full = results[(results["target"] == target) & (results["dropped"] == ALL_FEATURES)]
        with mlflow.start_run(run_name=f"{target}/without_{dropped}"):
            mlflow.set_tags({"target": target, "model": runs["model"].iloc[0], "dropped": dropped})
            mlflow.log_params(
                {
                    "first_test_season": params.first_test_season,
                    "last_test_season": params.last_test_season,
                    "features": int(runs["features"].iloc[0]),
                }
            )
            mlflow.log_metrics(
                {
                    "mean_score": float(runs["score"].mean()),
                    "mean_skill": float(runs["skill"].mean()),
                    "skill_change": float(runs["skill"].mean() - full["skill"].mean()),
                }
            )


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "features.parquet",
    params_path: Path = PROJ_ROOT / "params.yaml",
    report_path: Path = REPORTS_DIR / "ablation.json",
    track: bool = typer.Option(True, help="Log the runs to MLflow."),
) -> None:
    params = load_params(params_path)
    results = ablate(pd.read_parquet(input_path), params)
    if track:
        setup_mlflow(experiment=EXPERIMENT)
        log_runs(results, params)

    summary = report(results)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for target, values in summary.items():
        changes = ", ".join(f"{k} {v:+.3f}" for k, v in values["skill_change_without"].items())
        logger.info(f"{target:11} skill {values['skill']:.3f} | without: {changes}")
    logger.success(f"Feature-group ablation on {results['test_season'].nunique()} test seasons")


if __name__ == "__main__":
    app()
