from dataclasses import asdict, dataclass
import json
from pathlib import Path

from loguru import logger
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import typer
import yaml

from mister.config import FIGURES_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.features import feature_columns
from mister.modeling.evaluate import setup_mlflow
from mister.modeling.predict import PREDICTIONS

app = typer.Typer()

EXPERIMENT = "monitoring"
BINS = 10
EPSILON = 1e-4


@dataclass(frozen=True)
class MonitoringParams:
    drift_rounds: int = 3
    psi_alert: float = 0.25
    min_rank_correlation: float = 0.5
    max_played_brier: float = 0.15


def psi(reference: np.ndarray, current: np.ndarray, bins: int = BINS) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    known = reference[~np.isnan(reference)]
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    edges = (
        np.unique(np.quantile(known, np.linspace(0, 1, bins + 1)[1:-1]))
        if len(known)
        else np.array([])
    )

    def shares(values: np.ndarray) -> np.ndarray:
        index = np.where(
            np.isnan(values), len(edges) + 1, np.searchsorted(edges, values, side="right")
        )
        counts = np.bincount(index.astype(int), minlength=len(edges) + 2)
        return np.clip(counts / len(values), EPSILON, None)

    expected, actual = shares(reference), shares(current)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def known(values: dict[str, float]) -> dict[str, float]:
    return {name: value for name, value in values.items() if not np.isnan(value)}


def feature_drift(table: pd.DataFrame, rounds: int) -> dict[str, float]:
    season = table["season"].max()
    current_rows = table["season"] == season
    last = sorted(table.loc[current_rows, "round"].unique())[-rounds:]
    current = table[current_rows & table["round"].isin(last)]
    reference = table[(table["season"] < season) & table["round"].isin(last)]
    return known(
        {
            column: round(
                psi(reference[column].to_numpy(float), current[column].to_numpy(float)), 4
            )
            for column in feature_columns(table)
        }
    )


def prediction_drift(checked: pd.DataFrame, predictions: pd.DataFrame, rounds: int) -> dict:
    last = sorted(checked["round"].unique())[-rounds:]
    reference = checked[checked["round"].isin(last)]
    return known(
        {
            column: round(
                psi(reference[column].to_numpy(float), predictions[column].to_numpy(float)), 4
            )
            for column in PREDICTIONS.values()
        }
    )


def alerts(latest: dict, drift: dict, params: MonitoringParams) -> list[dict]:
    found = []
    rank = latest["model"]["rank_correlation"]
    if rank < params.min_rank_correlation:
        found.append(
            {
                "kind": "performance",
                "name": "rank_correlation",
                "value": rank,
                "threshold": params.min_rank_correlation,
            }
        )
    brier = latest["played_brier"]
    if brier > params.max_played_brier:
        found.append(
            {
                "kind": "performance",
                "name": "played_brier",
                "value": brier,
                "threshold": params.max_played_brier,
            }
        )
    if rank < latest["baseline"]["rank_correlation"]:
        found.append(
            {
                "kind": "performance",
                "name": "rank_correlation_below_recent_form",
                "value": rank,
                "threshold": latest["baseline"]["rank_correlation"],
            }
        )
    for group, values in drift.items():
        for name, value in sorted(values.items()):
            if value > params.psi_alert:
                found.append(
                    {
                        "kind": f"{group}_drift",
                        "name": name,
                        "value": value,
                        "threshold": params.psi_alert,
                    }
                )
    return found


def trend(backtest: dict, params: MonitoringParams, path: Path) -> None:
    rounds = sorted(int(r) for r in backtest["by_round"])
    rows = [backtest["by_round"][str(r)] for r in rounds]
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    panels = [
        (
            axes[0, 0],
            "Rank correlation of points",
            {
                "model": [r["model"]["rank_correlation"] for r in rows],
                "recent form": [r["baseline"]["rank_correlation"] for r in rows],
            },
            params.min_rank_correlation,
        ),
        (
            axes[0, 1],
            "Brier score of playing",
            {"model": [r["played_brier"] for r in rows]},
            params.max_played_brier,
        ),
        (
            axes[1, 0],
            "Mean points of the top 10",
            {
                "model": [r["model"]["top_points"] for r in rows],
                "recent form": [r["baseline"]["top_points"] for r in rows],
                "best 10": [r["best_points"] for r in rows],
            },
            None,
        ),
        (
            axes[1, 1],
            "Goals in the round",
            {"expected": [r["exp_goals"] for r in rows], "actual": [r["goals"] for r in rows]},
            None,
        ),
    ]
    for axis, title, series, threshold in panels:
        for label, values in series.items():
            axis.plot(rounds, values, marker="o", markersize=3, label=label)
        if threshold is not None:
            axis.axhline(threshold, color="grey", linestyle="--", linewidth=1, label="alert")
        axis.set_title(title, fontsize=10)
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    for axis in axes[1]:
        axis.set_xlabel("Round")
    figure.suptitle(f"Season {backtest['season']}, walk-forward by round")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)


def monitor(
    table: pd.DataFrame,
    checked: pd.DataFrame,
    predictions: pd.DataFrame,
    backtest: dict,
    params: MonitoringParams,
) -> dict:
    latest_round = max(int(r) for r in backtest["by_round"])
    latest = backtest["by_round"][str(latest_round)]
    drift = {
        "feature": feature_drift(table, params.drift_rounds),
        "prediction": prediction_drift(checked, predictions, params.drift_rounds),
    }
    return {
        "season": backtest["season"],
        "round": latest_round,
        "next_round": int(predictions["round"].max()),
        "latest": latest,
        "max_feature_psi": max(drift["feature"].values(), default=0.0),
        "max_prediction_psi": max(drift["prediction"].values(), default=0.0),
        "drift": drift,
        "alerts": alerts(latest, drift, params),
    }


def log_monitoring(report: dict, backtest: dict, figure: Path, report_path: Path) -> None:
    with mlflow.start_run(run_name=f"{report['season']} round {report['round']}"):
        mlflow.set_tags(
            {"season": report["season"], "round": report["round"], "alerts": len(report["alerts"])}
        )
        for name, values in backtest["by_round"].items():
            mlflow.log_metrics(
                {
                    "played_accuracy": values["played_accuracy"],
                    "played_brier": values["played_brier"],
                    "exp_goals": values["exp_goals"],
                    "goals": values["goals"],
                    "rank_correlation": values["model"]["rank_correlation"],
                    "rank_correlation_recent_form": values["baseline"]["rank_correlation"],
                    "top_points": values["model"]["top_points"],
                    "top_points_recent_form": values["baseline"]["top_points"],
                    "error": values["model"]["error"],
                },
                step=int(name),
            )
        mlflow.log_metrics(
            {
                "max_feature_psi": report["max_feature_psi"],
                "max_prediction_psi": report["max_prediction_psi"],
                **{f"psi_{name}": value for name, value in report["drift"]["prediction"].items()},
            }
        )
        mlflow.log_artifact(str(figure))
        mlflow.log_artifact(str(report_path))


def load_monitoring_params(path: Path) -> MonitoringParams:
    if not path.exists():
        return MonitoringParams()
    values = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return MonitoringParams(**values.get("monitoring", {}))


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "features.parquet",
    backtest_path: Path = PROCESSED_DATA_DIR / "backtest.parquet",
    predictions_path: Path = PROCESSED_DATA_DIR / "predictions.parquet",
    backtest_report_path: Path = REPORTS_DIR / "backtest.json",
    params_path: Path = PROJ_ROOT / "params.yaml",
    figure_path: Path = FIGURES_DIR / "monitoring.png",
    report_path: Path = REPORTS_DIR / "monitoring.json",
    track: bool = typer.Option(True, help="Log the monitoring run to MLflow."),
) -> None:
    params = load_monitoring_params(params_path)
    backtest = json.loads(backtest_report_path.read_text(encoding="utf-8"))
    report = monitor(
        pd.read_parquet(input_path),
        pd.read_parquet(backtest_path),
        pd.read_parquet(predictions_path),
        backtest,
        params,
    )
    report["params"] = asdict(params)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    trend(backtest, params, figure_path)
    if track:
        setup_mlflow(experiment=EXPERIMENT)
        log_monitoring(report, backtest, figure_path, report_path)
    for alert in report["alerts"]:
        logger.warning(
            f"{alert['kind']}: {alert['name']} {alert['value']:.4f} (threshold {alert['threshold']})"
        )
    logger.success(
        f"Round {report['round']}: {len(report['alerts'])} alerts, max feature PSI "
        f"{report['max_feature_psi']:.3f}, max prediction PSI {report['max_prediction_psi']:.3f}"
    )


if __name__ == "__main__":
    app()
