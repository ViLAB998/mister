import json
import os
from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from mister.adapters.outbound.postgres import create_tables, engine_for, publish
from mister.config import PROCESSED_DATA_DIR, REPORTS_DIR

app = typer.Typer()


@app.command()
def main(
    scores_path: Path = PROCESSED_DATA_DIR / "scores.parquet",
    projection_path: Path = PROCESSED_DATA_DIR / "projection.parquet",
    train_report_path: Path = REPORTS_DIR / "train.json",
    report_path: Path = REPORTS_DIR / "publish.json",
    backtest_path: Path = PROCESSED_DATA_DIR / "backtest.parquet",
) -> None:
    url = os.getenv("DATABASE_URL")
    if not url:
        logger.error("DATABASE_URL is not set: add it to .env")
        raise typer.Exit(code=1)
    engine = engine_for(url)
    create_tables(engine)
    scores = pd.read_parquet(scores_path)
    run_id = publish(
        engine,
        scores,
        json.loads(train_report_path.read_text(encoding="utf-8")),
        pd.read_parquet(projection_path),
        pd.read_parquet(backtest_path) if backtest_path.exists() else None,
    )

    report = {
        "run_id": run_id,
        "season": int(scores["season"].iloc[0]),
        "round": int(scores["round"].iloc[0]),
        "players": len(scores),
        "matches": int(scores["match_id"].nunique()),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.success(f"Run {run_id}: round {report['round']} published, {report['players']} players")


if __name__ == "__main__":
    app()
