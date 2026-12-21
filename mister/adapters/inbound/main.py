from fastapi import FastAPI

from mister.adapters.inbound.api import create_app
from mister.adapters.outbound.parquet_forecasts import ParquetForecastRepository
from mister.adapters.outbound.train_report import TrainReportCatalog
from mister.config import PROCESSED_DATA_DIR, REPORTS_DIR


def create() -> FastAPI:
    return create_app(
        forecasts=ParquetForecastRepository(PROCESSED_DATA_DIR / "scores.parquet"),
        models=TrainReportCatalog(REPORTS_DIR / "train.json"),
    )
