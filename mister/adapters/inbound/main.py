import os

from fastapi import FastAPI

from mister.adapters.inbound.api import create_app
from mister.adapters.outbound.parquet_forecasts import ParquetForecastRepository
from mister.adapters.outbound.postgres import (
    PostgresForecastRepository,
    PostgresModelCatalog,
    engine_for,
)
from mister.adapters.outbound.pulp_solver import PulpLineupSolver
from mister.adapters.outbound.train_report import TrainReportCatalog
from mister.application.ports.outbound import ForecastRepository, ModelCatalog
from mister.application.use_cases.lineup import BuildLineupService
from mister.application.use_cases.models import ListChampionModelsService
from mister.application.use_cases.predictions import (
    GetPlayerForecastService,
    RankNextRoundService,
)
from mister.config import PROCESSED_DATA_DIR, REPORTS_DIR


def build_app(forecasts: ForecastRepository, models: ModelCatalog) -> FastAPI:
    return create_app(
        rank_next_round=RankNextRoundService(forecasts),
        get_player_forecast=GetPlayerForecastService(forecasts),
        list_champion_models=ListChampionModelsService(models),
        build_lineup=BuildLineupService(forecasts, PulpLineupSolver()),
    )


def create() -> FastAPI:
    url = os.getenv("DATABASE_URL")
    if url:
        engine = engine_for(url)
        return build_app(PostgresForecastRepository(engine), PostgresModelCatalog(engine))
    return build_app(
        ParquetForecastRepository(PROCESSED_DATA_DIR / "scores.parquet"),
        TrainReportCatalog(REPORTS_DIR / "train.json"),
    )
