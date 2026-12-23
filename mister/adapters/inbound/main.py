import os

from fastapi import FastAPI

from mister.adapters.inbound.api import create_app
from mister.adapters.inbound.mcp_server import create_mcp
from mister.adapters.outbound.parquet_forecasts import ParquetForecastRepository
from mister.adapters.outbound.parquet_projection import ParquetProjectionRepository
from mister.adapters.outbound.postgres import (
    PostgresForecastRepository,
    PostgresModelCatalog,
    PostgresProjectionRepository,
    engine_for,
)
from mister.adapters.outbound.pulp_solver import PulpAuctionSolver, PulpLineupSolver
from mister.adapters.outbound.train_report import TrainReportCatalog
from mister.application.ports.inbound import UseCases
from mister.application.ports.outbound import (
    ForecastRepository,
    ModelCatalog,
    ProjectionRepository,
)
from mister.application.use_cases.auction import (
    AdviseAuctionService,
    FindSimilarPlayersService,
    GetAuctionPricesService,
)
from mister.application.use_cases.lineup import BuildLineupService
from mister.application.use_cases.models import ListChampionModelsService
from mister.application.use_cases.predictions import (
    GetPlayerForecastService,
    RankNextRoundService,
)
from mister.application.use_cases.projections import RankSeasonService
from mister.config import PROCESSED_DATA_DIR, REPORTS_DIR


def use_cases(
    forecasts: ForecastRepository, models: ModelCatalog, projections: ProjectionRepository
) -> UseCases:
    return UseCases(
        rank_next_round=RankNextRoundService(forecasts),
        get_player_forecast=GetPlayerForecastService(forecasts),
        list_champion_models=ListChampionModelsService(models),
        build_lineup=BuildLineupService(forecasts, PulpLineupSolver()),
        rank_season=RankSeasonService(projections),
        get_auction_prices=GetAuctionPricesService(projections),
        advise_auction=AdviseAuctionService(projections, PulpAuctionSolver()),
        find_similar_players=FindSimilarPlayersService(projections),
    )


def build_app(
    forecasts: ForecastRepository, models: ModelCatalog, projections: ProjectionRepository
) -> FastAPI:
    wired = use_cases(forecasts, models, projections)
    return create_app(wired, create_mcp(wired))


def create() -> FastAPI:
    url = os.getenv("DATABASE_URL")
    if url:
        engine = engine_for(url)
        return build_app(
            PostgresForecastRepository(engine),
            PostgresModelCatalog(engine),
            PostgresProjectionRepository(engine),
        )
    return build_app(
        ParquetForecastRepository(PROCESSED_DATA_DIR / "scores.parquet"),
        TrainReportCatalog(REPORTS_DIR / "train.json"),
        ParquetProjectionRepository(PROCESSED_DATA_DIR / "projection.parquet"),
    )
