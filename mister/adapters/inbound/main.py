from collections.abc import Sequence
import os

from fastapi import FastAPI

from mister.adapters.inbound.api import create_app
from mister.adapters.inbound.mcp_server import create_mcp
from mister.adapters.outbound.parquet_checks import ParquetCheckRepository
from mister.adapters.outbound.parquet_forecasts import ParquetForecastRepository
from mister.adapters.outbound.parquet_projection import ParquetProjectionRepository
from mister.adapters.outbound.postgres import (
    PostgresCheckRepository,
    PostgresForecastRepository,
    PostgresModelCatalog,
    PostgresProjectionRepository,
    engine_for,
)
from mister.adapters.outbound.pulp_solver import PulpAuctionSolver, PulpLineupSolver
from mister.adapters.outbound.train_report import TrainReportCatalog
from mister.application.ports.inbound import UseCases
from mister.application.ports.outbound import (
    CheckRepository,
    ForecastRepository,
    ModelCatalog,
    ProjectionRepository,
)
from mister.application.use_cases.auction import (
    AdviseAuctionService,
    FindSimilarPlayersService,
    GetAuctionPricesService,
)
from mister.application.use_cases.checks import ReviewRoundService, ReviewRoundsService
from mister.application.use_cases.lineup import BuildLineupService
from mister.application.use_cases.models import ListChampionModelsService
from mister.application.use_cases.predictions import (
    GetPlayerForecastService,
    RankNextRoundService,
)
from mister.application.use_cases.projections import RankSeasonService
from mister.config import PROCESSED_DATA_DIR, REPORTS_DIR


def use_cases(
    forecasts: ForecastRepository,
    models: ModelCatalog,
    projections: ProjectionRepository,
    checks: CheckRepository,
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
        review_rounds=ReviewRoundsService(checks),
        review_round=ReviewRoundService(checks),
    )


def build_app(
    forecasts: ForecastRepository,
    models: ModelCatalog,
    projections: ProjectionRepository,
    checks: CheckRepository,
    public_hosts: Sequence[str] = (),
) -> FastAPI:
    wired = use_cases(forecasts, models, projections, checks)
    return create_app(wired, create_mcp(wired), public_hosts)


def public_hosts() -> list[str]:
    return [host.strip() for host in os.getenv("PUBLIC_HOSTS", "").split(",") if host.strip()]


def create() -> FastAPI:
    url = os.getenv("DATABASE_URL")
    if url:
        engine = engine_for(url)
        return build_app(
            PostgresForecastRepository(engine),
            PostgresModelCatalog(engine),
            PostgresProjectionRepository(engine),
            PostgresCheckRepository(engine),
            public_hosts(),
        )
    return build_app(
        ParquetForecastRepository(PROCESSED_DATA_DIR / "scores.parquet"),
        TrainReportCatalog(REPORTS_DIR / "train.json"),
        ParquetProjectionRepository(PROCESSED_DATA_DIR / "projection.parquet"),
        ParquetCheckRepository(PROCESSED_DATA_DIR / "backtest.parquet"),
        public_hosts(),
    )
