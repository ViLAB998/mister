from importlib.metadata import PackageNotFoundError, version

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from mister.adapters.inbound.schemas import (
    ChampionModel,
    Health,
    PlayerPrediction,
    RoundPredictions,
)
from mister.application.ports import DataUnavailableError, ForecastRepository, ModelCatalog
from mister.application.services import ModelService, PlayerNotFoundError, PredictionService


def app_version() -> str:
    try:
        return version("mister")
    except PackageNotFoundError:
        return "0.0.0"


def create_app(forecasts: ForecastRepository, models: ModelCatalog) -> FastAPI:
    predictions = PredictionService(forecasts)
    catalog = ModelService(models)
    app = FastAPI(
        title="Mister",
        version=app_version(),
        description="Predictions and fantasy-football advice for the next Serie A round.",
    )

    @app.exception_handler(DataUnavailableError)
    def unavailable(request: Request, error: DataUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(PlayerNotFoundError)
    def not_found(request: Request, error: PlayerNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404, content={"detail": f"No prediction for player {error.args[0]}"}
        )

    @app.get("/health", tags=["service"])
    def health() -> Health:
        return Health(status="ok")

    @app.get("/predictions", tags=["predictions"])
    def next_round(
        team: str | None = Query(None, description="Team name, e.g. Inter"),
        player: str | None = Query(None, description="Part of the player name"),
        limit: int | None = Query(None, ge=1, le=1000),
    ) -> RoundPredictions:
        return RoundPredictions.of(predictions.next_round(team=team, name=player, limit=limit))

    @app.get("/predictions/{player_key}", tags=["predictions"])
    def player_prediction(player_key: str) -> PlayerPrediction:
        return PlayerPrediction.of(predictions.player(player_key))

    @app.get("/models", tags=["models"])
    def models_in_use() -> list[ChampionModel]:
        return [ChampionModel.of(info) for info in catalog.champions()]

    return app
