from importlib.metadata import PackageNotFoundError, version
from typing import Annotated

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from mister.adapters.inbound.schemas import (
    ChampionModel,
    Health,
    Lineup,
    LineupRequest,
    PlayerPrediction,
    RoundPredictions,
)
from mister.application.errors import (
    DataUnavailableError,
    InvalidLineupError,
    PlayerNotFoundError,
)
from mister.application.ports.inbound import (
    BuildLineup,
    GetPlayerForecast,
    ListChampionModels,
    RankNextRound,
    RoundQuery,
)
from mister.domain.scoring import Role


def app_version() -> str:
    try:
        return version("mister")
    except PackageNotFoundError:
        return "0.0.0"


def create_app(
    rank_next_round: RankNextRound,
    get_player_forecast: GetPlayerForecast,
    list_champion_models: ListChampionModels,
    build_lineup: BuildLineup,
) -> FastAPI:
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

    @app.exception_handler(InvalidLineupError)
    def invalid_lineup(request: Request, error: InvalidLineupError) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": str(error), "players": error.players}
        )

    @app.get("/health", tags=["service"])
    def health() -> Health:
        return Health(status="ok")

    @app.get("/predictions", tags=["predictions"])
    def next_round(
        team: Annotated[str | None, Query(description="Team name, e.g. Inter")] = None,
        player: Annotated[str | None, Query(description="Part of the player name")] = None,
        role: Annotated[Role | None, Query(description="Fantasy role: P, D, C or A")] = None,
        limit: Annotated[int | None, Query(ge=1, le=1000)] = None,
    ) -> RoundPredictions:
        query = RoundQuery(team=team, name=player, role=role, limit=limit)
        return RoundPredictions.of(rank_next_round.execute(query))

    @app.get("/predictions/{player_key}", tags=["predictions"])
    def player_prediction(player_key: str) -> PlayerPrediction:
        return PlayerPrediction.of(get_player_forecast.execute(player_key))

    @app.post("/lineup", tags=["advice"])
    def best_lineup(request: LineupRequest) -> Lineup:
        return Lineup.of(build_lineup.execute(request.query()))

    @app.get("/models", tags=["models"])
    def models_in_use() -> list[ChampionModel]:
        return [ChampionModel.of(info) for info in list_champion_models.execute()]

    return app
