from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from mister.adapters.inbound.schemas import (
    Advice,
    AdviceRequest,
    AuctionPrices,
    ChampionModel,
    Health,
    Lineup,
    LineupRequest,
    PlayerPrediction,
    RoundCheckDetail,
    RoundCheckSummary,
    RoundPredictions,
    SeasonProjections,
    Similar,
)
from mister.application.errors import (
    DataUnavailableError,
    InvalidRequestError,
    PlayerNotFoundError,
    RoundNotFoundError,
)
from mister.application.ports.inbound import PlayerQuery, UseCases
from mister.domain.auction import League
from mister.domain.scoring import Role


def app_version() -> str:
    try:
        return version("mister")
    except PackageNotFoundError:
        return "0.0.0"


def player_query(
    team: Annotated[str | None, Query(description="Team name, e.g. Inter")] = None,
    player: Annotated[str | None, Query(description="Part of the player name")] = None,
    role: Annotated[Role | None, Query(description="Fantasy role: P, D, C or A")] = None,
    limit: Annotated[int | None, Query(ge=1, le=1000)] = None,
) -> PlayerQuery:
    return PlayerQuery(team=team, name=player, role=role, limit=limit)


def league_settings(
    teams: Annotated[int, Query(ge=2, le=20, description="Teams in the league")] = 10,
    credits: Annotated[int, Query(ge=25, description="Credits of each team")] = 500,
    goalkeepers: Annotated[int, Query(ge=1, le=5)] = 3,
    defenders: Annotated[int, Query(ge=3, le=12)] = 8,
    midfielders: Annotated[int, Query(ge=3, le=12)] = 8,
    forwards: Annotated[int, Query(ge=1, le=10)] = 6,
    budget_goalkeepers: Annotated[int, Query(ge=0, le=100, description="Percent for P")] = 8,
    budget_defenders: Annotated[int, Query(ge=0, le=100, description="Percent for D")] = 17,
    budget_midfielders: Annotated[int, Query(ge=0, le=100, description="Percent for C")] = 30,
    budget_forwards: Annotated[int, Query(ge=0, le=100, description="Percent for A")] = 45,
    bench_weight: Annotated[
        float, Query(ge=0, le=1, description="Share of the points of a bench player")
    ] = 0.15,
) -> League:
    try:
        return League(
            teams=teams,
            credits=credits,
            goalkeepers=goalkeepers,
            defenders=defenders,
            midfielders=midfielders,
            forwards=forwards,
            budget_goalkeepers=budget_goalkeepers,
            budget_defenders=budget_defenders,
            budget_midfielders=budget_midfielders,
            budget_forwards=budget_forwards,
            bench_weight=bench_weight,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


LOCAL_HOSTS = ["127.0.0.1:*", "localhost:*", "[::1]:*"]
LOCAL_ORIGINS = ["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"]


def transport_security(public_hosts: Sequence[str] = ()) -> TransportSecuritySettings:
    return TransportSecuritySettings(
        allowed_hosts=[*LOCAL_HOSTS, *public_hosts],
        allowed_origins=[*LOCAL_ORIGINS, *(f"https://{host}" for host in public_hosts)],
    )


def create_app(
    use_cases: UseCases, mcp: MCPServer | None = None, public_hosts: Sequence[str] = ()
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if mcp is None:
            yield
            return
        async with mcp.session_manager.run():
            yield

    app = FastAPI(
        title="Mister",
        version=app_version(),
        description="Predictions and fantasy-football advice for the next Serie A round.",
        lifespan=lifespan,
    )

    @app.exception_handler(DataUnavailableError)
    def unavailable(request: Request, error: DataUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(PlayerNotFoundError)
    def not_found(request: Request, error: PlayerNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404, content={"detail": f"No prediction for player {error.args[0]}"}
        )

    @app.exception_handler(RoundNotFoundError)
    def round_not_found(request: Request, error: RoundNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404, content={"detail": f"No check for round {error.args[0]}"}
        )

    @app.exception_handler(InvalidRequestError)
    def invalid_request(request: Request, error: InvalidRequestError) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": str(error), "players": error.players}
        )

    @app.get("/health", tags=["service"])
    def health() -> Health:
        return Health(status="ok")

    @app.get("/predictions", tags=["predictions"])
    def next_round(query: Annotated[PlayerQuery, Depends(player_query)]) -> RoundPredictions:
        return RoundPredictions.of(use_cases.rank_next_round.execute(query))

    @app.get("/predictions/{player_key}", tags=["predictions"])
    def player_prediction(player_key: str) -> PlayerPrediction:
        return PlayerPrediction.of(use_cases.get_player_forecast.execute(player_key))

    @app.get("/projections", tags=["predictions"])
    def rest_of_season(
        query: Annotated[PlayerQuery, Depends(player_query)],
    ) -> SeasonProjections:
        return SeasonProjections.of(use_cases.rank_season.execute(query))

    @app.post("/lineup", tags=["advice"])
    def best_lineup(request: LineupRequest) -> Lineup:
        return Lineup.of(use_cases.build_lineup.execute(request.query()))

    @app.get("/auction/prices", tags=["advice"])
    def auction_prices(
        query: Annotated[PlayerQuery, Depends(player_query)],
        league: Annotated[League, Depends(league_settings)],
    ) -> AuctionPrices:
        return AuctionPrices.of(use_cases.get_auction_prices.execute(query, league))

    @app.post("/auction/advice", tags=["advice"])
    def auction_advice(request: AdviceRequest) -> Advice:
        return Advice.of(use_cases.advise_auction.execute(request.query()))

    @app.get("/auction/similar/{player_key}", tags=["advice"])
    def similar_players(
        player_key: str,
        league: Annotated[League, Depends(league_settings)],
        limit: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> list[Similar]:
        return [
            Similar.of(found)
            for found in use_cases.find_similar_players.execute(player_key, league, limit)
        ]

    @app.get("/models", tags=["models"])
    def models_in_use() -> list[ChampionModel]:
        return [ChampionModel.of(info) for info in use_cases.list_champion_models.execute()]

    @app.get("/checks", tags=["checks"])
    def round_checks() -> list[RoundCheckSummary]:
        return [RoundCheckSummary.of(review) for review in use_cases.review_rounds.execute()]

    @app.get("/checks/latest", tags=["checks"])
    def latest_check() -> RoundCheckDetail:
        return RoundCheckDetail.of(use_cases.review_round.execute())

    @app.get("/checks/{round_number}", tags=["checks"])
    def round_check(round_number: int) -> RoundCheckDetail:
        return RoundCheckDetail.of(use_cases.review_round.execute(round_number))

    if mcp is not None:
        app.mount(
            "/", mcp.streamable_http_app(transport_security=transport_security(public_hosts))
        )
    return app
