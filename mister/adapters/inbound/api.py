from importlib.metadata import PackageNotFoundError, version
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from mister.adapters.inbound.schemas import (
    Advice,
    AdviceRequest,
    AuctionPrices,
    ChampionModel,
    Health,
    Lineup,
    LineupRequest,
    PlayerPrediction,
    RoundPredictions,
    SeasonProjections,
    Similar,
)
from mister.application.errors import (
    DataUnavailableError,
    InvalidRequestError,
    PlayerNotFoundError,
)
from mister.application.ports.inbound import (
    AdviseAuction,
    BuildLineup,
    FindSimilarPlayers,
    GetAuctionPrices,
    GetPlayerForecast,
    ListChampionModels,
    PlayerQuery,
    RankNextRound,
    RankSeason,
)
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
) -> League:
    try:
        return League(
            teams,
            credits,
            goalkeepers,
            defenders,
            midfielders,
            forwards,
            budget_goalkeepers,
            budget_defenders,
            budget_midfielders,
            budget_forwards,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


def create_app(
    rank_next_round: RankNextRound,
    get_player_forecast: GetPlayerForecast,
    list_champion_models: ListChampionModels,
    build_lineup: BuildLineup,
    rank_season: RankSeason,
    get_auction_prices: GetAuctionPrices,
    advise_auction: AdviseAuction,
    find_similar_players: FindSimilarPlayers,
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
        return RoundPredictions.of(rank_next_round.execute(query))

    @app.get("/predictions/{player_key}", tags=["predictions"])
    def player_prediction(player_key: str) -> PlayerPrediction:
        return PlayerPrediction.of(get_player_forecast.execute(player_key))

    @app.get("/projections", tags=["predictions"])
    def rest_of_season(
        query: Annotated[PlayerQuery, Depends(player_query)],
    ) -> SeasonProjections:
        return SeasonProjections.of(rank_season.execute(query))

    @app.post("/lineup", tags=["advice"])
    def best_lineup(request: LineupRequest) -> Lineup:
        return Lineup.of(build_lineup.execute(request.query()))

    @app.get("/auction/prices", tags=["advice"])
    def auction_prices(
        query: Annotated[PlayerQuery, Depends(player_query)],
        league: Annotated[League, Depends(league_settings)],
    ) -> AuctionPrices:
        return AuctionPrices.of(get_auction_prices.execute(query, league))

    @app.post("/auction/advice", tags=["advice"])
    def auction_advice(request: AdviceRequest) -> Advice:
        return Advice.of(advise_auction.execute(request.query()))

    @app.get("/auction/similar/{player_key}", tags=["advice"])
    def similar_players(
        player_key: str,
        league: Annotated[League, Depends(league_settings)],
        limit: Annotated[int, Query(ge=1, le=20)] = 5,
    ) -> list[Similar]:
        return [
            Similar.of(found) for found in find_similar_players.execute(player_key, league, limit)
        ]

    @app.get("/models", tags=["models"])
    def models_in_use() -> list[ChampionModel]:
        return [ChampionModel.of(info) for info in list_champion_models.execute()]

    return app
