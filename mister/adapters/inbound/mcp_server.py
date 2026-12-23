from collections.abc import Callable

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from mister.adapters.inbound.schemas import (
    Advice,
    AdviceRequest,
    AuctionPrices,
    ChampionModel,
    LeagueSettings,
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
from mister.application.ports.inbound import PlayerQuery, UseCases
from mister.domain.scoring import Role

INSTRUCTIONS = (
    "Mister predicts how Serie A players will do in fantasy football (fantacalcio) and turns "
    "the predictions into advice. Roles are P (goalkeeper), D, C and A. Expected points use a "
    "base vote of 6 for playing plus bonuses and penalties; goalkeepers lose the goals "
    "conceded. Tools that need players take player keys: find them first with "
    "next_round_predictions or season_projections, filtering by part of the name."
)
DEFAULT_LIMIT = 20
READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)


def answer[T](call: Callable[[], T]) -> T:
    try:
        return call()
    except PlayerNotFoundError as error:
        raise ToolError(f"No prediction for player {error.args[0]}") from error
    except InvalidRequestError as error:
        players = f": {', '.join(error.players)}" if error.players else ""
        raise ToolError(f"{error}{players}") from error
    except (DataUnavailableError, ValueError) as error:
        raise ToolError(str(error)) from error


def create_mcp(use_cases: UseCases) -> MCPServer:
    mcp = MCPServer("Mister", instructions=INSTRUCTIONS)

    @mcp.tool(
        description="Players of the next Serie A round ranked by expected fantasy points, "
        "with chance of playing, expected goals, assists and cards. Filter by team, part of "
        "the player name or role.",
        annotations=READ_ONLY,
    )
    def next_round_predictions(
        team: str | None = None,
        player: str | None = None,
        role: Role | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> RoundPredictions:
        query = PlayerQuery(team=team, name=player, role=role, limit=limit)
        return answer(lambda: RoundPredictions.of(use_cases.rank_next_round.execute(query)))

    @mcp.tool(
        description="The prediction of one player for the next round, by player key.",
        annotations=READ_ONLY,
    )
    def player_forecast(player_key: str) -> PlayerPrediction:
        return answer(
            lambda: PlayerPrediction.of(use_cases.get_player_forecast.execute(player_key))
        )

    @mcp.tool(
        description="Players ranked by expected fantasy points over the rest of the season, "
        "with remaining matches, expected appearances, goals, assists and cards.",
        annotations=READ_ONLY,
    )
    def season_projections(
        team: str | None = None,
        player: str | None = None,
        role: Role | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> SeasonProjections:
        query = PlayerQuery(team=team, name=player, role=role, limit=limit)
        return answer(lambda: SeasonProjections.of(use_cases.rank_season.execute(query)))

    @mcp.tool(
        description="The best eleven of a fantasy roster for the next round: give at least 11 "
        "player keys; optionally roles to use instead of ours, allowed formations such as "
        "3-4-3, players that must start or must not play, and the most starters from one "
        "team.",
        annotations=READ_ONLY,
    )
    def best_lineup(
        players: list[str],
        roles: dict[str, Role] | None = None,
        formations: list[str] | None = None,
        locked: list[str] | None = None,
        excluded: list[str] | None = None,
        max_per_team: int | None = None,
    ) -> Lineup:
        def build() -> Lineup:
            request = LineupRequest(
                players=players,
                roles=roles or {},
                formations=formations,
                locked=locked or [],
                excluded=excluded or [],
                max_per_team=max_per_team,
            )
            return Lineup.of(use_cases.build_lineup.execute(request.query()))

        return answer(build)

    @mcp.tool(
        description="Fair auction prices from the expected points of the rest of the season, "
        "with a bargain price (low) and the most worth paying (high). League settings default "
        "to 10 teams, 500 credits, quotas 3/8/8/6 and budgets 8/17/30/45 percent.",
        annotations=READ_ONLY,
    )
    def auction_prices(
        team: str | None = None,
        player: str | None = None,
        role: Role | None = None,
        limit: int = DEFAULT_LIMIT,
        league: LeagueSettings | None = None,
    ) -> AuctionPrices:
        query = PlayerQuery(team=team, name=player, role=role, limit=limit)
        settings = (league or LeagueSettings()).league()
        return answer(
            lambda: AuctionPrices.of(use_cases.get_auction_prices.execute(query, settings))
        )

    @mcp.tool(
        description="A target team for the auction within the credits left: players to buy "
        "for every open place, each with its price range and alternatives. For the January "
        "auction give the players kept (owned) and those of other teams (taken).",
        annotations=READ_ONLY,
    )
    def auction_advice(
        credits_left: int | None = None,
        owned: list[str] | None = None,
        taken: list[str] | None = None,
        alternatives: int = 3,
        league: LeagueSettings | None = None,
    ) -> Advice:
        def build() -> Advice:
            request = AdviceRequest(
                league=league or LeagueSettings(),
                credits_left=credits_left,
                owned=owned or [],
                taken=taken or [],
                alternatives=alternatives,
            )
            return Advice.of(use_cases.advise_auction.execute(request.query()))

        return answer(build)

    @mcp.tool(
        description="Players of the same role with a similar profile per match and a lower "
        "fair price than the given player.",
        annotations=READ_ONLY,
    )
    def similar_players(
        player_key: str, limit: int = 5, league: LeagueSettings | None = None
    ) -> list[Similar]:
        settings = (league or LeagueSettings()).league()
        return answer(
            lambda: [
                Similar.of(found)
                for found in use_cases.find_similar_players.execute(player_key, settings, limit)
            ]
        )

    @mcp.tool(
        description="The models in use for each target, with version and walk-forward skill.",
        annotations=READ_ONLY,
    )
    def champion_models() -> list[ChampionModel]:
        return answer(
            lambda: [ChampionModel.of(info) for info in use_cases.list_champion_models.execute()]
        )

    return mcp
