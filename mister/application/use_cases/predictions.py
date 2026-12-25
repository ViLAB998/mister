import unicodedata

from mister.application.errors import PlayerNotFoundError
from mister.application.ports.inbound import (
    GetPlayerForecast,
    PlayerPoints,
    PlayerQuery,
    RankNextRound,
    RoundPoints,
)
from mister.application.ports.outbound import ForecastRepository
from mister.domain.forecasts import PlayerForecast, PlayerProjection
from mister.domain.scoring import ScoreEngine


def normalized(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def points(engine: ScoreEngine, player: PlayerForecast) -> PlayerPoints:
    return PlayerPoints(
        player=player, exp_points=engine.expected_points(player.forecast, player.role)
    )


def matches(player: PlayerForecast | PlayerProjection, query: PlayerQuery) -> bool:
    return (
        (not query.team or normalized(player.team) == normalized(query.team))
        and (not query.name or normalized(query.name) in normalized(player.name))
        and (not query.role or player.role is query.role)
    )


class RankNextRoundService(RankNextRound):
    def __init__(self, forecasts: ForecastRepository, engine: ScoreEngine | None = None):
        self.forecasts = forecasts
        self.engine = engine or ScoreEngine()

    def execute(self, query: PlayerQuery) -> RoundPoints:
        current = self.forecasts.next_round()
        ranked = sorted(
            (points(self.engine, player) for player in current.players if matches(player, query)),
            key=lambda player_points: player_points.exp_points,
            reverse=True,
        )
        return RoundPoints(current.season, current.round, ranked[: query.limit])


class GetPlayerForecastService(GetPlayerForecast):
    def __init__(self, forecasts: ForecastRepository, engine: ScoreEngine | None = None):
        self.forecasts = forecasts
        self.engine = engine or ScoreEngine()

    def execute(self, player_key: str) -> PlayerPoints:
        for player in self.forecasts.next_round().players:
            if player.player_key == player_key:
                return points(self.engine, player)
        raise PlayerNotFoundError(player_key)
