from dataclasses import dataclass
import unicodedata

from mister.application.ports import ForecastRepository, ModelCatalog
from mister.domain.forecasts import ModelInfo, PlayerForecast
from mister.domain.scoring import Role, ScoreEngine


class PlayerNotFoundError(LookupError):
    pass


@dataclass(frozen=True)
class PlayerPoints:
    player: PlayerForecast
    exp_points: float
    exp_points_goalkeeper: float


@dataclass(frozen=True)
class RoundPoints:
    season: int
    round: int
    players: list[PlayerPoints]


def normalized(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


class PredictionService:
    def __init__(self, forecasts: ForecastRepository, engine: ScoreEngine | None = None):
        self.forecasts = forecasts
        self.engine = engine or ScoreEngine()

    def points(self, player: PlayerForecast) -> PlayerPoints:
        return PlayerPoints(
            player=player,
            exp_points=self.engine.expected_points(player.forecast, Role.FORWARD),
            exp_points_goalkeeper=self.engine.expected_points(player.forecast, Role.GOALKEEPER),
        )

    def next_round(
        self, team: str | None = None, name: str | None = None, limit: int | None = None
    ) -> RoundPoints:
        current = self.forecasts.next_round()
        players = current.players
        if team:
            players = [p for p in players if normalized(p.team) == normalized(team)]
        if name:
            players = [p for p in players if normalized(name) in normalized(p.name)]
        ranked = sorted(
            (self.points(player) for player in players),
            key=lambda points: points.exp_points,
            reverse=True,
        )
        return RoundPoints(current.season, current.round, ranked[:limit])

    def player(self, player_key: str) -> PlayerPoints:
        for player in self.forecasts.next_round().players:
            if player.player_key == player_key:
                return self.points(player)
        raise PlayerNotFoundError(player_key)


class ModelService:
    def __init__(self, catalog: ModelCatalog):
        self.catalog = catalog

    def champions(self) -> list[ModelInfo]:
        return self.catalog.champions()
