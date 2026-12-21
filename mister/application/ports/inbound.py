from abc import ABC, abstractmethod
from dataclasses import dataclass

from mister.domain.forecasts import ModelInfo, PlayerForecast
from mister.domain.scoring import Role


@dataclass(frozen=True)
class RoundQuery:
    team: str | None = None
    name: str | None = None
    role: Role | None = None
    limit: int | None = None


@dataclass(frozen=True)
class PlayerPoints:
    player: PlayerForecast
    exp_points: float


@dataclass(frozen=True)
class RoundPoints:
    season: int
    round: int
    players: list[PlayerPoints]


class RankNextRound(ABC):
    @abstractmethod
    def execute(self, query: RoundQuery) -> RoundPoints: ...


class GetPlayerForecast(ABC):
    @abstractmethod
    def execute(self, player_key: str) -> PlayerPoints: ...


class ListChampionModels(ABC):
    @abstractmethod
    def execute(self) -> list[ModelInfo]: ...
