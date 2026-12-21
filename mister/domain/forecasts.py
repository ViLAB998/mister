from dataclasses import dataclass
from datetime import datetime

from mister.domain.scoring import Forecast, Role


@dataclass(frozen=True)
class PlayerForecast:
    player_key: str
    name: str
    team: str
    opponent: str
    match_id: str
    kickoff: datetime
    home: bool
    forecast: Forecast
    role: Role | None = None


@dataclass(frozen=True)
class RoundForecast:
    season: int
    round: int
    players: list[PlayerForecast]


@dataclass(frozen=True)
class ModelInfo:
    target: str
    model: str
    version: str | None
    skill: float
    score: float
    rows: int
    seasons: str
