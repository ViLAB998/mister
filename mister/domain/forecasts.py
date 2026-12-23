from collections.abc import Mapping
from dataclasses import dataclass, fields
from datetime import datetime

from mister.domain.scoring import Forecast, Role, SeasonTotals

SEASON_TOTALS = [field.name for field in fields(SeasonTotals)]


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


@dataclass(frozen=True)
class PlayerProjection:
    player_key: str
    name: str
    team: str
    role: Role | None
    matches: int
    totals: SeasonTotals


@dataclass(frozen=True)
class SeasonProjection:
    season: int
    from_round: int
    players: list[PlayerProjection]


def season_totals(values: Mapping[str, float]) -> SeasonTotals:
    return SeasonTotals(**{name: float(values[name]) for name in SEASON_TOTALS})
