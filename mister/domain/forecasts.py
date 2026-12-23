from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from mister.domain.scoring import Forecast, Role

SEASON_TOTALS = {
    "exp_appearances": "p_played",
    "exp_goals": "exp_goals",
    "exp_assists": "exp_assists",
    "exp_yellow_cards": "p_yellow_card",
    "exp_red_cards": "p_sent_off",
    "exp_goals_conceded": "exp_goals_conceded",
}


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
    totals: Forecast


@dataclass(frozen=True)
class SeasonProjection:
    season: int
    from_round: int
    players: list[PlayerProjection]


def season_totals(values: Mapping[str, float]) -> Forecast:
    return Forecast(**{field: float(values[column]) for column, field in SEASON_TOTALS.items()})
