from datetime import datetime

from pydantic import BaseModel, Field

from mister.application.services import PlayerPoints, RoundPoints
from mister.domain.forecasts import ModelInfo


class PlayerPrediction(BaseModel):
    player_key: str
    name: str
    team: str
    opponent: str
    match_id: str
    kickoff: datetime
    home: bool
    p_played: float = Field(ge=0, le=1)
    exp_goals: float = Field(ge=0)
    exp_assists: float = Field(ge=0)
    p_yellow_card: float = Field(ge=0, le=1)
    p_sent_off: float = Field(ge=0, le=1)
    exp_goals_conceded: float = Field(ge=0)
    exp_points: float
    exp_points_goalkeeper: float

    @classmethod
    def of(cls, points: PlayerPoints) -> "PlayerPrediction":
        player, forecast = points.player, points.player.forecast
        return cls(
            player_key=player.player_key,
            name=player.name,
            team=player.team,
            opponent=player.opponent,
            match_id=player.match_id,
            kickoff=player.kickoff,
            home=player.home,
            p_played=forecast.p_played,
            exp_goals=forecast.exp_goals,
            exp_assists=forecast.exp_assists,
            p_yellow_card=forecast.p_yellow_card,
            p_sent_off=forecast.p_sent_off,
            exp_goals_conceded=forecast.exp_goals_conceded,
            exp_points=points.exp_points,
            exp_points_goalkeeper=points.exp_points_goalkeeper,
        )


class RoundPredictions(BaseModel):
    season: int
    round: int
    players: list[PlayerPrediction]

    @classmethod
    def of(cls, points: RoundPoints) -> "RoundPredictions":
        return cls(
            season=points.season,
            round=points.round,
            players=[PlayerPrediction.of(player) for player in points.players],
        )


class ChampionModel(BaseModel):
    target: str
    model: str
    version: str | None
    skill: float
    score: float
    rows: int
    seasons: str

    @classmethod
    def of(cls, info: ModelInfo) -> "ChampionModel":
        return cls(**info.__dict__)


class Health(BaseModel):
    status: str
