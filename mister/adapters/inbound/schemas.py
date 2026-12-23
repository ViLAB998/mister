from datetime import datetime

from pydantic import BaseModel, Field

from mister.application.ports.inbound import LineupPoints, LineupQuery, PlayerPoints, RoundPoints
from mister.domain.forecasts import ModelInfo
from mister.domain.scoring import Role


class PlayerPrediction(BaseModel):
    player_key: str
    name: str
    team: str
    opponent: str
    match_id: str
    kickoff: datetime
    home: bool
    role: Role | None
    p_played: float = Field(ge=0, le=1)
    exp_goals: float = Field(ge=0)
    exp_assists: float = Field(ge=0)
    p_yellow_card: float = Field(ge=0, le=1)
    p_sent_off: float = Field(ge=0, le=1)
    exp_goals_conceded: float = Field(ge=0)
    exp_points: float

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
            role=player.role,
            p_played=forecast.p_played,
            exp_goals=forecast.exp_goals,
            exp_assists=forecast.exp_assists,
            p_yellow_card=forecast.p_yellow_card,
            p_sent_off=forecast.p_sent_off,
            exp_goals_conceded=forecast.exp_goals_conceded,
            exp_points=points.exp_points,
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


class LineupRequest(BaseModel):
    players: list[str] = Field(min_length=11, description="Player keys of the roster")
    roles: dict[str, Role] = Field(
        default_factory=dict, description="Roles to use instead of ours"
    )
    formations: list[str] | None = Field(None, description="Allowed formations, e.g. 3-4-3")
    locked: list[str] = Field(default_factory=list, description="Players that must start")
    excluded: list[str] = Field(default_factory=list, description="Players that must not play")
    max_per_team: int | None = Field(None, ge=1, description="Most starters from one team")

    def query(self) -> LineupQuery:
        return LineupQuery(**self.model_dump())


class Lineup(BaseModel):
    season: int
    round: int
    formation: str
    exp_points: float
    starters: list[PlayerPrediction]
    bench: list[PlayerPrediction]

    @classmethod
    def of(cls, lineup: LineupPoints) -> "Lineup":
        return cls(
            season=lineup.season,
            round=lineup.round,
            formation=lineup.formation,
            exp_points=lineup.exp_points,
            starters=[PlayerPrediction.of(player) for player in lineup.starters],
            bench=[PlayerPrediction.of(player) for player in lineup.bench],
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
