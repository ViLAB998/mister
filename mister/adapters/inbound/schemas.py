from datetime import datetime

from pydantic import BaseModel, Field, model_validator

from mister.application.ports.inbound import (
    AdviceQuery,
    AuctionAdvice,
    CheckedPoints,
    LineupPoints,
    LineupQuery,
    PlayerPoints,
    PricedPlayer,
    PriceList,
    ProjectedPoints,
    RoundPoints,
    RoundReview,
    SeasonPoints,
    SimilarPlayer,
)
from mister.domain.auction import League
from mister.domain.checks import CheckMetrics, PointsMetrics, Source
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


class PlayerSeason(BaseModel):
    player_key: str
    name: str
    team: str
    role: Role | None
    matches: int = Field(ge=0)
    exp_appearances: float = Field(ge=0)
    exp_goals: float = Field(ge=0)
    exp_assists: float = Field(ge=0)
    exp_yellow_cards: float = Field(ge=0)
    exp_red_cards: float = Field(ge=0)
    exp_goals_conceded: float = Field(ge=0)
    exp_clean_sheets: float = Field(ge=0)
    exp_points: float

    @classmethod
    def of(cls, projected: ProjectedPoints) -> "PlayerSeason":
        player, totals = projected.player, projected.player.totals
        return cls(
            player_key=player.player_key,
            name=player.name,
            team=player.team,
            role=player.role,
            matches=player.matches,
            **totals.__dict__,
            exp_points=projected.exp_points,
        )


class SeasonProjections(BaseModel):
    season: int
    from_round: int
    players: list[PlayerSeason]

    @classmethod
    def of(cls, points: SeasonPoints) -> "SeasonProjections":
        return cls(
            season=points.season,
            from_round=points.from_round,
            players=[PlayerSeason.of(player) for player in points.players],
        )


class LeagueSettings(BaseModel):
    teams: int = Field(10, ge=2, le=20, description="Teams in the league")
    credits: int = Field(500, ge=25, description="Credits of each team at the auction")
    goalkeepers: int = Field(3, ge=1, le=5)
    defenders: int = Field(8, ge=3, le=12)
    midfielders: int = Field(8, ge=3, le=12)
    forwards: int = Field(6, ge=1, le=10)
    budget_goalkeepers: int = Field(8, ge=0, le=100, description="Percent of credits for P")
    budget_defenders: int = Field(17, ge=0, le=100, description="Percent of credits for D")
    budget_midfielders: int = Field(30, ge=0, le=100, description="Percent of credits for C")
    budget_forwards: int = Field(45, ge=0, le=100, description="Percent of credits for A")
    bench_weight: float = Field(
        0.15, ge=0, le=1, description="Share of the points of a bench player that counts"
    )

    @model_validator(mode="after")
    def budgets_add_up(self) -> "LeagueSettings":
        self.league()
        return self

    def league(self) -> League:
        return League(**self.model_dump())


class PlayerPrice(BaseModel):
    player_key: str
    name: str
    team: str
    role: Role | None
    exp_points: float
    price: int = Field(description="Fair price from the expected points of the season")
    low: int = Field(description="Bargain below this price")
    high: int = Field(description="Most worth paying")

    @classmethod
    def of(cls, priced: PricedPlayer) -> "PlayerPrice":
        player = priced.player
        return cls(
            player_key=player.player_key,
            name=player.name,
            team=player.team,
            role=player.role,
            exp_points=priced.exp_points,
            price=priced.price,
            low=priced.low,
            high=priced.high,
        )


class AuctionPrices(BaseModel):
    season: int
    from_round: int
    league: LeagueSettings
    players: list[PlayerPrice]

    @classmethod
    def of(cls, prices: PriceList) -> "AuctionPrices":
        return cls(
            season=prices.season,
            from_round=prices.from_round,
            league=LeagueSettings(
                **{name: getattr(prices.league, name) for name in LeagueSettings.model_fields}
            ),
            players=[PlayerPrice.of(player) for player in prices.players],
        )


class AdviceRequest(BaseModel):
    league: LeagueSettings = Field(default_factory=LeagueSettings)
    credits_left: int | None = Field(None, ge=0, description="Default: the credits of the league")
    owned: list[str] = Field(default_factory=list, description="Players already in the roster")
    taken: list[str] = Field(default_factory=list, description="Players owned by other teams")
    alternatives: int = Field(3, ge=0, le=10)

    def query(self) -> AdviceQuery:
        return AdviceQuery(
            league=self.league.league(),
            credits_left=self.credits_left,
            owned=self.owned,
            taken=self.taken,
            alternatives=self.alternatives,
        )


class PurchaseAdvice(BaseModel):
    player: PlayerPrice
    alternatives: list[PlayerPrice]
    starter: bool


class Advice(BaseModel):
    season: int
    from_round: int
    credits_left: int
    spent: int
    remaining: int
    formation: str
    starters: list[str]
    exp_points: float = Field(description="Expected points of the starting eleven")
    bench_points: float
    owned: list[PlayerPrice]
    buy: list[PurchaseAdvice]

    @classmethod
    def of(cls, advice: AuctionAdvice) -> "Advice":
        return cls(
            season=advice.season,
            from_round=advice.from_round,
            credits_left=advice.credits_left,
            spent=advice.spent,
            remaining=advice.credits_left - advice.spent,
            formation=advice.formation,
            starters=advice.starters,
            exp_points=advice.exp_points,
            bench_points=advice.bench_points,
            owned=[PlayerPrice.of(player) for player in advice.owned],
            buy=[
                PurchaseAdvice(
                    player=PlayerPrice.of(purchase.player),
                    alternatives=[PlayerPrice.of(other) for other in purchase.alternatives],
                    starter=purchase.starter,
                )
                for purchase in advice.buy
            ],
        )


class Similar(BaseModel):
    player: PlayerPrice
    similarity: float = Field(ge=0, le=1)

    @classmethod
    def of(cls, similar: SimilarPlayer) -> "Similar":
        return cls(player=PlayerPrice.of(similar.player), similarity=similar.similarity)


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


class PointsCheck(BaseModel):
    error: float
    rank_correlation: float
    top_points: float

    @classmethod
    def of(cls, metrics: PointsMetrics) -> "PointsCheck":
        return cls(
            error=metrics.error,
            rank_correlation=metrics.rank_correlation,
            top_points=metrics.top_points,
        )


class RoundMetrics(BaseModel):
    players: int
    played: int
    played_accuracy: float = Field(ge=0, le=1)
    played_brier: float = Field(ge=0, le=1)
    exp_goals: float
    goals: int
    average_points: float
    best_points: float
    model: PointsCheck
    baseline: PointsCheck

    @classmethod
    def of(cls, metrics: CheckMetrics) -> "RoundMetrics":
        return cls(
            players=metrics.players,
            played=metrics.played,
            played_accuracy=metrics.played_accuracy,
            played_brier=metrics.played_brier,
            exp_goals=metrics.exp_goals,
            goals=metrics.goals,
            average_points=metrics.average_points,
            best_points=metrics.best_points,
            model=PointsCheck.of(metrics.model),
            baseline=PointsCheck.of(metrics.baseline),
        )


class CheckedPlayerOut(BaseModel):
    player_key: str
    name: str
    team: str
    opponent: str
    role: Role | None
    p_played: float
    exp_goals: float
    exp_assists: float
    exp_points: float
    baseline_points: float
    played: bool
    goals: int
    assists: int
    yellow_card: bool
    sent_off: bool
    points: float

    @classmethod
    def of(cls, checked: CheckedPoints) -> "CheckedPlayerOut":
        player, forecast, outcome = checked.player, checked.player.forecast, checked.player.outcome
        return cls(
            player_key=player.player_key,
            name=player.name,
            team=player.team,
            opponent=player.opponent,
            role=player.role,
            p_played=forecast.p_played,
            exp_goals=forecast.exp_goals,
            exp_assists=forecast.exp_assists,
            exp_points=checked.exp_points,
            baseline_points=player.baseline_points,
            played=outcome.played,
            goals=outcome.goals,
            assists=outcome.assists,
            yellow_card=outcome.yellow_card,
            sent_off=outcome.sent_off,
            points=checked.points,
        )


class RoundCheckSummary(BaseModel):
    season: int
    round: int
    source: Source
    metrics: RoundMetrics

    @classmethod
    def of(cls, review: RoundReview) -> "RoundCheckSummary":
        return cls(
            season=review.season,
            round=review.round,
            source=review.source,
            metrics=RoundMetrics.of(review.metrics),
        )


class RoundCheckDetail(RoundCheckSummary):
    players: list[CheckedPlayerOut]

    @classmethod
    def of(cls, review: RoundReview, limit: int | None = None) -> "RoundCheckDetail":
        return cls(
            season=review.season,
            round=review.round,
            source=review.source,
            metrics=RoundMetrics.of(review.metrics),
            players=[CheckedPlayerOut.of(player) for player in review.players[:limit]],
        )
