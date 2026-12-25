from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from mister.domain.auction import League
from mister.domain.checks import CheckedPlayer, CheckMetrics, Source
from mister.domain.forecasts import ModelInfo, PlayerForecast, PlayerProjection
from mister.domain.scoring import Role


@dataclass(frozen=True)
class PlayerQuery:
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


@dataclass(frozen=True)
class ProjectedPoints:
    player: PlayerProjection
    exp_points: float


@dataclass(frozen=True)
class SeasonPoints:
    season: int
    from_round: int
    players: list[ProjectedPoints]


@dataclass(frozen=True)
class PricedPlayer:
    player: PlayerProjection
    exp_points: float
    price: int
    low: int
    high: int


@dataclass(frozen=True)
class PriceList:
    season: int
    from_round: int
    league: League
    players: list[PricedPlayer]


@dataclass(frozen=True)
class AdviceQuery:
    league: League = field(default_factory=League)
    credits_left: int | None = None
    owned: list[str] = field(default_factory=list)
    taken: list[str] = field(default_factory=list)
    alternatives: int = 3


@dataclass(frozen=True)
class Purchase:
    player: PricedPlayer
    alternatives: list[PricedPlayer]
    starter: bool


@dataclass(frozen=True)
class AuctionAdvice:
    season: int
    from_round: int
    credits_left: int
    spent: int
    formation: str
    starters: list[str]
    exp_points: float
    bench_points: float
    owned: list[PricedPlayer]
    buy: list[Purchase]


@dataclass(frozen=True)
class SimilarPlayer:
    player: PricedPlayer
    similarity: float


@dataclass(frozen=True)
class LineupQuery:
    players: list[str]
    roles: dict[str, Role] = field(default_factory=dict)
    formations: list[str] | None = None
    locked: list[str] = field(default_factory=list)
    excluded: list[str] = field(default_factory=list)
    max_per_team: int | None = None


@dataclass(frozen=True)
class LineupPoints:
    season: int
    round: int
    formation: str
    exp_points: float
    starters: list[PlayerPoints]
    bench: list[PlayerPoints]


@dataclass(frozen=True)
class CheckedPoints:
    player: CheckedPlayer
    exp_points: float
    points: float


@dataclass(frozen=True)
class RoundReview:
    season: int
    round: int
    source: Source
    metrics: CheckMetrics
    players: list[CheckedPoints]


class RankNextRound(ABC):
    @abstractmethod
    def execute(self, query: PlayerQuery) -> RoundPoints: ...


class RankSeason(ABC):
    @abstractmethod
    def execute(self, query: PlayerQuery) -> SeasonPoints: ...


class GetPlayerForecast(ABC):
    @abstractmethod
    def execute(self, player_key: str) -> PlayerPoints: ...


class ListChampionModels(ABC):
    @abstractmethod
    def execute(self) -> list[ModelInfo]: ...


class BuildLineup(ABC):
    @abstractmethod
    def execute(self, query: LineupQuery) -> LineupPoints: ...


class GetAuctionPrices(ABC):
    @abstractmethod
    def execute(self, query: PlayerQuery, league: League) -> PriceList: ...


class AdviseAuction(ABC):
    @abstractmethod
    def execute(self, query: AdviceQuery) -> AuctionAdvice: ...


class FindSimilarPlayers(ABC):
    @abstractmethod
    def execute(self, player_key: str, league: League, limit: int) -> list[SimilarPlayer]: ...


class ReviewRounds(ABC):
    @abstractmethod
    def execute(self) -> list[RoundReview]: ...


class ReviewRound(ABC):
    @abstractmethod
    def execute(self, round_: int | None = None) -> RoundReview: ...


@dataclass(frozen=True)
class UseCases:
    rank_next_round: RankNextRound
    get_player_forecast: GetPlayerForecast
    list_champion_models: ListChampionModels
    build_lineup: BuildLineup
    rank_season: RankSeason
    get_auction_prices: GetAuctionPrices
    advise_auction: AdviseAuction
    find_similar_players: FindSimilarPlayers
    review_rounds: ReviewRounds
    review_round: ReviewRound
