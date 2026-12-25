from abc import ABC, abstractmethod

from mister.domain.checks import RoundCheck
from mister.domain.forecasts import ModelInfo, RoundForecast, SeasonProjection
from mister.domain.lineup import Candidate, Formation
from mister.domain.scoring import Role


class ForecastRepository(ABC):
    @abstractmethod
    def next_round(self) -> RoundForecast: ...


class ProjectionRepository(ABC):
    @abstractmethod
    def season(self) -> SeasonProjection: ...


class ModelCatalog(ABC):
    @abstractmethod
    def champions(self) -> list[ModelInfo]: ...


class CheckRepository(ABC):
    @abstractmethod
    def rounds(self) -> list[RoundCheck]: ...


class LineupSolver(ABC):
    @abstractmethod
    def solve(
        self,
        candidates: list[Candidate],
        formations: list[Formation],
        locked: set[str],
        max_per_team: int | None,
    ) -> tuple[Formation, list[str]] | None: ...


class AuctionSolver(ABC):
    @abstractmethod
    def solve(
        self,
        candidates: list[Candidate],
        prices: dict[str, float],
        quotas: dict[Role, int],
        budget: float,
        owned: set[str],
        formations: list[Formation],
        bench_weight: float,
    ) -> tuple[Formation, list[str], list[str]] | None: ...
