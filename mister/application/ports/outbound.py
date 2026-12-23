from abc import ABC, abstractmethod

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
        slots: dict[Role, int],
        budget: float,
    ) -> list[str] | None: ...
