from abc import ABC, abstractmethod

from mister.domain.forecasts import ModelInfo, RoundForecast
from mister.domain.lineup import Candidate, Formation


class ForecastRepository(ABC):
    @abstractmethod
    def next_round(self) -> RoundForecast: ...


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
