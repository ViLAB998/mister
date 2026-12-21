from abc import ABC, abstractmethod

from mister.domain.forecasts import ModelInfo, RoundForecast


class DataUnavailableError(RuntimeError):
    pass


class ForecastRepository(ABC):
    @abstractmethod
    def next_round(self) -> RoundForecast: ...


class ModelCatalog(ABC):
    @abstractmethod
    def champions(self) -> list[ModelInfo]: ...
