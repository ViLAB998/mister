from mister.application.ports.inbound import ListChampionModels
from mister.application.ports.outbound import ModelCatalog
from mister.domain.forecasts import ModelInfo


class ListChampionModelsService(ListChampionModels):
    def __init__(self, catalog: ModelCatalog):
        self.catalog = catalog

    def execute(self) -> list[ModelInfo]:
        return self.catalog.champions()
