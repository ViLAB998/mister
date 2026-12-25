import json
from pathlib import Path

from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import ModelCatalog
from mister.domain.forecasts import ModelInfo


class TrainReportCatalog(ModelCatalog):
    def __init__(self, path: Path):
        self.path = path

    def champions(self) -> list[ModelInfo]:
        if not self.path.exists():
            raise DataUnavailableError(
                f"No training report at {self.path}: run the pipeline first"
            )
        report = json.loads(self.path.read_text(encoding="utf-8"))
        return [
            ModelInfo(
                target=target,
                model=values["model"],
                version=values.get("champion_version"),
                skill=float(values["skill"]),
                score=float(values["score"]),
                rows=int(values["rows"]),
                seasons=values["seasons"],
            )
            for target, values in report.items()
        ]
