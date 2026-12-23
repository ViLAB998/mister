from pathlib import Path

import pandas as pd

from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import ProjectionRepository
from mister.domain.forecasts import PlayerProjection, SeasonProjection, season_totals
from mister.domain.scoring import Role


class ParquetProjectionRepository(ProjectionRepository):
    def __init__(self, path: Path):
        self.path = path

    def season(self) -> SeasonProjection:
        if not self.path.exists():
            raise DataUnavailableError(f"No projection at {self.path}: run the pipeline first")
        table = pd.read_parquet(self.path)
        players = [
            PlayerProjection(
                player_key=row["player_key"],
                name=row["player_name"],
                team=row["team"],
                role=Role(row["role"]) if pd.notna(row["role"]) else None,
                matches=int(row["matches"]),
                totals=season_totals(row),
            )
            for row in table.to_dict("records")
        ]
        return SeasonProjection(
            season=int(table["season"].iloc[0]),
            from_round=int(table["from_round"].iloc[0]),
            players=players,
        )
