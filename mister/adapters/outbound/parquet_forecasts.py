from pathlib import Path

import pandas as pd

from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import ForecastRepository
from mister.domain.forecasts import PlayerForecast, RoundForecast
from mister.domain.scoring import Forecast, Role


class ParquetForecastRepository(ForecastRepository):
    def __init__(self, path: Path):
        self.path = path

    def next_round(self) -> RoundForecast:
        if not self.path.exists():
            raise DataUnavailableError(f"No predictions at {self.path}: run the pipeline first")
        table = pd.read_parquet(self.path)
        players = [
            PlayerForecast(
                player_key=row.player_key,
                name=row.player_name,
                team=row.team,
                opponent=row.opponent,
                match_id=row.match_id,
                kickoff=row.kickoff_utc.to_pydatetime(),
                home=bool(row.home),
                forecast=Forecast(
                    p_played=float(row.p_played),
                    exp_goals=float(row.exp_goals),
                    exp_assists=float(row.exp_assists),
                    p_yellow_card=float(row.p_yellow_card),
                    p_sent_off=float(row.p_sent_off),
                    exp_goals_conceded=float(row.exp_goals_conceded),
                ),
                role=Role(row.role) if pd.notna(row.role) else None,
            )
            for row in table.itertuples(index=False)
        ]
        return RoundForecast(
            season=int(table["season"].iloc[0]),
            round=int(table["round"].iloc[0]),
            players=players,
        )
