from pathlib import Path

import pandas as pd

from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import CheckRepository
from mister.domain.checks import CheckedPlayer, RoundCheck, Source
from mister.domain.scoring import Forecast, Outcome, Role

FORECAST_COLUMNS = [
    "p_played",
    "exp_goals",
    "exp_assists",
    "p_yellow_card",
    "p_sent_off",
    "exp_goals_conceded",
]


def outcome(row) -> Outcome:
    return Outcome(
        played=bool(row.played),
        goals=int(row.goals),
        assists=int(row.assists),
        yellow_card=bool(row.yellow_card),
        sent_off=bool(row.sent_off),
        goals_conceded=int(row.goals_conceded),
    )


def role(value) -> Role | None:
    return Role(value) if isinstance(value, str) and value else None


class ParquetCheckRepository(CheckRepository):
    def __init__(self, path: Path):
        self.path = path

    def rounds(self) -> list[RoundCheck]:
        if not self.path.exists():
            raise DataUnavailableError(f"No backtest at {self.path}: run the pipeline first")
        table = pd.read_parquet(self.path)
        season = int(table["season"].max())
        table = table[table["season"] == season]
        return [
            RoundCheck(
                season=season,
                round=int(round_),
                source=Source.WALK_FORWARD,
                players=[
                    CheckedPlayer(
                        player_key=row.player_key,
                        name=row.player_name,
                        team=row.team,
                        opponent=row.opponent,
                        role=role(row.role),
                        forecast=Forecast(
                            **{name: float(getattr(row, name)) for name in FORECAST_COLUMNS}
                        ),
                        baseline_points=float(row.baseline_points),
                        outcome=outcome(row),
                    )
                    for row in rows.itertuples(index=False)
                ],
            )
            for round_, rows in table.groupby("round")
        ]
