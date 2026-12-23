from datetime import UTC, datetime

from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import ForecastRepository, ModelCatalog
from mister.domain.forecasts import ModelInfo, PlayerForecast, RoundForecast
from mister.domain.scoring import Forecast, Role

KICKOFF = datetime(2026, 12, 21, 19, 45, tzinfo=UTC)


def player(key, name, team, opponent, role=Role.FORWARD, p_played=0.9, goals=0.3, conceded=1.2):
    return PlayerForecast(
        player_key=key,
        name=name,
        team=team,
        opponent=opponent,
        match_id=f"{team}-{opponent}",
        kickoff=KICKOFF,
        home=True,
        forecast=Forecast(
            p_played=p_played,
            exp_goals=goals,
            exp_assists=0.1,
            p_yellow_card=0.05,
            p_sent_off=0.002,
            exp_goals_conceded=conceded,
        ),
        role=role,
    )


ROUND = RoundForecast(
    season=2026,
    round=16,
    players=[
        player("p1", "Lautaro Martínez", "Inter", "Lecce", goals=0.52),
        player("p2", "Yann Sommer", "Inter", "Lecce", Role.GOALKEEPER, goals=0.0, conceded=0.8),
        player("p3", "Nikola Krstović", "Atalanta", "Napoli", goals=0.42),
        player("p4", "Bench Player", "Lecce", "Inter", None, p_played=0.1, goals=0.01),
    ],
)

SQUAD_ROLES = "PPDDDDDDCCCCCCAAAA"


def squad_player(i, role):
    team = ("Inter", "Milan", "Roma")[i % 3]
    return player(
        f"s{i:02d}",
        f"Player {i:02d}",
        team,
        "Lecce",
        Role(role),
        p_played=0.95 - 0.04 * i,
        goals=0.05 * (i % 5),
        conceded=1.0,
    )


SQUAD = RoundForecast(
    season=2026,
    round=16,
    players=[squad_player(i, role) for i, role in enumerate(SQUAD_ROLES)],
)

MODELS = [
    ModelInfo("played", "lightgbm", "2", 0.5129, 0.12183, 126152, "2021-2026"),
    ModelInfo("sent_off", "rate_x_played", "2", 0.001, 0.00263, 126152, "2021-2026"),
]


class FakeForecasts(ForecastRepository):
    def __init__(self, current=ROUND):
        self.current = current

    def next_round(self):
        if self.current is None:
            raise DataUnavailableError("No predictions yet")
        return self.current


class FakeModels(ModelCatalog):
    def __init__(self, models=MODELS):
        self.models = models

    def champions(self):
        if self.models is None:
            raise DataUnavailableError("No models yet")
        return self.models
