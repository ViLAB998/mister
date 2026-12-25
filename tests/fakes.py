from datetime import UTC, datetime

from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import (
    CheckRepository,
    ForecastRepository,
    ModelCatalog,
    ProjectionRepository,
)
from mister.domain.checks import CheckedPlayer, RoundCheck, Source
from mister.domain.forecasts import (
    ModelInfo,
    PlayerForecast,
    PlayerProjection,
    RoundForecast,
    SeasonProjection,
)
from mister.domain.scoring import Forecast, Outcome, Role, SeasonTotals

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


def projected(key, name, team, role, appearances, goals, conceded=0.0, clean_sheets=0.0):
    return PlayerProjection(
        player_key=key,
        name=name,
        team=team,
        role=role,
        matches=20,
        totals=SeasonTotals(
            exp_appearances=appearances,
            exp_goals=goals,
            exp_assists=2.0,
            exp_yellow_cards=3.0,
            exp_red_cards=0.1,
            exp_goals_conceded=conceded,
            exp_clean_sheets=clean_sheets,
        ),
    )


SEASON = SeasonProjection(
    season=2026,
    from_round=16,
    players=[
        projected("p1", "Lautaro Martínez", "Inter", Role.FORWARD, 18.0, 11.0),
        projected(
            "p2",
            "Yann Sommer",
            "Inter",
            Role.GOALKEEPER,
            19.0,
            0.0,
            conceded=0.9,
            clean_sheets=7.0,
        ),
        projected("p3", "Nikola Krstović", "Atalanta", Role.FORWARD, 17.0, 8.0),
        projected("p4", "Bench Player", "Lecce", None, 3.0, 0.2),
    ],
)


class FakeProjections(ProjectionRepository):
    def __init__(self, season=SEASON):
        self.current = season

    def season(self):
        if self.current is None:
            raise DataUnavailableError("No projection yet")
        return self.current


MARKET_ROLES = {Role.GOALKEEPER: 8, Role.DEFENDER: 20, Role.MIDFIELDER: 20, Role.FORWARD: 15}


def market_player(role, rank):
    clubs = ("Inter", "Milan", "Roma", "Lazio", "Torino")
    goals = {Role.GOALKEEPER: 0.0, Role.DEFENDER: 1.5, Role.MIDFIELDER: 4.0, Role.FORWARD: 12.0}
    return projected(
        f"{role.value}{rank:02d}",
        f"{role.name.title()} {rank:02d}",
        clubs[rank % len(clubs)],
        role,
        appearances=19.0 - 0.6 * rank,
        goals=goals[role] * (1 - 0.04 * rank) + 0.01 * (rank % 3),
        conceded=1.0 + 0.02 * rank if role is Role.GOALKEEPER else 0.0,
    )


MARKET = SeasonProjection(
    season=2026,
    from_round=16,
    players=[
        *(
            market_player(role, rank)
            for role, count in MARKET_ROLES.items()
            for rank in range(count)
        ),
        projected("newcomer", "New Player", "Como", None, 5.0, 1.0),
    ],
)


def checked(key, name, team, role, p_played, goals, played, scored, baseline, conceded=0):
    return CheckedPlayer(
        player_key=key,
        name=name,
        team=team,
        opponent="Lecce",
        role=role,
        forecast=Forecast(
            p_played=p_played,
            exp_goals=goals,
            exp_assists=0.1,
            p_yellow_card=0.05,
            p_sent_off=0.0,
            exp_goals_conceded=1.0,
        ),
        baseline_points=baseline,
        outcome=Outcome(
            played=played,
            goals=scored,
            assists=0,
            yellow_card=False,
            sent_off=False,
            goals_conceded=conceded,
        ),
    )


CHECKS = [
    RoundCheck(
        season=2026,
        round=14,
        source=Source.WALK_FORWARD,
        players=[
            checked("p1", "Lautaro Martínez", "Inter", Role.FORWARD, 0.9, 0.5, True, 1, 6.5),
            checked("p2", "Yann Sommer", "Inter", Role.GOALKEEPER, 0.95, 0.0, True, 0, 5.5),
            checked("p4", "Bench Player", "Lecce", None, 0.1, 0.01, False, 0, 0.6),
        ],
    ),
    RoundCheck(
        season=2026,
        round=15,
        source=Source.LIVE,
        players=[
            checked("p1", "Lautaro Martínez", "Inter", Role.FORWARD, 0.9, 0.5, True, 2, 6.5),
            checked("p3", "Nikola Krstović", "Atalanta", Role.FORWARD, 0.8, 0.4, False, 0, 6.8),
            checked("p4", "Bench Player", "Lecce", None, 0.1, 0.01, True, 0, 0.6),
        ],
    ),
]


class FakeChecks(CheckRepository):
    def __init__(self, rounds=CHECKS):
        self.current = rounds

    def rounds(self):
        if self.current is None:
            raise DataUnavailableError("No checks yet")
        return self.current
