from mister.application.errors import DataUnavailableError, RoundNotFoundError
from mister.application.ports.inbound import CheckedPoints, ReviewRound, ReviewRounds, RoundReview
from mister.application.ports.outbound import CheckRepository
from mister.domain.checks import RoundCheck, check_metrics
from mister.domain.scoring import ScoreEngine


def review(check: RoundCheck, engine: ScoreEngine, with_players: bool) -> RoundReview:
    scored = sorted(
        (
            CheckedPoints(
                player=player,
                exp_points=engine.expected_points(player.forecast, player.role),
                points=engine.points(player.outcome, player.role),
            )
            for player in check.players
        ),
        key=lambda checked: checked.exp_points,
        reverse=True,
    )
    metrics = check_metrics(
        [checked.player.forecast.p_played for checked in scored],
        [checked.player.outcome.played for checked in scored],
        [checked.player.forecast.exp_goals for checked in scored],
        [checked.player.outcome.goals for checked in scored],
        [checked.exp_points for checked in scored],
        [checked.player.baseline_points for checked in scored],
        [checked.points for checked in scored],
    )
    return RoundReview(
        season=check.season,
        round=check.round,
        source=check.source,
        metrics=metrics,
        players=scored if with_players else [],
    )


def played_rounds(checks: CheckRepository) -> list[RoundCheck]:
    rounds = [check for check in checks.rounds() if check.players]
    if not rounds:
        raise DataUnavailableError("No round to check yet: run the backtest stage")
    return sorted(rounds, key=lambda check: check.round)


class ReviewRoundsService(ReviewRounds):
    def __init__(self, checks: CheckRepository, engine: ScoreEngine | None = None):
        self.checks = checks
        self.engine = engine or ScoreEngine()

    def execute(self) -> list[RoundReview]:
        return [review(check, self.engine, False) for check in played_rounds(self.checks)]


class ReviewRoundService(ReviewRound):
    def __init__(self, checks: CheckRepository, engine: ScoreEngine | None = None):
        self.checks = checks
        self.engine = engine or ScoreEngine()

    def execute(self, round_: int | None = None) -> RoundReview:
        rounds = played_rounds(self.checks)
        if round_ is None:
            return review(rounds[-1], self.engine, True)
        for check in rounds:
            if check.round == round_:
                return review(check, self.engine, True)
        raise RoundNotFoundError(round_)
