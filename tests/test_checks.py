from fakes import CHECKS, FakeChecks
import pytest

from mister.application.errors import DataUnavailableError, RoundNotFoundError
from mister.application.use_cases.checks import ReviewRoundService, ReviewRoundsService
from mister.domain.checks import check_metrics, rank_correlation, ranks
from mister.domain.scoring import Outcome, Role, ScoreEngine


def outcome(played=True, goals=0, assists=0, yellow=False, red=False, conceded=0):
    return Outcome(played, goals, assists, yellow, red, conceded)


def test_scored_points_add_bonuses_to_the_base_vote():
    engine = ScoreEngine()

    assert engine.points(outcome(goals=2, assists=1, yellow=True), Role.FORWARD) == 12.5
    assert engine.points(outcome(red=True), Role.DEFENDER) == 5


def test_players_who_did_not_play_score_nothing():
    assert ScoreEngine().points(outcome(played=False, goals=1), Role.FORWARD) == 0


def test_goalkeepers_lose_the_goals_conceded_or_earn_the_clean_sheet():
    engine = ScoreEngine()

    assert engine.points(outcome(conceded=2), Role.GOALKEEPER) == 4
    assert engine.points(outcome(conceded=0), Role.GOALKEEPER) == 7
    assert engine.points(outcome(conceded=2), Role.DEFENDER) == 6


def test_ties_share_the_mean_rank():
    assert ranks([3.0, 1.0, 3.0, 2.0]) == [3.5, 1.0, 3.5, 2.0]


def test_rank_correlation_follows_the_order_only():
    assert rank_correlation([1, 2, 3], [10, 20, 90]) == pytest.approx(1)
    assert rank_correlation([1, 2, 3], [9, 5, 1]) == pytest.approx(-1)
    assert rank_correlation([1, 1, 1], [1, 2, 3]) == 0


def test_round_metrics():
    metrics = check_metrics(
        p_played=[0.9, 0.8, 0.2, 0.6],
        played=[True, True, False, False],
        exp_goals=[0.5, 0.2, 0.0, 0.1],
        goals=[1, 0, 0, 0],
        exp_points=[7.0, 5.0, 1.0, 4.0],
        baseline_points=[5.0, 6.0, 1.0, 4.0],
        points=[9.0, 6.0, 0.0, 0.0],
        top=2,
    )

    assert (metrics.players, metrics.played, metrics.goals) == (4, 2, 1)
    assert metrics.played_accuracy == 0.75
    assert metrics.played_brier == pytest.approx((0.01 + 0.04 + 0.04 + 0.36) / 4)
    assert metrics.exp_goals == pytest.approx(0.8)
    assert metrics.average_points == 3.75
    assert metrics.best_points == 7.5
    assert metrics.model.top_points == 7.5
    assert metrics.model.error == pytest.approx((2 + 1 + 1 + 4) / 4)
    assert metrics.baseline.top_points == 7.5
    assert metrics.model.rank_correlation > metrics.baseline.rank_correlation


def test_every_played_round_is_reviewed_without_its_players():
    reviews = ReviewRoundsService(FakeChecks()).execute()

    assert [review.round for review in reviews] == [14, 15]
    assert all(review.players == [] for review in reviews)
    assert reviews[1].metrics.goals == 2


def test_a_round_review_ranks_players_by_expected_points():
    review = ReviewRoundService(FakeChecks()).execute(14)

    assert [checked.player.player_key for checked in review.players] == ["p1", "p2", "p4"]
    sommer = review.players[1]
    assert sommer.points == 7


def test_without_a_round_the_last_one_is_reviewed():
    assert ReviewRoundService(FakeChecks(list(reversed(CHECKS)))).execute().round == 15


def test_a_round_not_played_is_not_found():
    with pytest.raises(RoundNotFoundError):
        ReviewRoundService(FakeChecks()).execute(30)


def test_no_round_played_means_no_data():
    with pytest.raises(DataUnavailableError):
        ReviewRoundsService(FakeChecks([])).execute()
