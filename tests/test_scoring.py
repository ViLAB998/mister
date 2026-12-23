import math

import pytest

from mister.domain.scoring import Forecast, Role, ScoreEngine, ScoringRules, SeasonTotals

STRIKER = Forecast(
    p_played=0.9,
    exp_goals=0.45,
    exp_assists=0.15,
    p_yellow_card=0.08,
    p_sent_off=0.003,
    exp_goals_conceded=1.2,
)


def test_expected_points_of_an_outfield_player():
    points = ScoreEngine().expected_points(STRIKER, Role.FORWARD)

    assert points == pytest.approx(5.4 + 1.35 + 0.15 - 0.04 - 0.003)


def test_goals_conceded_count_only_for_goalkeepers():
    engine = ScoreEngine()
    outfield = engine.expected_points(STRIKER, Role.DEFENDER)

    assert engine.expected_points(STRIKER, Role.GOALKEEPER) == pytest.approx(
        outfield - 0.9 * 1.2 + 0.9 * math.exp(-1.2)
    )
    assert engine.expected_points(STRIKER, Role.MIDFIELDER) == pytest.approx(outfield)


def test_players_who_never_play_score_nothing():
    bench = Forecast(0.0, 0.0, 0.0, 0.0, 0.0, 1.5)

    assert ScoreEngine().expected_points(bench, Role.GOALKEEPER) == 0
    assert ScoreEngine().expected_points_if_played(bench, Role.GOALKEEPER) == 0


def test_expected_points_if_played():
    points = ScoreEngine().expected_points_if_played(STRIKER, Role.FORWARD)

    assert points == pytest.approx((5.4 + 1.35 + 0.15 - 0.04 - 0.003) / 0.9)


def test_league_rules():
    rules = ScoringRules(goal=4.5, base_vote=0)
    forecast = Forecast(1.0, 1.0, 0.0, 0.0, 0.0)

    assert ScoreEngine(rules).expected_points(forecast, Role.DEFENDER) == pytest.approx(4.5)


def test_roles_use_the_letters_of_the_official_list():
    assert [role.value for role in Role] == ["P", "D", "C", "A"]
    assert Role("P") is Role.GOALKEEPER


def test_the_clean_sheet_bonus_is_a_league_rule():
    without = ScoreEngine(ScoringRules(clean_sheet=0.0))
    keeper = ScoreEngine().expected_points(STRIKER, Role.GOALKEEPER)

    assert keeper - without.expected_points(STRIKER, Role.GOALKEEPER) == pytest.approx(
        0.9 * math.exp(-1.2)
    )


def test_season_points_add_up_the_season_totals():
    totals = SeasonTotals(
        exp_appearances=20.0,
        exp_goals=0.0,
        exp_assists=0.5,
        exp_yellow_cards=1.0,
        exp_red_cards=0.1,
        exp_goals_conceded=1.1,
        exp_clean_sheets=6.0,
    )
    engine = ScoreEngine()

    assert engine.season_points(totals, Role.GOALKEEPER) == pytest.approx(
        120 + 0.5 - 0.5 - 0.1 - 22 + 6
    )
    assert engine.season_points(totals, Role.DEFENDER) == pytest.approx(120 + 0.5 - 0.5 - 0.1)
