from fakes import MODELS, FakeForecasts, FakeModels
import pytest

from mister.application.errors import DataUnavailableError, PlayerNotFoundError
from mister.application.ports.inbound import RoundQuery
from mister.application.use_cases.models import ListChampionModelsService
from mister.application.use_cases.predictions import (
    GetPlayerForecastService,
    RankNextRoundService,
)
from mister.domain.scoring import Role, ScoreEngine, ScoringRules


def ranked(query=None, forecasts=None):
    service = RankNextRoundService(forecasts or FakeForecasts())
    return service.execute(query or RoundQuery())


def keys(round_points):
    return [points.player.player_key for points in round_points.players]


def test_players_are_ranked_by_expected_points():
    current = ranked()

    assert (current.season, current.round) == (2026, 16)
    assert keys(current) == ["p1", "p3", "p2", "p4"]
    assert current.players[0].exp_points == pytest.approx(0.9 * 6 + 0.52 * 3 + 0.1 - 0.025 - 0.002)


def test_points_follow_the_role_of_the_player():
    service = GetPlayerForecastService(FakeForecasts())

    sommer, unknown = service.execute("p2"), service.execute("p4")
    assert sommer.exp_points == pytest.approx(0.9 * 6 + 0.1 - 0.025 - 0.002 - 0.9 * 0.8)
    assert unknown.player.role is None
    assert unknown.exp_points == pytest.approx(0.1 * 6 + 0.01 * 3 + 0.1 - 0.025 - 0.002)


def test_filters_ignore_case_and_accents():
    assert keys(ranked(RoundQuery(team="inter"))) == ["p1", "p2"]
    assert keys(ranked(RoundQuery(name="martinez"))) == ["p1"]
    assert keys(ranked(RoundQuery(name="KRSTOVIC"))) == ["p3"]
    assert keys(ranked(RoundQuery(team="Juventus"))) == []


def test_players_can_be_filtered_by_role():
    assert keys(ranked(RoundQuery(role=Role.GOALKEEPER))) == ["p2"]
    assert keys(ranked(RoundQuery(role=Role.FORWARD))) == ["p1", "p3"]
    assert keys(ranked(RoundQuery(team="inter", role=Role.FORWARD))) == ["p1"]


def test_limit_keeps_the_best_players():
    assert keys(ranked(RoundQuery(limit=2))) == ["p1", "p3"]


def test_league_rules_change_the_points():
    service = GetPlayerForecastService(FakeForecasts(), ScoreEngine(ScoringRules(goal=4.0)))

    assert service.execute("p1").exp_points == pytest.approx(
        0.9 * 6 + 0.52 * 4 + 0.1 - 0.025 - 0.002
    )


def test_single_player_and_missing_player():
    service = GetPlayerForecastService(FakeForecasts())

    assert service.execute("p3").player.name == "Nikola Krstović"
    with pytest.raises(PlayerNotFoundError):
        service.execute("nobody")


def test_missing_data_reaches_the_caller():
    with pytest.raises(DataUnavailableError):
        ranked(forecasts=FakeForecasts(None))
    with pytest.raises(DataUnavailableError):
        GetPlayerForecastService(FakeForecasts(None)).execute("p1")
    with pytest.raises(DataUnavailableError):
        ListChampionModelsService(FakeModels(None)).execute()


def test_champion_models_are_listed():
    assert ListChampionModelsService(FakeModels()).execute() == MODELS
