import math

from fakes import MODELS, FakeForecasts, FakeModels, FakeProjections
import pytest

from mister.application.errors import DataUnavailableError, PlayerNotFoundError
from mister.application.ports.inbound import PlayerQuery
from mister.application.use_cases.models import ListChampionModelsService
from mister.application.use_cases.predictions import (
    GetPlayerForecastService,
    RankNextRoundService,
)
from mister.application.use_cases.projections import RankSeasonService
from mister.domain.scoring import Role, ScoreEngine, ScoringRules


def ranked(query=None, forecasts=None):
    service = RankNextRoundService(forecasts or FakeForecasts())
    return service.execute(query or PlayerQuery())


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
    assert sommer.exp_points == pytest.approx(
        0.9 * 6 + 0.1 - 0.025 - 0.002 - 0.9 * 0.8 + 0.9 * math.exp(-0.8)
    )
    assert unknown.player.role is None
    assert unknown.exp_points == pytest.approx(0.1 * 6 + 0.01 * 3 + 0.1 - 0.025 - 0.002)


def test_filters_ignore_case_and_accents():
    assert keys(ranked(PlayerQuery(team="inter"))) == ["p1", "p2"]
    assert keys(ranked(PlayerQuery(name="martinez"))) == ["p1"]
    assert keys(ranked(PlayerQuery(name="KRSTOVIC"))) == ["p3"]
    assert keys(ranked(PlayerQuery(team="Juventus"))) == []


def test_players_can_be_filtered_by_role():
    assert keys(ranked(PlayerQuery(role=Role.GOALKEEPER))) == ["p2"]
    assert keys(ranked(PlayerQuery(role=Role.FORWARD))) == ["p1", "p3"]
    assert keys(ranked(PlayerQuery(team="inter", role=Role.FORWARD))) == ["p1"]


def test_limit_keeps_the_best_players():
    assert keys(ranked(PlayerQuery(limit=2))) == ["p1", "p3"]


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


def test_the_rest_of_the_season_is_ranked_with_the_role_of_each_player():
    season = RankSeasonService(FakeProjections()).execute(PlayerQuery())

    assert (season.season, season.from_round) == (2026, 16)
    assert [p.player.player_key for p in season.players] == ["p1", "p3", "p2", "p4"]
    sommer = season.players[2]
    assert sommer.exp_points == pytest.approx(19 * 6 + 2 - 1.5 - 0.1 - 19 * 0.9 + 7)


def test_the_season_is_filtered_like_the_next_round():
    service = RankSeasonService(FakeProjections())

    assert [p.player.player_key for p in service.execute(PlayerQuery(team="inter")).players] == [
        "p1",
        "p2",
    ]
    assert len(service.execute(PlayerQuery(limit=1)).players) == 1
    with pytest.raises(DataUnavailableError):
        RankSeasonService(FakeProjections(None)).execute(PlayerQuery())
