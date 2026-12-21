from fakes import MODELS, FakeForecasts, FakeModels
import pytest

from mister.application.ports import DataUnavailableError
from mister.application.services import ModelService, PlayerNotFoundError, PredictionService
from mister.domain.scoring import ScoreEngine, ScoringRules


def test_players_are_ranked_by_expected_points():
    current = PredictionService(FakeForecasts()).next_round()

    assert (current.season, current.round) == (2026, 16)
    assert [points.player.player_key for points in current.players] == ["p1", "p3", "p2", "p4"]
    lautaro = current.players[0]
    assert lautaro.exp_points == pytest.approx(0.9 * 6 + 0.52 * 3 + 0.1 - 0.025 - 0.002)
    assert lautaro.exp_points_goalkeeper == pytest.approx(lautaro.exp_points - 0.9 * 1.2)


def test_filters_ignore_case_and_accents():
    service = PredictionService(FakeForecasts())

    assert [p.player.player_key for p in service.next_round(team="inter").players] == ["p1", "p2"]
    assert [p.player.player_key for p in service.next_round(name="martinez").players] == ["p1"]
    assert [p.player.player_key for p in service.next_round(name="KRSTOVIC").players] == ["p3"]
    assert service.next_round(team="Juventus").players == []


def test_limit_keeps_the_best_players():
    players = PredictionService(FakeForecasts()).next_round(limit=2).players

    assert [p.player.player_key for p in players] == ["p1", "p3"]


def test_league_rules_change_the_points():
    rules = ScoringRules(goal=4.0)
    service = PredictionService(FakeForecasts(), ScoreEngine(rules))

    assert service.player("p1").exp_points == pytest.approx(
        0.9 * 6 + 0.52 * 4 + 0.1 - 0.025 - 0.002
    )


def test_single_player_and_missing_player():
    service = PredictionService(FakeForecasts())

    assert service.player("p3").player.name == "Nikola Krstović"
    with pytest.raises(PlayerNotFoundError):
        service.player("nobody")


def test_missing_data_reaches_the_caller():
    with pytest.raises(DataUnavailableError):
        PredictionService(FakeForecasts(None)).next_round()
    with pytest.raises(DataUnavailableError):
        ModelService(FakeModels(None)).champions()


def test_model_service_lists_the_champions():
    assert ModelService(FakeModels()).champions() == MODELS
