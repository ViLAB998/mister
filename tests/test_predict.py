import json

import joblib
import numpy as np
import pandas as pd
import pytest

from mister.modeling.evaluate import Constant, EvaluationParams, setup_mlflow
from mister.modeling.predict import (
    PREDICTIONS,
    StaleFixturesError,
    fixture_rows,
    load_champions,
    main,
    predict,
    summary,
    upcoming_elo,
    upcoming_features,
)
from mister.modeling.train import RegistryParams, register
from mister.snapshot import SnapshotParams

KICKOFF = pd.Timestamp("2026-08-23", tz="UTC")
PLAYERS = {"A": ["a1", "a2", "a3"], "B": ["b1", "b2"]}


def make_matches(n=6):
    return pd.DataFrame(
        [
            {
                "match_id": f"m{i}",
                "season": 2026,
                "round": i + 1,
                "kickoff_utc": KICKOFF + pd.Timedelta(weeks=i),
                "home_team_id": "A" if i % 2 == 0 else "B",
                "home_team": "Alpha" if i % 2 == 0 else "Beta",
                "away_team_id": "B" if i % 2 == 0 else "A",
                "away_team": "Beta" if i % 2 == 0 else "Alpha",
                "home_goals": 1,
                "away_goals": 0,
            }
            for i in range(n)
        ]
    )


def make_appearances(matches):
    rows = []
    for i, match_id in enumerate(matches["match_id"]):
        for team, players in PLAYERS.items():
            for player in players:
                if player == "a3" and i < 3:
                    continue
                played = player != "a2"
                rows.append(
                    {
                        "match_id": match_id,
                        "team_id": team,
                        "player_key": player,
                        "player_name": player.upper(),
                        "started": played,
                        "played": played,
                        "minutes": 90 if played else 0,
                        "goals": int(player == "a1"),
                        "assists": 0,
                        "yellow_card": False,
                        "sent_off": False,
                    }
                )
    return pd.DataFrame(rows)


def make_elo(matches):
    return pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "elo_home": 1500.0,
            "elo_away": 1500.0,
            "elo_expected_home": 0.54,
        }
    )


RATINGS = pd.DataFrame({"team_id": ["A", "B"], "rating": [1600.0, 1400.0]})


def raw_fixture(fixture_id="f1", home="B", away="A"):
    names = {"A": "Alpha", "B": "Beta"}
    return {
        "id": fixture_id,
        "leagueYear": "2026-2027",
        "matchRound": "7",
        "kickoffUtc": "2026-10-04T16:00:00.000Z",
        "homeTeamId": home,
        "homeTeamName": names[home],
        "awayTeamId": away,
        "awayTeamName": names[away],
        "matchStatus": "SCHEDULED",
    }


def build(fixtures=None, matches=None):
    matches = make_matches() if matches is None else matches
    return upcoming_features(
        fixture_rows(fixtures or [raw_fixture()]),
        matches,
        make_appearances(matches),
        make_elo(matches),
        RATINGS,
        SnapshotParams(),
        30.0,
    )


class Fixed:
    def __init__(self, value):
        self.value = value

    def predict(self, table):
        return np.full(len(table), self.value)


CHAMPIONS = {target: (Fixed(0.1 * (i + 1)), "1") for i, target in enumerate(PREDICTIONS)}


def test_fixture_rows():
    rows = fixture_rows([raw_fixture()])

    assert rows.iloc[0][["match_id", "season", "round", "home_team_id"]].tolist() == [
        "f1",
        2026,
        7,
        "B",
    ]
    assert str(rows["kickoff_utc"].dt.tz) == "UTC"


def test_upcoming_elo_uses_the_latest_ratings():
    elo = upcoming_elo(fixture_rows([raw_fixture()]), RATINGS, 30.0).iloc[0]

    assert (elo["elo_home"], elo["elo_away"]) == (1400.0, 1600.0)
    assert elo["elo_expected_home"] == pytest.approx(1 / (1 + 10 ** (170 / 400)))


def test_upcoming_features_cover_the_rosters_of_both_teams():
    table = build()

    assert set(table["match_id"]) == {"f1"}
    assert sorted(table["player_key"]) == ["a1", "a2", "a3", "b1", "b2"]
    a1 = table.set_index("player_key").loc["a1"]
    assert a1["played_last3"] == 1
    assert a1["goals_last3"] == 1
    assert a1["career_goals"] == 6
    assert a1["home"] == 0
    assert a1["team_elo"] == 1600.0
    assert a1["opponent_elo"] == 1400.0
    assert (a1["team"], a1["opponent"]) == ("Alpha", "Beta")
    assert table.set_index("player_key").loc["a2", "played_last10"] == 0


def test_upcoming_features_ignore_fixtures_already_played():
    played = {**raw_fixture("m5"), "matchRound": "6"}

    assert set(build([played, raw_fixture()])["match_id"]) == {"f1"}
    with pytest.raises(StaleFixturesError):
        build([played])


def test_predict_and_summary():
    predictions = predict(build(), CHAMPIONS)

    assert list(predictions.columns[-5:]) == list(PREDICTIONS.values())
    assert predictions["p_played"].eq(0.1).all()
    report = summary(predictions, CHAMPIONS)
    assert (report["round"], report["matches"], report["players"]) == (7, 1, 5)
    assert report["expected_goals_per_match"] == pytest.approx(1.0)
    assert report["champion_versions"]["goals"] == "1"


def test_champions_are_loaded_from_the_registry(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    setup_mlflow(root=tmp_path, experiment="training")
    table = build()
    info = {
        "model": "constant",
        "skill": 0.0,
        "score": 1.0,
        "rows": 1,
        "seasons": "x",
        "features": 0,
    }
    for target in PREDICTIONS:
        path = tmp_path / f"{target}.joblib"
        joblib.dump(Constant().fit(pd.DataFrame({target: [0.25]}), target), path)
        register(target, path, info, EvaluationParams(), pd.DataFrame(), RegistryParams())

    champions = load_champions()

    assert set(champions) == set(PREDICTIONS)
    assert predict(table, champions)["exp_goals"].eq(0.25).all()


def test_main_writes_predictions_and_report(tmp_path, monkeypatch):
    matches = make_matches()
    interim = tmp_path / "interim"
    interim.mkdir()
    matches.to_parquet(interim / "matches.parquet")
    make_appearances(matches).to_parquet(interim / "appearances.parquet")
    make_elo(matches).to_parquet(interim / "team_elo.parquet")
    RATINGS.to_parquet(interim / "team_ratings.parquet")
    fixtures_path = tmp_path / "next_round.json"
    fixtures_path.write_text(json.dumps({"fixtures": [raw_fixture()]}), encoding="utf-8")
    monkeypatch.setattr("mister.modeling.predict.setup_mlflow", lambda experiment: None)
    monkeypatch.setattr("mister.modeling.predict.load_champions", lambda: CHAMPIONS)

    main(
        fixtures_path=fixtures_path,
        input_dir=interim,
        params_path=tmp_path / "params.yaml",
        output_path=tmp_path / "predictions.parquet",
        report_path=tmp_path / "predictions.json",
    )

    assert len(pd.read_parquet(tmp_path / "predictions.parquet")) == 5
    report = json.loads((tmp_path / "predictions.json").read_text(encoding="utf-8"))
    assert report["round"] == 7
