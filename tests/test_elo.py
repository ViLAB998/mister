import json

import pandas as pd
import pytest

from mister.domain.teams import canonical
from mister.elo import (
    EloParams,
    evaluate,
    expected,
    games,
    goal_multiplier,
    load_params,
    main,
    result,
    run_elo,
    team_names,
)

PARAMS = EloParams(k=20, home_advantage=60, initial=1500, season_regression=0.2)


def game(season, day, home, away, home_goals, away_goals, match_id=None):
    return {
        "match_id": match_id,
        "season": season,
        "kickoff_utc": pd.Timestamp(f"{season}-09-{day:02d}", tz="UTC"),
        "home_team_id": None,
        "away_team_id": None,
        "home": home,
        "away": away,
        "home_goals": home_goals,
        "away_goals": away_goals,
    }


def goal_api_matches(rows):
    return pd.DataFrame(
        [
            {
                "match_id": match_id,
                "season": season,
                "kickoff_utc": pd.Timestamp(kickoff, tz="UTC"),
                "home_team_id": home_id,
                "home_team": home,
                "away_team_id": away_id,
                "away_team": away,
                "home_goals": hg,
                "away_goals": ag,
            }
            for match_id, season, kickoff, home_id, home, away_id, away, hg, ag in rows
        ]
    )


# ---------------------------------------------------------------- formulas


def test_canonical_names():
    assert canonical("AC Milan") == "Milan"
    assert canonical("Juventus FC ") == "Juventus"
    assert canonical("Napoli") == "Napoli"


def test_expected_is_symmetric():
    assert expected(0) == pytest.approx(0.5)
    assert expected(400) == pytest.approx(10 / 11)
    assert expected(150) + expected(-150) == pytest.approx(1)


@pytest.mark.parametrize(("difference", "multiplier"), [(0, 1), (1, 1), (-2, 1.5), (3, 1.75)])
def test_goal_multiplier(difference, multiplier):
    assert goal_multiplier(difference) == multiplier


def test_result():
    assert (result(2, 1), result(1, 1), result(0, 3)) == (1.0, 0.5, 0.0)


# ---------------------------------------------------------------- ratings


def test_a_home_win_between_equal_teams():
    rated, final = run_elo(pd.DataFrame([game(2015, 1, "A", "B", 1, 0)]), PARAMS)

    gain = 20 * (1 - expected(60))
    assert rated.loc[0, "elo_home"] == rated.loc[0, "elo_away"] == 1500
    assert final["A"] == pytest.approx(1500 + gain)
    assert final["B"] == pytest.approx(1500 - gain)


def test_ratings_are_pre_match():
    rows = [game(2015, 1, "A", "B", 3, 0), game(2015, 8, "A", "B", 0, 0)]
    rated, _ = run_elo(pd.DataFrame(rows), PARAMS)

    assert rated.loc[0, "elo_home"] == 1500
    assert rated.loc[1, "elo_home"] > 1500


def test_newcomers_start_from_the_relegated_teams_and_ratings_regress():
    rows = [
        game(2015, 1, "A", "B", 2, 0),
        game(2015, 2, "C", "D", 0, 2),
        game(2016, 1, "A", "E", 1, 1),
    ]
    rated, final = run_elo(pd.DataFrame(rows), PARAMS)
    after_2015 = {
        "A": rated.loc[0, "elo_home"] + 20 * (1 - expected(60)) * 1.5,
        "B": rated.loc[0, "elo_away"] - 20 * (1 - expected(60)) * 1.5,
        "C": 1500 + 20 * (0 - expected(60)) * 1.5,
        "D": 1500 - 20 * (0 - expected(60)) * 1.5,
    }
    mean = sum(after_2015.values()) / 4
    regressed = {t: mean + (r - mean) * 0.8 for t, r in after_2015.items()}

    second_season = rated.iloc[2]
    assert second_season["elo_home"] == pytest.approx(regressed["A"])
    newcomer = (regressed["B"] + regressed["C"] + regressed["D"]) / 3
    assert second_season["elo_away"] == pytest.approx(newcomer)
    assert set(final) == {"A", "B", "C", "D", "E"}


def test_evaluate_compares_with_a_constant_forecast():
    rows = [
        game(2015, 1, "A", "B", 1, 0),
        game(2015, 2, "B", "A", 0, 0),
        game(2016, 1, "A", "B", 2, 0, match_id="m1"),
    ]
    rated, _ = run_elo(pd.DataFrame(rows), PARAMS)
    metrics = evaluate(rated)

    assert metrics["matches"] == 1
    assert metrics["brier_constant"] == pytest.approx((1 - 0.75) ** 2)


# ---------------------------------------------------------------- inputs


def test_team_names_merge_aliases_of_the_same_id():
    matches = goal_api_matches(
        [
            ("m1", 2021, "2021-08-21", "id-mil", "AC Milan", "id-rom", "Roma", 1, 0),
            ("m2", 2022, "2022-08-20", "id-rom", "AS Roma", "id-mil", "Milan", 1, 1),
        ]
    )
    assert team_names(matches) == {"id-mil": "Milan", "id-rom": "Roma"}


def test_team_names_rejects_two_ids_for_one_team():
    matches = goal_api_matches(
        [
            ("m1", 2021, "2021-08-21", "id-1", "AC Milan", "id-rom", "Roma", 1, 0),
            ("m2", 2022, "2022-08-20", "id-2", "Milan", "id-rom", "Roma", 1, 1),
        ]
    )
    with pytest.raises(ValueError, match="Ambiguous team -> team_id"):
        team_names(matches)


def test_games_put_the_warm_up_before_the_goal_api_window():
    matches = goal_api_matches(
        [("m1", 2021, "2021-08-21 18:45", "id-mil", "AC Milan", "id-rom", "AS Roma", 2, 1)]
    )
    history = pd.DataFrame(
        {
            "season": [2020, 2021],
            "date": pd.to_datetime(["2020-09-26", "2021-08-21"]),
            "home_team": ["Milan", "Inter"],
            "away_team": ["Roma", "Genoa"],
            "home_goals": [1, 4],
            "away_goals": [1, 0],
        }
    )
    all_games = games(matches, history)

    assert all_games["season"].tolist() == [2020, 2021]
    assert all_games["home"].tolist() == ["Milan", "Milan"]
    assert all_games["match_id"].tolist() == [None, "m1"]


# ---------------------------------------------------------------- stage


def test_load_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("elo:\n  k: 30\n  home_advantage: 50\n", encoding="utf-8")

    assert load_params(path) == EloParams(k=30, home_advantage=50)
    assert load_params(tmp_path / "missing.yaml") == EloParams()


def test_main_writes_ratings_and_report(tmp_path):
    goal_api_matches(
        [
            ("m1", 2021, "2021-08-21", "id-mil", "AC Milan", "id-rom", "AS Roma", 2, 1),
            ("m2", 2021, "2021-08-28", "id-rom", "Roma", "id-mil", "Milan", 0, 0),
        ]
    ).to_parquet(tmp_path / "matches.parquet")
    pd.DataFrame(
        {
            "season": [2020],
            "date": pd.to_datetime(["2020-09-26"]),
            "home_team": ["Milan"],
            "away_team": ["Roma"],
            "home_goals": [1],
            "away_goals": [0],
        }
    ).to_parquet(tmp_path / "results_history.parquet")

    main(
        input_dir=tmp_path,
        output_dir=tmp_path,
        params_path=tmp_path / "params.yaml",
        report_path=tmp_path / "elo.json",
    )

    team_elo = pd.read_parquet(tmp_path / "team_elo.parquet")
    ratings = pd.read_parquet(tmp_path / "team_ratings.parquet")
    assert team_elo["match_id"].tolist() == ["m1", "m2"]
    assert team_elo.loc[0, "elo_home"] > team_elo.loc[0, "elo_away"]
    assert ratings["team"].tolist() == ["Milan", "Roma"]
    assert json.loads((tmp_path / "elo.json").read_text(encoding="utf-8"))["matches"] == 2
