import joblib
import pandas as pd
import pytest

from mister.modeling.evaluate import (
    MODELS,
    BoostingBinary,
    BoostingCount,
    EvaluationParams,
    Logistic,
)

PARAMS = EvaluationParams(lightgbm={"n_estimators": 50, "min_child_samples": 20})
WINDOWS = (3, 5, 10)
FIT_FORM = {
    **{f"played_last{k}": 1.0 for k in WINDOWS},
    **{f"started_last{k}": 1.0 for k in WINDOWS},
    **{f"minutes_last{k}": 90.0 for k in WINDOWS},
    "last_started": 1.0,
    "last_minutes": 90.0,
    "days_since_played": 7.0,
}
NO_FORM = {
    **{f"played_last{k}": 0.0 for k in WINDOWS},
    **{f"started_last{k}": 0.0 for k in WINDOWS},
    **{f"minutes_last{k}": 0.0 for k in WINDOWS},
    "last_started": 0.0,
    "last_minutes": 0.0,
}


@pytest.fixture(scope="module")
def table(pipeline):
    return pd.read_parquet(pipeline / "processed" / "features.parquet")


@pytest.fixture(scope="module")
def models(table):
    return {
        "played": BoostingBinary(PARAMS).fit(table, "played"),
        "goals": BoostingCount(PARAMS).fit(table, "goals"),
        "assists": BoostingCount(PARAMS).fit(table, "assists"),
        "yellow_card": Logistic(PARAMS).fit(table, "yellow_card"),
    }


@pytest.fixture(scope="module")
def champions(pipeline):
    return {target: joblib.load(pipeline / "models" / f"{target}.joblib") for target in MODELS}


def mean_prediction(model, table, **changes):
    return float(model.predict(table.assign(**changes)).mean())


def test_players_who_never_played_are_unlikely_to_play_or_score(models, table):
    newcomers = table[table["career_minutes"] == 0]
    regulars = table[table["played_last10"] == 1]

    assert len(newcomers) > 50
    assert (
        models["played"].predict(newcomers).mean()
        < 0.5 * models["played"].predict(regulars).mean()
    )
    assert models["goals"].predict(newcomers).mean() < 0.05


def test_predictions_stay_in_range(models, table):
    for target in ("played", "yellow_card"):
        prediction = models[target].predict(table)
        assert prediction.min() >= 0
        assert prediction.max() <= 1
    for target in ("goals", "assists"):
        assert models[target].predict(table).min() >= 0


@pytest.mark.parametrize("target", list(MODELS))
def test_identifiers_do_not_change_predictions(champions, table, target):
    model = champions[target]
    renamed = table.assign(
        player_key="someone",
        player_name="Someone Else",
        match_id="another-match",
        team_id="another-team",
        opponent_id="another-opponent",
    )

    pd.testing.assert_series_equal(
        pd.Series(model.predict(renamed)), pd.Series(model.predict(table))
    )


@pytest.mark.parametrize("target", list(MODELS))
def test_row_order_does_not_change_predictions(champions, table, target):
    model = champions[target]
    shuffled = table.sample(frac=1, random_state=0)

    expected = pd.Series(model.predict(table), index=table.index)
    pd.testing.assert_series_equal(
        pd.Series(model.predict(shuffled), index=shuffled.index), expected.loc[shuffled.index]
    )


def test_recent_form_raises_the_chance_of_playing(models, table):
    model = models["played"]

    assert (
        mean_prediction(model, table, **FIT_FORM) > mean_prediction(model, table, **NO_FORM) + 0.2
    )


def test_a_stronger_opponent_lowers_the_expected_goals(models, table):
    model = models["goals"]
    weaker = {"opponent_elo": table["opponent_elo"] - 150, "elo_diff": table["elo_diff"] + 150}
    stronger = {"opponent_elo": table["opponent_elo"] + 150, "elo_diff": table["elo_diff"] - 150}

    assert mean_prediction(model, table, **stronger) < mean_prediction(model, table, **weaker)


def test_a_better_scoring_record_raises_the_expected_goals(models, table):
    model = models["goals"]
    rate = table["career_goals_per90"]

    assert mean_prediction(model, table, career_goals_per90=rate * 2) > mean_prediction(
        model, table, career_goals_per90=rate / 2
    )


def test_more_recent_bookings_raise_the_chance_of_a_yellow_card(models, table):
    model = models["yellow_card"]

    assert mean_prediction(
        model, table, **{f"yellow_card_last{k}": 0.5 for k in WINDOWS}
    ) > mean_prediction(model, table, **{f"yellow_card_last{k}": 0.0 for k in WINDOWS})
