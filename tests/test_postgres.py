import json
import uuid

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from sqlalchemy import func, select, text

from mister import publish as publish_stage
from mister.adapters.inbound.main import build_app
from mister.adapters.outbound.parquet_checks import ParquetCheckRepository
from mister.adapters.outbound.parquet_forecasts import ParquetForecastRepository
from mister.adapters.outbound.parquet_projection import ParquetProjectionRepository
from mister.adapters.outbound.postgres import (
    SCHEMA,
    PostgresCheckRepository,
    PostgresForecastRepository,
    PostgresModelCatalog,
    PostgresProjectionRepository,
    engine_for,
    players,
    prediction_runs,
    publish,
)
from mister.adapters.outbound.train_report import TrainReportCatalog
from mister.application.errors import DataUnavailableError


@pytest.fixture
def outputs(pipeline):
    scores = pd.read_parquet(pipeline / "processed" / "scores.parquet")
    report = json.loads((pipeline / "reports" / "train.json").read_text(encoding="utf-8"))
    projection = pd.read_parquet(pipeline / "processed" / "projection.parquet")
    return scores, report, projection


@pytest.fixture
def backtest(pipeline):
    return pd.read_parquet(pipeline / "processed" / "backtest.parquet")


def by_key(round_forecast):
    return {player.player_key: player for player in round_forecast.players}


def test_published_forecasts_match_the_pipeline_files(engine, pipeline, outputs):
    publish(engine, *outputs)

    stored = PostgresForecastRepository(engine).next_round()
    files = ParquetForecastRepository(pipeline / "processed" / "scores.parquet").next_round()
    assert (stored.season, stored.round) == (files.season, files.round)
    assert by_key(stored) == by_key(files)


def test_published_projection_matches_the_pipeline_files(engine, pipeline, outputs):
    publish(engine, *outputs)

    stored = PostgresProjectionRepository(engine).season()
    files = ParquetProjectionRepository(pipeline / "processed" / "projection.parquet").season()
    assert (stored.season, stored.from_round) == (files.season, files.from_round)
    assert by_key(stored) == by_key(files)


def test_published_models_match_the_training_report(engine, pipeline, outputs):
    publish(engine, *outputs)

    stored = PostgresModelCatalog(engine).champions()
    files = TrainReportCatalog(pipeline / "reports" / "train.json").champions()
    assert sorted(stored, key=lambda m: m.target) == sorted(files, key=lambda m: m.target)


def test_every_publication_is_a_new_run_and_the_latest_is_served(engine, outputs):
    scores, report, projection = outputs
    first = publish(engine, scores, report, projection)
    later = scores.assign(round=scores["round"] + 1, p_played=0.5)
    second = publish(engine, later, report, projection)

    assert (first, second) == (1, 2)
    current = PostgresForecastRepository(engine).next_round()
    assert current.round == int(scores["round"].iloc[0]) + 1
    assert {player.forecast.p_played for player in current.players} == {0.5}
    with engine.connect() as connection:
        assert connection.execute(select(func.count()).select_from(prediction_runs)).scalar() == 2
        assert connection.execute(select(func.count()).select_from(players)).scalar() == len(
            scores
        )


def test_players_follow_their_latest_team(engine, outputs):
    scores, report, projection = outputs
    publish(engine, scores, report, projection)
    moved = scores.copy()
    moved.loc[0, ["team_id", "team"]] = moved.loc[1, ["opponent_id", "opponent"]].to_list()
    publish(engine, moved, report, projection)

    with engine.connect() as connection:
        team = connection.execute(
            select(players.c.team_id).where(players.c.player_key == moved.loc[0, "player_key"])
        ).scalar_one()
    assert team == moved.loc[0, "team_id"]


def test_an_empty_database_means_data_unavailable(engine):
    with pytest.raises(DataUnavailableError):
        PostgresForecastRepository(engine).next_round()
    with pytest.raises(DataUnavailableError):
        PostgresModelCatalog(engine).champions()
    with pytest.raises(DataUnavailableError):
        PostgresProjectionRepository(engine).season()


@pytest.fixture
def bare(postgres_url):
    schema = f"bare_{uuid.uuid4().hex[:12]}"
    engine = engine_for(postgres_url, schema=schema)
    with engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    yield engine
    with engine.begin() as connection:
        connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    engine.dispose()


def test_a_database_never_published_means_data_unavailable(bare):
    with pytest.raises(DataUnavailableError):
        PostgresForecastRepository(bare).next_round()
    with pytest.raises(DataUnavailableError):
        PostgresModelCatalog(bare).champions()
    with pytest.raises(DataUnavailableError):
        PostgresProjectionRepository(bare).season()
    with pytest.raises(DataUnavailableError):
        PostgresCheckRepository(bare).rounds()


def test_the_api_answers_503_before_the_first_publish(bare):
    client = TestClient(
        build_app(
            PostgresForecastRepository(bare),
            PostgresModelCatalog(bare),
            PostgresProjectionRepository(bare),
            PostgresCheckRepository(bare),
        )
    )

    for path in ("/predictions", "/projections", "/models", "/checks"):
        assert client.get(path).status_code == 503
    assert client.get("/health").status_code == 200


def test_the_api_serves_the_database(engine, outputs):
    publish(engine, *outputs)
    client = TestClient(
        build_app(
            PostgresForecastRepository(engine),
            PostgresModelCatalog(engine),
            PostgresProjectionRepository(engine),
            PostgresCheckRepository(engine),
        )
    )

    body = client.get("/predictions", params={"limit": 3}).json()
    assert body["round"] == 7
    assert len(body["players"]) == 3
    assert {m["target"] for m in client.get("/models").json()} == set(outputs[1])
    season = client.get("/projections", params={"limit": 3}).json()
    assert (season["from_round"], len(season["players"])) == (7, 3)


@pytest.fixture
def default_schema(postgres_url):
    database = engine_for(postgres_url)
    drop = text(f'DROP SCHEMA IF EXISTS "{SCHEMA}" CASCADE')
    with database.begin() as connection:
        connection.execute(drop)
    yield database
    with database.begin() as connection:
        connection.execute(drop)
    database.dispose()


def test_the_publish_stage_writes_its_report(
    postgres_url, default_schema, pipeline, tmp_path, monkeypatch
):
    monkeypatch.setenv("DATABASE_URL", postgres_url)

    publish_stage.main(
        pipeline / "processed" / "scores.parquet",
        pipeline / "processed" / "projection.parquet",
        pipeline / "reports" / "train.json",
        tmp_path / "publish.json",
        pipeline / "processed" / "backtest.parquet",
    )

    report = json.loads((tmp_path / "publish.json").read_text(encoding="utf-8"))
    assert (report["round"], report["matches"], report["players"]) == (7, 3, 114)
    assert report["run_id"] == 1
    with default_schema.connect() as connection:
        tables = connection.execute(
            text("select table_name from information_schema.tables where table_schema = :schema"),
            {"schema": SCHEMA},
        ).scalars()
        assert set(tables) == {
            "teams",
            "players",
            "prediction_runs",
            "predictions",
            "projections",
            "run_models",
            "walk_forward",
        }


def test_the_publish_stage_needs_a_database(pipeline, tmp_path, monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(publish_stage.typer.Exit):
        publish_stage.main(
            pipeline / "processed" / "scores.parquet",
            pipeline / "processed" / "projection.parquet",
            pipeline / "reports" / "train.json",
            tmp_path / "publish.json",
        )


def test_without_published_predictions_every_round_is_walk_forward(
    engine, pipeline, outputs, backtest
):
    publish(engine, *outputs, backtest)

    stored = PostgresCheckRepository(engine).rounds()
    files = ParquetCheckRepository(pipeline / "processed" / "backtest.parquet").rounds()

    assert [check.round for check in stored] == [1, 2, 3, 4, 5, 6]
    assert {check.source for check in stored} == {"walk-forward"}
    assert [len(check.players) for check in stored] == [len(check.players) for check in files]
    first = {p.player_key: p for p in stored[0].players}
    for player in files[0].players:
        assert first[player.player_key].outcome == player.outcome
        assert first[player.player_key].forecast.p_played == pytest.approx(
            player.forecast.p_played
        )


def test_a_round_published_before_it_was_played_is_checked_live(engine, outputs, backtest):
    scores, report, projection = outputs
    round_six = backtest[backtest["round"] == 6]
    earlier = scores.drop(columns=["round", "match_id", "team_id", "opponent_id", "role"]).merge(
        round_six[["player_key", "round", "match_id", "team_id", "opponent_id", "role"]],
        on="player_key",
    )
    earlier = earlier.assign(p_played=0.5)
    publish(engine, earlier, report, projection)
    publish(engine, scores, report, projection, backtest)

    checks = {check.round: check for check in PostgresCheckRepository(engine).rounds()}

    assert checks[6].source == "live"
    assert checks[5].source == "walk-forward"
    assert {p.forecast.p_played for p in checks[6].players} == {0.5}
    assert len(checks[6].players) == len(set(earlier["player_key"]))


def test_publishing_again_replaces_the_walk_forward_rows(engine, outputs, backtest):
    publish(engine, *outputs, backtest)
    publish(engine, *outputs, backtest)

    rows = sum(len(check.players) for check in PostgresCheckRepository(engine).rounds())
    assert rows == len(backtest)
