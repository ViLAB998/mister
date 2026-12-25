from pathlib import Path
import tempfile
import uuid

import pgembed
import pytest
from sqlalchemy import text
from synthetic_data import generate

from mister import clean, elo, features, roles, snapshot, validate
from mister.adapters.outbound.postgres import create_tables, engine_for
from mister.config import PROJ_ROOT
from mister.modeling import (
    ablation,
    backtest,
    evaluate,
    monitor,
    predict,
    project,
    score,
    train,
)


@pytest.fixture(scope="session")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipeline")
    params = root / "params.yaml"
    params.write_text(
        (PROJ_ROOT / "params.yaml")
        .read_text(encoding="utf-8")
        .replace("n_estimators: 300", "n_estimators: 50")
        .replace("min_child_samples: 100", "min_child_samples: 20"),
        encoding="utf-8",
    )
    raw, interim, processed, reports = (
        root / name for name in ("raw", "interim", "processed", "reports")
    )
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_ARTIFACT_ROOT", raising=False)
    setup = evaluate.setup_mlflow
    for module in (train, predict, project, monitor):
        monkeypatch.setattr(
            module, "setup_mlflow", lambda experiment: setup(root=root, experiment=experiment)
        )

    generate(raw)
    validate.main(raw / "goal_api", raw / "datahub", reports / "validation.json")
    clean.main(raw / "goal_api", raw / "datahub", interim, reports / "cleaning.json")
    roles.main(
        interim / "lineup_slots.parquet",
        params,
        processed / "roles.parquet",
        reports / "roles.json",
    )
    elo.main(interim, interim, params, reports / "elo.json")
    snapshot.main(interim, interim, params, reports / "snapshots.json")
    features.main(interim, processed, reports / "features.json")
    table = processed / "features.parquet"
    evaluate.main(table, params, reports / "evaluation.json", track=False)
    ablation.main(table, params, reports / "ablation.json", track=False)
    backtest.main(
        table,
        interim,
        processed / "roles.parquet",
        reports / "evaluation.json",
        params,
        processed / "backtest.parquet",
        reports / "backtest.json",
    )
    train.main(table, reports / "evaluation.json", params, root / "models", reports / "train.json")
    predict.main(
        raw / "fixtures" / "next_round.json",
        interim,
        params,
        processed / "predictions.parquet",
        reports / "predictions.json",
    )
    monitor.main(
        table,
        processed / "backtest.parquet",
        processed / "predictions.parquet",
        reports / "backtest.json",
        params,
        reports / "figures" / "monitoring.png",
        reports / "monitoring.json",
    )
    score.main(
        processed / "predictions.parquet",
        processed / "roles.parquet",
        params,
        processed / "scores.parquet",
        reports / "scores.json",
    )
    project.main(
        raw / "fixtures",
        interim,
        processed / "roles.parquet",
        params,
        processed / "projection.parquet",
        reports / "projection.json",
    )
    monkeypatch.undo()
    return root


@pytest.fixture(scope="session")
def postgres_url():
    data_dir = Path(tempfile.gettempdir()) / "mister-test-postgres"
    data_dir.mkdir(exist_ok=True)
    server = pgembed.get_server(data_dir, cleanup_mode="stop")
    return server.get_uri()


@pytest.fixture
def engine(postgres_url):
    schema = f"test_{uuid.uuid4().hex[:12]}"
    engine = engine_for(postgres_url, schema=schema)
    create_tables(engine, schema)
    yield engine
    with engine.begin() as connection:
        connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    engine.dispose()
