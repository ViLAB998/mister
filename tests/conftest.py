import pytest
from synthetic_data import generate

from mister import clean, elo, features, snapshot, validate
from mister.config import PROJ_ROOT
from mister.modeling import ablation, evaluate, predict, score, train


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
    setup = evaluate.setup_mlflow
    for module in (train, predict):
        monkeypatch.setattr(
            module, "setup_mlflow", lambda experiment: setup(root=root, experiment=experiment)
        )

    generate(raw)
    validate.main(raw / "goal_api", raw / "datahub", reports / "validation.json")
    clean.main(raw / "goal_api", raw / "datahub", interim, reports / "cleaning.json")
    elo.main(interim, interim, params, reports / "elo.json")
    snapshot.main(interim, interim, params, reports / "snapshots.json")
    features.main(interim, processed, reports / "features.json")
    table = processed / "features.parquet"
    evaluate.main(table, params, reports / "evaluation.json", track=False)
    ablation.main(table, params, reports / "ablation.json", track=False)
    train.main(table, reports / "evaluation.json", params, root / "models", reports / "train.json")
    predict.main(
        raw / "fixtures" / "next_round.json",
        interim,
        params,
        processed / "predictions.parquet",
        reports / "predictions.json",
    )
    score.main(
        processed / "predictions.parquet",
        params,
        processed / "scores.parquet",
        reports / "scores.json",
    )
    monkeypatch.undo()
    return root
