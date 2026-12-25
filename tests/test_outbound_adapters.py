import json

import pytest

from mister.adapters.inbound.main import create
from mister.adapters.outbound.parquet_forecasts import ParquetForecastRepository
from mister.adapters.outbound.train_report import TrainReportCatalog
from mister.application.errors import DataUnavailableError


def test_parquet_repository_reads_the_scores_of_the_pipeline(pipeline):
    current = ParquetForecastRepository(pipeline / "processed" / "scores.parquet").next_round()

    assert (current.season, current.round) == (2026, 7)
    assert len(current.players) == 114
    first = current.players[0]
    assert first.kickoff.tzinfo is not None
    assert 0 <= first.forecast.p_played <= 1


def test_train_report_catalog_reads_the_champions(pipeline):
    champions = TrainReportCatalog(pipeline / "reports" / "train.json").champions()
    report = json.loads((pipeline / "reports" / "train.json").read_text(encoding="utf-8"))

    assert [c.target for c in champions] == list(report)
    assert {c.version for c in champions} == {"1"}


def test_missing_files_mean_data_unavailable(tmp_path):
    with pytest.raises(DataUnavailableError):
        ParquetForecastRepository(tmp_path / "scores.parquet").next_round()
    with pytest.raises(DataUnavailableError):
        TrainReportCatalog(tmp_path / "train.json").champions()


def test_the_composition_root_builds_the_app():
    assert create().title == "Mister"
