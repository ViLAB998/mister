import numpy as np
import pandas as pd

from mister.modeling.monitor import (
    MonitoringParams,
    alerts,
    feature_drift,
    load_monitoring_params,
    psi,
    trend,
)


def test_psi_is_zero_for_the_same_distribution_and_grows_with_a_shift():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, 5000)

    assert psi(reference, rng.normal(0, 1, 5000)) < 0.02
    assert (
        0.1 < psi(reference, rng.normal(0.5, 1, 5000)) < psi(reference, rng.normal(1.5, 1, 5000))
    )


def test_psi_counts_missing_values_and_repeated_values():
    reference = np.array([0.0] * 80 + [1.0] * 20)

    assert psi(reference, reference) == 0
    assert psi(reference, np.array([0.0] * 20 + [1.0] * 80)) > 0.25
    assert psi(reference, np.array([0.0] * 40 + [np.nan] * 60)) > 0.25
    assert np.isnan(psi(np.array([]), reference))


def test_feature_drift_compares_the_same_rounds_of_earlier_seasons():
    rows = []
    for season, shift in ((2024, 0.0), (2025, 0.0), (2026, 3.0)):
        for round_ in (1, 2, 3, 4):
            late = round_ >= 3
            rows += [
                {
                    "season": season,
                    "round": round_,
                    "played_last5": i / 50 + (shift if late else 0),
                }
                for i in range(50)
            ]
    table = pd.DataFrame(rows)

    assert feature_drift(table, 2) == {"played_last5": feature_drift(table, 2)["played_last5"]}
    assert feature_drift(table, 2)["played_last5"] > 1
    assert feature_drift(table[table["round"] <= 2], 2)["played_last5"] == 0


def latest(rank=0.7, form=0.6, brier=0.1):
    return {
        "played_brier": brier,
        "model": {"rank_correlation": rank},
        "baseline": {"rank_correlation": form},
    }


def test_alerts_follow_the_thresholds():
    params = MonitoringParams()
    quiet = {"feature": {"played_last5": 0.1}, "prediction": {"p_played": 0.05}}

    assert alerts(latest(), quiet, params) == []
    found = alerts(
        latest(rank=0.4, form=0.45, brier=0.2),
        {"feature": {"played_last5": 0.3}, "prediction": {"p_played": 0.26}},
        params,
    )
    assert [(alert["kind"], alert["name"]) for alert in found] == [
        ("performance", "rank_correlation"),
        ("performance", "played_brier"),
        ("performance", "rank_correlation_below_recent_form"),
        ("feature_drift", "played_last5"),
        ("prediction_drift", "p_played"),
    ]


def test_trend_draws_the_rounds(tmp_path):
    round_ = {
        "played_brier": 0.1,
        "best_points": 10.0,
        "exp_goals": 25.0,
        "goals": 27,
        "model": {"rank_correlation": 0.7, "top_points": 7.0},
        "baseline": {"rank_correlation": 0.6, "top_points": 6.5},
    }
    path = tmp_path / "figures" / "monitoring.png"

    trend({"season": 2026, "by_round": {"1": round_, "2": round_}}, MonitoringParams(), path)

    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_load_monitoring_params(tmp_path):
    path = tmp_path / "params.yaml"
    path.write_text("monitoring:\n  psi_alert: 0.2\n", encoding="utf-8")

    assert load_monitoring_params(path) == MonitoringParams(psi_alert=0.2)
    assert load_monitoring_params(tmp_path / "missing.yaml") == MonitoringParams()
