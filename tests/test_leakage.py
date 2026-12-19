import numpy as np
import pandas as pd
import pytest

from mister.elo import EloParams, games, run_elo
from mister.features import ID_COLUMNS, build_features, feature_columns
from mister.snapshot import SnapshotParams, build_snapshots

ELO_COLUMNS = ["match_id", "elo_home", "elo_away", "elo_expected_home"]
KEYS = ["match_id", "team_id", "player_key"]


def rebuild(matches, appearances, history):
    rated, _ = run_elo(games(matches, history), EloParams())
    team_elo = rated.loc[rated["match_id"].notna(), ELO_COLUMNS].reset_index(drop=True)
    snapshots = build_snapshots(matches, appearances, SnapshotParams())
    return team_elo, build_features(snapshots, matches, team_elo)


@pytest.fixture(scope="module")
def history(pipeline):
    interim = pipeline / "interim"
    return {
        name: pd.read_parquet(interim / f"{name}.parquet")
        for name in ("matches", "appearances", "results_history")
    }


@pytest.fixture(scope="module")
def cutoff(history):
    kickoffs = history["matches"]["kickoff_utc"].sort_values(ignore_index=True)
    return kickoffs.iloc[len(kickoffs) // 2]


def alter_from(matches, appearances, cutoff, seed=0):
    rng = np.random.default_rng(seed)
    matches, appearances = matches.copy(), appearances.copy()
    changed = matches["kickoff_utc"] >= cutoff
    matches.loc[changed, "home_goals"] = rng.integers(0, 6, changed.sum())
    matches.loc[changed, "away_goals"] = rng.integers(0, 6, changed.sum())

    later = appearances["kickoff_utc"] >= cutoff
    n = int(later.sum())
    appearances.loc[later, "played"] = True
    appearances.loc[later, "started"] = True
    appearances.loc[later, "minutes"] = 90
    appearances.loc[later, "goals"] = rng.integers(0, 4, n)
    appearances.loc[later, "assists"] = rng.integers(0, 4, n)
    appearances.loc[later, "yellow_card"] = rng.uniform(size=n) < 0.5
    appearances.loc[later, "sent_off"] = rng.uniform(size=n) < 0.2
    dropped = appearances.index[later][rng.uniform(size=n) < 0.3]
    return matches, appearances.drop(index=dropped)


def up_to(table, matches, cutoff, columns=None):
    played = matches.loc[matches["kickoff_utc"] <= cutoff, "match_id"]
    rows = table[table["match_id"].isin(played)]
    if columns is not None:
        rows = rows[columns]
    return rows.sort_values([c for c in KEYS if c in rows]).reset_index(drop=True)


def features_only(table):
    return [*ID_COLUMNS, *feature_columns(table)]


def test_features_ignore_the_match_itself_and_every_later_one(history, cutoff):
    matches, appearances, results = (
        history["matches"],
        history["appearances"],
        history["results_history"],
    )
    team_elo, table = rebuild(matches, appearances, results)
    changed_elo, changed_table = rebuild(*alter_from(matches, appearances, cutoff), results)

    columns = features_only(table)
    assert len(up_to(table, matches, cutoff)) > 1000
    pd.testing.assert_frame_equal(
        up_to(changed_table, matches, cutoff, columns), up_to(table, matches, cutoff, columns)
    )
    pd.testing.assert_frame_equal(
        up_to(changed_elo, matches, cutoff), up_to(team_elo, matches, cutoff)
    )


def test_rows_do_not_change_when_later_matches_are_removed(history, cutoff):
    matches, appearances, results = (
        history["matches"],
        history["appearances"],
        history["results_history"],
    )
    _, table = rebuild(matches, appearances, results)
    _, truncated = rebuild(
        matches[matches["kickoff_utc"] <= cutoff],
        appearances[appearances["kickoff_utc"] <= cutoff],
        results,
    )

    pd.testing.assert_frame_equal(
        up_to(truncated, matches, cutoff), up_to(table, matches, cutoff), check_like=True
    )


def test_the_check_catches_a_feature_built_from_the_match_itself(history, cutoff):
    matches, appearances, results = (
        history["matches"],
        history["appearances"],
        history["results_history"],
    )
    _, table = rebuild(matches, appearances, results)
    _, changed_table = rebuild(*alter_from(matches, appearances, cutoff), results)

    def leak(frame):
        return frame.assign(goals_last0=frame["goals"].astype(float))

    columns = features_only(leak(table))
    assert "goals_last0" in columns
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(
            up_to(leak(changed_table), matches, cutoff, columns),
            up_to(leak(table), matches, cutoff, columns),
        )
