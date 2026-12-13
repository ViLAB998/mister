from dataclasses import dataclass, field
import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer
import yaml

from mister.config import INTERIM_DATA_DIR, PROJ_ROOT, REPORTS_DIR

app = typer.Typer()

OUTCOMES = [
    "listed",
    "started",
    "played",
    "minutes",
    "goals",
    "assists",
    "yellow_card",
    "sent_off",
]
FORM_COLUMNS = ["started", "played", "minutes", "goals", "assists", "yellow_card"]


@dataclass(frozen=True)
class SnapshotParams:
    roster_window: int = 10
    form_windows: list[int] = field(default_factory=lambda: [3, 5, 10])


# ---------------------------------------------------------------- rosters


def team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per match, numbered in time order within each team."""
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(
            pd.DataFrame(
                {
                    "match_id": matches["match_id"],
                    "season": matches["season"],
                    "round": matches["round"],
                    "kickoff_utc": matches["kickoff_utc"],
                    "team_id": matches[f"{side}_team_id"],
                    "opponent_id": matches[f"{other}_team_id"],
                    "home": side == "home",
                }
            )
        )
    team = pd.concat(sides).sort_values(["team_id", "kickoff_utc", "match_id"], ignore_index=True)
    team["team_match"] = team.groupby("team_id").cumcount()
    return team


def listings(appearances: pd.DataFrame, team: pd.DataFrame) -> pd.DataFrame:
    """Matchday squad listings with their outcomes and the team match number."""
    listed = appearances.assign(listed=True)[
        ["match_id", "team_id", "player_key", "player_name", *OUTCOMES]
    ]
    return listed.merge(team, on=["match_id", "team_id"])


def rosters(listed: pd.DataFrame, team: pd.DataFrame, window: int) -> pd.DataFrame:
    """Team, match and player of every roster row, computed point-in-time."""
    base = listed[["team_id", "team_match", "player_key"]]
    candidates = pd.concat(
        base.assign(team_match=base["team_match"] + offset) for offset in range(1, window + 1)
    ).drop_duplicates()
    candidates = candidates.merge(team, on=["team_id", "team_match"])

    # drop players whose latest listing before the match is with another team
    previous = listed[["kickoff_utc", "player_key", "team_id"]].rename(
        columns={"team_id": "last_team_id"}
    )
    candidates = pd.merge_asof(
        candidates.sort_values("kickoff_utc"),
        previous.sort_values("kickoff_utc"),
        on="kickoff_utc",
        by="player_key",
        allow_exact_matches=False,
    )
    roster = candidates[candidates["last_team_id"] == candidates["team_id"]]
    return roster.drop(columns="last_team_id")


def with_outcomes(roster: pd.DataFrame, listed: pd.DataFrame) -> pd.DataFrame:
    """Roster rows with what happened in the match; players not called up get zeros."""
    outcomes = listed[["match_id", "player_key", "player_name", *OUTCOMES]]
    rows = roster.merge(outcomes, on=["match_id", "player_key"], how="left")
    for column in OUTCOMES:
        rows[column] = rows[column].fillna(0)
    for column in ("listed", "started", "played", "yellow_card", "sent_off"):
        rows[column] = rows[column].astype(bool)
    for column in ("minutes", "goals", "assists"):
        rows[column] = rows[column].astype(int)
    return rows


# ---------------------------------------------------------------- features


def add_features(history: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Features of every row computed from the earlier rows of the same player."""
    history = history.sort_values(["player_key", "kickoff_utc", "match_id"], ignore_index=True)
    by_player = history.groupby("player_key", sort=False)
    numeric = history[FORM_COLUMNS].astype(float)
    previous = numeric.groupby(history["player_key"], sort=False).shift(1)

    features = {}
    for k in windows:
        rolling = (
            previous.groupby(history["player_key"], sort=False)
            .rolling(k, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .sort_index()
        )
        for column in FORM_COLUMNS:
            features[f"{column}_last{k}"] = rolling[column]

    features["history_matches"] = by_player.cumcount()
    features["last_started"] = previous["started"]
    features["last_minutes"] = previous["minutes"]
    features["last_sent_off"] = by_player["sent_off"].shift(1).astype(float)

    by_season = history.groupby(["player_key", "season"], sort=False)
    for column in ("played", "minutes", "goals", "assists", "yellow_card"):
        features[f"season_{column}"] = by_season[column].cumsum().astype(float) - history[
            column
        ].astype(float)
    career_minutes = by_player["minutes"].cumsum() - history["minutes"]
    career_goals = by_player["goals"].cumsum() - history["goals"]
    career_assists = by_player["assists"].cumsum() - history["assists"]
    features["career_minutes"] = career_minutes.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        features["career_goals_per90"] = np.where(
            career_minutes > 0, career_goals / career_minutes * 90, np.nan
        )
        features["career_assists_per90"] = np.where(
            career_minutes > 0, career_assists / career_minutes * 90, np.nan
        )

    last_played = history["kickoff_utc"].where(history["played"])
    last_played = last_played.groupby(history["player_key"], sort=False).shift(1)
    last_played = last_played.groupby(history["player_key"], sort=False).ffill()
    features["days_since_played"] = (history["kickoff_utc"] - last_played).dt.days.astype(float)

    return pd.concat([history, pd.DataFrame(features, index=history.index)], axis=1)


def build_snapshots(
    matches: pd.DataFrame, appearances: pd.DataFrame, params: SnapshotParams
) -> pd.DataFrame:
    team = team_matches(matches)
    listed = listings(appearances, team)
    roster = with_outcomes(rosters(listed, team, params.roster_window), listed)
    roster["in_roster"] = True

    # the history also holds the listings of players not yet in the roster (first call-ups)
    keys = ["match_id", "player_key"]
    first_listings = listed.merge(roster[keys], on=keys, how="left", indicator=True)
    first_listings = first_listings[first_listings["_merge"] == "left_only"].drop(columns="_merge")
    history = pd.concat([roster, first_listings.assign(in_roster=False)], ignore_index=True)

    snapshots = add_features(history, params.form_windows)
    snapshots = snapshots[snapshots["in_roster"]].drop(columns=["in_roster", "team_match"])
    names = listed.sort_values("kickoff_utc").groupby("player_key")["player_name"].last()
    snapshots["player_name"] = snapshots["player_key"].map(names)
    return snapshots.sort_values(
        ["kickoff_utc", "match_id", "team_id", "player_key"], ignore_index=True
    )


def summary(snapshots: pd.DataFrame) -> dict[str, float]:
    return {
        "rows": len(snapshots),
        "players": int(snapshots["player_key"].nunique()),
        "rows_per_team_match": round(
            len(snapshots) / snapshots[["match_id", "team_id"]].drop_duplicates().shape[0], 2
        ),
        "share_listed": round(float(snapshots["listed"].mean()), 4),
        "share_played": round(float(snapshots["played"].mean()), 4),
        "share_played_when_listed": round(
            float(snapshots.loc[snapshots["listed"], "played"].mean()), 4
        ),
    }


def load_params(path: Path) -> SnapshotParams:
    if not path.exists():
        return SnapshotParams()
    values = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("snapshots", {})
    return SnapshotParams(**values)


@app.command()
def main(
    input_dir: Path = INTERIM_DATA_DIR,
    output_dir: Path = INTERIM_DATA_DIR,
    params_path: Path = PROJ_ROOT / "params.yaml",
    report_path: Path = REPORTS_DIR / "snapshots.json",
) -> None:
    params = load_params(params_path)
    matches = pd.read_parquet(input_dir / "matches.parquet")
    appearances = pd.read_parquet(input_dir / "appearances.parquet")

    snapshots = build_snapshots(matches, appearances, params)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshots.to_parquet(output_dir / "player_snapshots.parquet", index=False)

    report = summary(snapshots)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.success(f"{report['rows']} player snapshots for {report['players']} players")


if __name__ == "__main__":
    app()
