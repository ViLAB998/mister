import json
from pathlib import Path

from loguru import logger
import pandas as pd
import typer

from mister.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, REPORTS_DIR
from mister.snapshot import OUTCOMES, team_matches

app = typer.Typer()

ID_COLUMNS = [
    "match_id",
    "season",
    "round",
    "kickoff_utc",
    "team_id",
    "opponent_id",
    "player_key",
    "player_name",
]
AUXILIARY_COLUMNS = ["history_matches", "career_minutes", "career_goals", "career_assists"]
CONTEXT_FEATURES = ["home", "new_season"]
TEAM_FORM_WINDOW = 5
NEW_SEASON_ROUNDS = 3


def feature_columns(table: pd.DataFrame) -> list[str]:
    excluded = set(ID_COLUMNS) | set(OUTCOMES) | set(AUXILIARY_COLUMNS)
    return [column for column in table.columns if column not in excluded]


def feature_group(name: str) -> str:
    if name in CONTEXT_FEATURES:
        return "context"
    if name.startswith("opponent_") or name == "elo_diff":
        return "opponent"
    for prefix in ("team", "season", "career"):
        if name.startswith(f"{prefix}_"):
            return prefix
    return "form"


def feature_groups(table: pd.DataFrame) -> dict[str, list[str]]:
    groups = {}
    for column in feature_columns(table):
        groups.setdefault(feature_group(column), []).append(column)
    return groups


def team_context(matches: pd.DataFrame, team_elo: pd.DataFrame) -> pd.DataFrame:
    team = team_matches(matches)
    goals = pd.concat(
        [
            matches[["match_id", f"{side}_team_id", f"{side}_goals", f"{other}_goals"]].set_axis(
                ["match_id", "team_id", "goals_for", "goals_against"], axis=1
            )
            for side, other in (("home", "away"), ("away", "home"))
        ]
    )
    team = team.merge(goals, on=["match_id", "team_id"])
    team = team.sort_values(["team_id", "kickoff_utc", "match_id"], ignore_index=True)
    previous = team.groupby("team_id")[["goals_for", "goals_against"]].shift(1)
    recent = (
        previous.groupby(team["team_id"])
        .rolling(TEAM_FORM_WINDOW, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .sort_index()
    )
    team["team_goals_for_recent"] = recent["goals_for"]
    team["team_goals_against_recent"] = recent["goals_against"]

    elo = team_elo[["match_id", "elo_home", "elo_away", "elo_expected_home"]]
    team = team.merge(elo, on="match_id", how="left")
    team["team_elo"] = team["elo_home"].where(team["home"], team["elo_away"])
    team["team_elo_expected"] = team["elo_expected_home"].where(
        team["home"], 1 - team["elo_expected_home"]
    )
    return team[
        [
            "match_id",
            "team_id",
            "team_elo",
            "team_elo_expected",
            "team_goals_for_recent",
            "team_goals_against_recent",
        ]
    ]


def build_features(
    snapshots: pd.DataFrame, matches: pd.DataFrame, team_elo: pd.DataFrame
) -> pd.DataFrame:
    context = team_context(matches, team_elo)
    opponent = context.drop(columns="team_elo_expected").rename(
        columns={
            "team_id": "opponent_id",
            "team_elo": "opponent_elo",
            "team_goals_for_recent": "opponent_goals_for_recent",
            "team_goals_against_recent": "opponent_goals_against_recent",
        }
    )
    table = snapshots.merge(context, on=["match_id", "team_id"], how="left")
    table = table.merge(opponent, on=["match_id", "opponent_id"], how="left")
    table["elo_diff"] = table["team_elo"] - table["opponent_elo"]
    table["home"] = table["home"].astype(int)
    table["new_season"] = (table["round"] <= NEW_SEASON_ROUNDS).astype(int)

    columns = ID_COLUMNS + feature_columns(table) + AUXILIARY_COLUMNS + OUTCOMES
    return table[columns].sort_values(
        ["kickoff_utc", "match_id", "team_id", "player_key"], ignore_index=True
    )


def summary(table: pd.DataFrame) -> dict:
    features = feature_columns(table)
    missing = table[features].isna().mean()
    return {
        "rows": len(table),
        "features": len(features),
        "feature_names": features,
        "most_missing": {
            name: round(float(share), 4) for name, share in missing.nlargest(5).items()
        },
    }


@app.command()
def main(
    input_dir: Path = INTERIM_DATA_DIR,
    output_dir: Path = PROCESSED_DATA_DIR,
    report_path: Path = REPORTS_DIR / "features.json",
) -> None:
    snapshots = pd.read_parquet(input_dir / "player_snapshots.parquet")
    matches = pd.read_parquet(input_dir / "matches.parquet")
    team_elo = pd.read_parquet(input_dir / "team_elo.parquet")

    table = build_features(snapshots, matches, team_elo)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_parquet(output_dir / "features.parquet", index=False)

    report = summary(table)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.success(f"{report['rows']} rows with {report['features']} features")


if __name__ == "__main__":
    app()
