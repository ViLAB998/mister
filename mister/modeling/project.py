import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer

from mister.config import (
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJ_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
)
from mister.dataset import NEXT_ROUND_FILE, SEASON_FILE
from mister.domain.scoring import ScoreEngine
from mister.elo import expected
from mister.elo import load_params as load_elo_params
from mister.features import NEW_SEASON_ROUNDS
from mister.modeling.evaluate import setup_mlflow
from mister.modeling.predict import fixture_rows, load_champions, predict, upcoming_features
from mister.modeling.score import load_rules, score
from mister.snapshot import load_params as load_snapshot_params

app = typer.Typer()

TEAM_FORM = ["team_goals_for_recent", "team_goals_against_recent"]
OPPONENT_FORM = ["opponent_goals_for_recent", "opponent_goals_against_recent"]
MATCH_COLUMNS = [
    "match_id",
    "round",
    "kickoff_utc",
    "opponent_id",
    "opponent",
    "home",
    "new_season",
    "team_elo",
    "team_elo_expected",
    "opponent_elo",
    "elo_diff",
    *TEAM_FORM,
    *OPPONENT_FORM,
]
TOTALS = {
    "p_played": "exp_appearances",
    "exp_goals": "exp_goals",
    "exp_assists": "exp_assists",
    "p_yellow_card": "exp_yellow_cards",
    "p_sent_off": "exp_red_cards",
    "conceded_when_played": "exp_goals_conceded",
    "clean_sheet_when_played": "exp_clean_sheets",
    "exp_points": "exp_points",
}
PROJECTION_COLUMNS = [
    "season",
    "from_round",
    "player_key",
    "player_name",
    "team_id",
    "team",
    "role",
    "matches",
    *TOTALS.values(),
]


def team_games(remaining: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "match_id": remaining["match_id"],
                    "round": remaining["round"],
                    "kickoff_utc": remaining["kickoff_utc"],
                    "team_id": remaining[f"{side}_team_id"],
                    "opponent_id": remaining[f"{other}_team_id"],
                    "opponent": remaining[f"{other}_team"],
                    "home": int(side == "home"),
                }
            )
            for side, other in (("home", "away"), ("away", "home"))
        ],
        ignore_index=True,
    )


def match_features(
    remaining: pd.DataFrame, table: pd.DataFrame, ratings: pd.Series, home_advantage: float
) -> pd.DataFrame:
    games = team_games(remaining)
    games["new_season"] = (games["round"] <= NEW_SEASON_ROUNDS).astype(int)
    games["team_elo"] = games["team_id"].map(ratings)
    games["opponent_elo"] = games["opponent_id"].map(ratings)
    at_home = games["home"] == 1
    home_elo = games["team_elo"].where(at_home, games["opponent_elo"])
    away_elo = games["opponent_elo"].where(at_home, games["team_elo"])
    home_expected = (home_elo + home_advantage - away_elo).map(expected)
    games["team_elo_expected"] = home_expected.where(at_home, 1 - home_expected)
    games["elo_diff"] = games["team_elo"] - games["opponent_elo"]

    form = table.groupby("team_id")[TEAM_FORM].first()
    games = games.merge(form, left_on="team_id", right_index=True, how="left")
    opponent_form = form.set_axis(OPPONENT_FORM, axis=1)
    return games.merge(opponent_form, left_on="opponent_id", right_index=True, how="left")


def season_rows(table: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    players = table.drop(columns=MATCH_COLUMNS)
    rows = players.merge(games, on="team_id")
    return rows[table.columns].sort_values(
        ["kickoff_utc", "match_id", "team_id", "player_key"], ignore_index=True
    )


def totals(scores: pd.DataFrame, from_round: int) -> pd.DataFrame:
    scores = scores.assign(
        conceded_when_played=scores["p_played"] * scores["exp_goals_conceded"],
        clean_sheet_when_played=scores["p_played"] * np.exp(-scores["exp_goals_conceded"]),
    )
    projection = (
        scores.groupby("player_key")
        .agg(
            season=("season", "first"),
            player_name=("player_name", "first"),
            team_id=("team_id", "first"),
            team=("team", "first"),
            role=("role", "first"),
            matches=("match_id", "nunique"),
            **{name: (column, "sum") for column, name in TOTALS.items()},
        )
        .reset_index()
    )
    appearances = projection["exp_appearances"].where(projection["exp_appearances"] > 0)
    projection["exp_goals_conceded"] = (projection["exp_goals_conceded"] / appearances).fillna(0)
    projection["from_round"] = from_round
    projection["role"] = projection["role"].astype(object).where(projection["role"].notna(), None)
    return projection[PROJECTION_COLUMNS].sort_values(
        "exp_points", ascending=False, ignore_index=True
    )


def project(
    next_round: pd.DataFrame,
    season: pd.DataFrame,
    interim: dict[str, pd.DataFrame],
    roles: pd.DataFrame,
    champions: dict[str, tuple[object, str]],
    params_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    home_advantage = load_elo_params(params_path).home_advantage
    table = upcoming_features(
        next_round,
        interim["matches"],
        interim["appearances"],
        interim["team_elo"],
        interim["team_ratings"],
        load_snapshot_params(params_path),
        home_advantage,
    )
    remaining = season[~season["match_id"].isin(interim["matches"]["match_id"])]
    ratings = interim["team_ratings"].set_index("team_id")["rating"]
    rows = season_rows(table, match_features(remaining, table, ratings, home_advantage))
    scores = score(predict(rows, champions), roles, ScoreEngine(load_rules(params_path)))
    return scores, totals(scores, int(next_round["round"].min()))


def summary(projection: pd.DataFrame, scores: pd.DataFrame) -> dict:
    regular = projection["exp_appearances"] >= projection["matches"] * 0.8
    return {
        "season": int(projection["season"].iloc[0]),
        "from_round": int(projection["from_round"].iloc[0]),
        "last_round": int(scores["round"].max()),
        "matches": int(scores["match_id"].nunique()),
        "players": len(projection),
        "rows": len(scores),
        "max_exp_points": round(float(projection["exp_points"].max()), 2),
        "mean_exp_points_regulars": round(float(projection.loc[regular, "exp_points"].mean()), 2),
        "mean_matches": round(float(projection["matches"].mean()), 2),
    }


@app.command()
def main(
    fixtures_dir: Path = RAW_DATA_DIR / "fixtures",
    input_dir: Path = INTERIM_DATA_DIR,
    roles_path: Path = PROCESSED_DATA_DIR / "roles.parquet",
    params_path: Path = PROJ_ROOT / "params.yaml",
    output_path: Path = PROCESSED_DATA_DIR / "projection.parquet",
    report_path: Path = REPORTS_DIR / "projection.json",
) -> None:
    def fixtures(name: str) -> pd.DataFrame:
        payload = json.loads((fixtures_dir / name).read_text(encoding="utf-8"))
        return fixture_rows(payload["fixtures"])

    interim = {
        name: pd.read_parquet(input_dir / f"{name}.parquet")
        for name in ("matches", "appearances", "team_elo", "team_ratings")
    }
    setup_mlflow(experiment="training")
    scores, projection = project(
        fixtures(NEXT_ROUND_FILE),
        fixtures(SEASON_FILE),
        interim,
        pd.read_parquet(roles_path),
        load_champions(),
        params_path,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    projection.to_parquet(output_path, index=False)
    report = summary(projection, scores)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.success(
        f"Rounds {report['from_round']}-{report['last_round']}: {report['players']} players, "
        f"{report['matches']} matches, {report['mean_exp_points_regulars']} expected points "
        "for regular starters"
    )


if __name__ == "__main__":
    app()
