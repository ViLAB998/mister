import json
from pathlib import Path

from loguru import logger
import mlflow
from mlflow import MlflowClient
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
from mister.dataset import NEXT_ROUND_FILE
from mister.elo import expected
from mister.elo import load_params as load_elo_params
from mister.features import build_features
from mister.modeling.evaluate import MODELS, setup_mlflow
from mister.modeling.train import CHAMPION, registered_name
from mister.snapshot import SnapshotParams, build_snapshots
from mister.snapshot import load_params as load_snapshot_params

app = typer.Typer()

PREDICTIONS = {
    "played": "p_played",
    "goals": "exp_goals",
    "assists": "exp_assists",
    "yellow_card": "p_yellow_card",
    "sent_off": "p_sent_off",
}
KEY_COLUMNS = [
    "match_id",
    "season",
    "round",
    "kickoff_utc",
    "team_id",
    "team",
    "opponent_id",
    "opponent",
    "home",
    "player_key",
    "player_name",
]


class StaleFixturesError(RuntimeError):
    pass


def fixture_rows(fixtures: list[dict]) -> pd.DataFrame:
    rows = pd.DataFrame(
        [
            {
                "match_id": fixture["id"],
                "season": int(str(fixture["leagueYear"])[:4]),
                "round": int(fixture["matchRound"]),
                "kickoff_utc": fixture["kickoffUtc"],
                "home_team_id": fixture["homeTeamId"],
                "home_team": fixture["homeTeamName"],
                "away_team_id": fixture["awayTeamId"],
                "away_team": fixture["awayTeamName"],
            }
            for fixture in fixtures
        ]
    )
    rows["kickoff_utc"] = pd.to_datetime(rows["kickoff_utc"], utc=True)
    return rows


def upcoming_elo(
    upcoming: pd.DataFrame, team_ratings: pd.DataFrame, home_advantage: float
) -> pd.DataFrame:
    rating = team_ratings.set_index("team_id")["rating"]
    home = upcoming["home_team_id"].map(rating)
    away = upcoming["away_team_id"].map(rating)
    return pd.DataFrame(
        {
            "match_id": upcoming["match_id"],
            "season": upcoming["season"],
            "kickoff_utc": upcoming["kickoff_utc"],
            "home_team_id": upcoming["home_team_id"],
            "away_team_id": upcoming["away_team_id"],
            "elo_home": home,
            "elo_away": away,
            "elo_expected_home": (home + home_advantage - away).map(expected),
        }
    )


def upcoming_features(
    upcoming: pd.DataFrame,
    matches: pd.DataFrame,
    appearances: pd.DataFrame,
    team_elo: pd.DataFrame,
    team_ratings: pd.DataFrame,
    snapshot_params: SnapshotParams,
    home_advantage: float,
) -> pd.DataFrame:
    upcoming = upcoming[~upcoming["match_id"].isin(matches["match_id"])]
    if upcoming.empty:
        raise StaleFixturesError(
            "Every fixture is already played: run `python -m mister.dataset fixtures` again"
        )
    future = upcoming.assign(home_goals=np.nan, away_goals=np.nan)
    every_match = pd.concat([matches, future], ignore_index=True)
    every_elo = pd.concat(
        [team_elo, upcoming_elo(upcoming, team_ratings, home_advantage)], ignore_index=True
    )

    snapshots = build_snapshots(every_match, appearances, snapshot_params)
    snapshots = snapshots[snapshots["match_id"].isin(upcoming["match_id"])]
    table = build_features(snapshots, every_match, every_elo)

    names = pd.concat(
        [
            every_match[[f"{side}_team_id", f"{side}_team"]].set_axis(["id", "name"], axis=1)
            for side in ("home", "away")
        ]
    ).drop_duplicates("id", keep="last")
    names = names.set_index("id")["name"]
    return table.assign(team=table["team_id"].map(names), opponent=table["opponent_id"].map(names))


def load_champions() -> dict[str, tuple[object, str]]:
    client = MlflowClient()
    champions = {}
    for target in MODELS:
        name = registered_name(target)
        version = client.get_model_version_by_alias(name, CHAMPION)
        model = mlflow.pyfunc.load_model(f"models:/{name}@{CHAMPION}")
        champions[target] = (model, str(version.version))
    return champions


def predict(table: pd.DataFrame, champions: dict[str, tuple[object, str]]) -> pd.DataFrame:
    predictions = table[KEY_COLUMNS].copy()
    predictions["home"] = predictions["home"].astype(bool)
    for target, (model, _) in champions.items():
        predictions[PREDICTIONS[target]] = np.asarray(model.predict(table), dtype=float)
    return predictions.sort_values(
        ["kickoff_utc", "match_id", "team_id", "p_played"],
        ascending=[True, True, True, False],
        ignore_index=True,
    )


def summary(predictions: pd.DataFrame, champions: dict[str, tuple[object, str]]) -> dict:
    columns = list(PREDICTIONS.values())
    return {
        "season": int(predictions["season"].iloc[0]),
        "round": int(predictions["round"].iloc[0]),
        "matches": int(predictions["match_id"].nunique()),
        "players": len(predictions),
        "champion_versions": {target: version for target, (_, version) in champions.items()},
        "mean": {column: round(float(predictions[column].mean()), 4) for column in columns},
        "expected_goals_per_match": round(
            float(predictions["exp_goals"].sum() / predictions["match_id"].nunique()), 3
        ),
    }


@app.command()
def main(
    fixtures_path: Path = RAW_DATA_DIR / "fixtures" / NEXT_ROUND_FILE,
    input_dir: Path = INTERIM_DATA_DIR,
    params_path: Path = PROJ_ROOT / "params.yaml",
    output_path: Path = PROCESSED_DATA_DIR / "predictions.parquet",
    report_path: Path = REPORTS_DIR / "predictions.json",
) -> None:
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))["fixtures"]
    table = upcoming_features(
        fixture_rows(fixtures),
        pd.read_parquet(input_dir / "matches.parquet"),
        pd.read_parquet(input_dir / "appearances.parquet"),
        pd.read_parquet(input_dir / "team_elo.parquet"),
        pd.read_parquet(input_dir / "team_ratings.parquet"),
        load_snapshot_params(params_path),
        load_elo_params(params_path).home_advantage,
    )
    setup_mlflow(experiment="training")
    champions = load_champions()
    predictions = predict(table, champions)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_path, index=False)
    report = summary(predictions, champions)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.success(
        f"Round {report['round']}: {report['players']} players in {report['matches']} matches, "
        f"{report['expected_goals_per_match']} expected goals per match"
    )


if __name__ == "__main__":
    app()
