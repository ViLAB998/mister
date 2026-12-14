from dataclasses import dataclass
import json
from pathlib import Path
from statistics import fmean

from loguru import logger
import pandas as pd
import typer
import yaml

from mister.config import INTERIM_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.domain.teams import canonical

app = typer.Typer()


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    home_advantage: float = 60.0
    initial: float = 1500.0
    season_regression: float = 0.2


def expected(rating_diff: float) -> float:
    """Expected score of the side that is ``rating_diff`` points stronger."""
    return 1.0 / (1.0 + 10.0 ** (-rating_diff / 400.0))


def goal_multiplier(goal_difference: int) -> float:
    """Bigger wins move the ratings more (World Football Elo rule)."""
    margin = abs(goal_difference)
    if margin <= 1:
        return 1.0
    if margin == 2:
        return 1.5
    return (11.0 + margin) / 8.0


def result(home_goals: int, away_goals: int) -> float:
    return 1.0 if home_goals > away_goals else 0.5 if home_goals == away_goals else 0.0


# ---------------------------------------------------------------- inputs


def team_names(matches: pd.DataFrame) -> dict[str, str]:
    """Canonical name of every GOAL API team id; one id per name and one name per id."""
    sides = [
        matches[[f"{side}_team_id", f"{side}_team"]].set_axis(["team_id", "name"], axis=1)
        for side in ("home", "away")
    ]
    teams = pd.concat(sides).drop_duplicates()
    teams["team"] = teams["name"].map(canonical)
    teams = teams[["team_id", "team"]].drop_duplicates()
    for column, other in (("team_id", "team"), ("team", "team_id")):
        clashes = teams.groupby(column)[other].nunique().loc[lambda s: s > 1]
        if not clashes.empty:
            raise ValueError(f"Ambiguous {column} -> {other}: {sorted(clashes.index)}")
    return dict(zip(teams["team_id"], teams["team"], strict=True))


def games(matches: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """All league matches in time order: DataHub before the GOAL API window, then GOAL API."""
    names = team_names(matches)
    goal_api = pd.DataFrame(
        {
            "match_id": matches["match_id"],
            "season": matches["season"],
            "kickoff_utc": pd.to_datetime(matches["kickoff_utc"], utc=True),
            "home_team_id": matches["home_team_id"],
            "away_team_id": matches["away_team_id"],
            "home": matches["home_team_id"].map(names),
            "away": matches["away_team_id"].map(names),
            "home_goals": matches["home_goals"].astype(int),
            "away_goals": matches["away_goals"].astype(int),
        }
    )
    first_season = goal_api["season"].min()
    old = history[history["season"] < first_season]
    warm_up = pd.DataFrame(
        {
            "match_id": None,
            "season": old["season"],
            "kickoff_utc": pd.to_datetime(old["date"]).dt.tz_localize("UTC"),
            "home_team_id": None,
            "away_team_id": None,
            "home": old["home_team"].map(canonical),
            "away": old["away_team"].map(canonical),
            "home_goals": old["home_goals"].astype(int),
            "away_goals": old["away_goals"].astype(int),
        }
    )
    frames = [frame for frame in (warm_up, goal_api) if not frame.empty]
    return pd.concat(frames, ignore_index=True).sort_values(
        ["season", "kickoff_utc", "home"], kind="stable", ignore_index=True
    )


# ---------------------------------------------------------------- ratings


def run_elo(games: pd.DataFrame, params: EloParams) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pre-match ratings for every game and the ratings after the last one.

    At each new season ratings move towards the league mean by ``season_regression``; teams
    that were not in the league the season before start from the mean rating of the teams that
    left it (the relegated ones), or from ``initial`` in the first season.
    """
    ratings: dict[str, float] = {}
    previous: set[str] = set()
    rows = []
    for _, season in games.groupby("season", sort=True):
        teams = set(season["home"]) | set(season["away"])
        newcomer_rating = params.initial
        if previous:
            mean = fmean(ratings[t] for t in previous)
            for team in previous:
                ratings[team] = mean + (ratings[team] - mean) * (1 - params.season_regression)
            relegated = previous - teams
            if relegated:
                newcomer_rating = fmean(ratings[t] for t in relegated)
        for team in teams - previous:
            ratings[team] = newcomer_rating

        for game in season.itertuples(index=False):
            home, away = ratings[game.home], ratings[game.away]
            exp_home = expected(home + params.home_advantage - away)
            score = result(game.home_goals, game.away_goals)
            rows.append(
                {
                    **game._asdict(),
                    "elo_home": home,
                    "elo_away": away,
                    "elo_expected_home": exp_home,
                    "result_home": score,
                }
            )
            delta = (
                params.k * goal_multiplier(game.home_goals - game.away_goals) * (score - exp_home)
            )
            ratings[game.home] = home + delta
            ratings[game.away] = away - delta
        previous = teams
    return pd.DataFrame(rows), ratings


def evaluate(rated: pd.DataFrame) -> dict[str, float]:
    """Brier score of the expected home score on the GOAL API matches, vs a constant forecast."""
    warm_up = rated[rated["match_id"].isna()]
    scored = rated[rated["match_id"].notna()]
    constant = warm_up["result_home"].mean() if not warm_up.empty else 0.5
    brier = ((scored["result_home"] - scored["elo_expected_home"]) ** 2).mean()
    baseline = ((scored["result_home"] - constant) ** 2).mean()
    return {
        "matches": len(scored),
        "brier": round(float(brier), 5),
        "brier_constant": round(float(baseline), 5),
        "brier_skill": round(float(1 - brier / baseline), 5),
    }


def load_params(path: Path) -> EloParams:
    if not path.exists():
        return EloParams()
    values = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("elo", {})
    return EloParams(**values)


@app.command()
def main(
    input_dir: Path = INTERIM_DATA_DIR,
    output_dir: Path = INTERIM_DATA_DIR,
    params_path: Path = PROJ_ROOT / "params.yaml",
    report_path: Path = REPORTS_DIR / "elo.json",
) -> None:
    params = load_params(params_path)
    matches = pd.read_parquet(input_dir / "matches.parquet")
    history = pd.read_parquet(input_dir / "results_history.parquet")

    rated, final = run_elo(games(matches, history), params)
    goal_api = rated[rated["match_id"].notna()]
    team_elo = goal_api[
        [
            "match_id",
            "season",
            "kickoff_utc",
            "home_team_id",
            "away_team_id",
            "elo_home",
            "elo_away",
            "elo_expected_home",
        ]
    ].reset_index(drop=True)

    names = team_names(matches)
    latest = goal_api[goal_api["season"] == goal_api["season"].max()]
    current = sorted(set(latest["home_team_id"]) | set(latest["away_team_id"]))
    team_ratings = pd.DataFrame(
        {
            "team_id": current,
            "team": [names[t] for t in current],
            "rating": [final[names[t]] for t in current],
            "as_of": latest["kickoff_utc"].max(),
        }
    ).sort_values("rating", ascending=False, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    team_elo.to_parquet(output_dir / "team_elo.parquet", index=False)
    team_ratings.to_parquet(output_dir / "team_ratings.parquet", index=False)

    metrics = evaluate(rated)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.success(
        f"Elo for {len(team_elo)} matches · Brier {metrics['brier']} "
        f"vs {metrics['brier_constant']} (constant)"
    )


if __name__ == "__main__":
    app()
