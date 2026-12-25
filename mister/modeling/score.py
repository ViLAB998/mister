from dataclasses import fields
import json
from pathlib import Path

from loguru import logger
import pandas as pd
import typer
import yaml

from mister.config import PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.domain.scoring import Forecast, Role, ScoreEngine, ScoringRules

app = typer.Typer()

FORECAST_COLUMNS = [field.name for field in fields(Forecast)]


def goals_conceded(predictions: pd.DataFrame) -> pd.Series:
    scored = predictions.groupby(["match_id", "team_id"])["exp_goals"].sum()
    keys = pd.MultiIndex.from_frame(predictions[["match_id", "opponent_id"]])
    return pd.Series(scored.reindex(keys).fillna(0).to_numpy(), index=predictions.index)


def score(predictions: pd.DataFrame, roles: pd.DataFrame, engine: ScoreEngine) -> pd.DataFrame:
    scores = predictions.assign(exp_goals_conceded=goals_conceded(predictions)).merge(
        roles[["player_key", "role"]], on="player_key", how="left"
    )
    scores["role"] = scores["role"].astype(object).where(scores["role"].notna(), None)
    forecasts = [
        Forecast(**row._asdict()) for row in scores[FORECAST_COLUMNS].itertuples(index=False)
    ]
    scores["exp_points"] = [
        engine.expected_points(forecast, Role(role) if role else None)
        for forecast, role in zip(forecasts, scores["role"], strict=True)
    ]
    return scores.sort_values("exp_points", ascending=False, ignore_index=True)


def summary(scores: pd.DataFrame, rules: ScoringRules) -> dict:
    per_team = scores.groupby(["match_id", "team_id"])["exp_goals_conceded"].first()
    return {
        "round": int(scores["round"].iloc[0]),
        "players": len(scores),
        "rules": {field.name: getattr(rules, field.name) for field in fields(rules)},
        "mean_exp_points": round(float(scores["exp_points"].mean()), 3),
        "mean_exp_points_likely_starters": round(
            float(scores.loc[scores["p_played"] >= 0.8, "exp_points"].mean()), 3
        ),
        "max_exp_points": round(float(scores["exp_points"].max()), 3),
        "mean_exp_goals_conceded": round(float(per_team.mean()), 3),
        "roles": {
            **{role.value: int((scores["role"] == role.value).sum()) for role in Role},
            "unknown": int(scores["role"].isna().sum()),
        },
    }


def load_rules(path: Path) -> ScoringRules:
    if not path.exists():
        return ScoringRules()
    values = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("scoring", {})
    return ScoringRules(**values)


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "predictions.parquet",
    roles_path: Path = PROCESSED_DATA_DIR / "roles.parquet",
    params_path: Path = PROJ_ROOT / "params.yaml",
    output_path: Path = PROCESSED_DATA_DIR / "scores.parquet",
    report_path: Path = REPORTS_DIR / "scores.json",
) -> None:
    rules = load_rules(params_path)
    scores = score(pd.read_parquet(input_path), pd.read_parquet(roles_path), ScoreEngine(rules))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    scores.to_parquet(output_path, index=False)
    report = summary(scores, rules)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.success(
        f"Round {report['round']}: {report['players']} players, "
        f"{report['mean_exp_points_likely_starters']} expected points for likely starters"
    )


if __name__ == "__main__":
    app()
