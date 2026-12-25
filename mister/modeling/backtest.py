from dataclasses import asdict
import json
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
import typer

from mister.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.domain.checks import check_metrics
from mister.domain.scoring import Forecast, Outcome, Role, ScoreEngine
from mister.modeling.evaluate import MODELS, EvaluationParams, load_params
from mister.modeling.predict import PREDICTIONS
from mister.modeling.score import goals_conceded, load_rules
from mister.modeling.train import (
    RegistryParams,
    choose_model,
    load_registry_params,
    model_class,
)

app = typer.Typer()

KEY_COLUMNS = [
    "season",
    "round",
    "match_id",
    "kickoff_utc",
    "team_id",
    "opponent_id",
    "player_key",
    "player_name",
]
BASELINE = {
    "p_played": "played_last5",
    "exp_goals": "goals_last5",
    "exp_assists": "assists_last5",
    "p_yellow_card": "yellow_card_last5",
}
OUTCOME_COLUMNS = ["played", "goals", "assists", "yellow_card", "sent_off", "goals_conceded"]


def conceded(matches: pd.DataFrame) -> pd.DataFrame:
    return pd.concat(
        [
            matches[["match_id", f"{side}_team_id", f"{side}_team", f"{other}_goals"]].set_axis(
                ["match_id", "team_id", "team", "goals_conceded"], axis=1
            )
            for side, other in (("home", "away"), ("away", "home"))
        ],
        ignore_index=True,
    )


def expected(frame: pd.DataFrame, engine: ScoreEngine) -> list[float]:
    return [
        engine.expected_points(
            Forecast(
                p_played=float(row.p_played),
                exp_goals=float(row.exp_goals),
                exp_assists=float(row.exp_assists),
                p_yellow_card=float(row.p_yellow_card),
                p_sent_off=float(row.p_sent_off),
                exp_goals_conceded=float(row.exp_goals_conceded),
            ),
            Role(row.role) if isinstance(row.role, str) else None,
        )
        for row in frame.itertuples(index=False)
    ]


def baseline(frame: pd.DataFrame) -> pd.DataFrame:
    values = frame[["match_id", "team_id", "opponent_id", "role"]].copy()
    for name, column in BASELINE.items():
        values[name] = frame[column].fillna(0).astype(float)
    values["p_sent_off"] = 0.0
    values["exp_goals_conceded"] = goals_conceded(values)
    return values


def actual_points(frame: pd.DataFrame, engine: ScoreEngine) -> list[float]:
    return [
        engine.points(
            Outcome(
                played=bool(row.played),
                goals=int(row.goals),
                assists=int(row.assists),
                yellow_card=bool(row.yellow_card),
                sent_off=bool(row.sent_off),
                goals_conceded=int(row.goals_conceded),
            ),
            Role(row.role) if isinstance(row.role, str) else None,
        )
        for row in frame.itertuples(index=False)
    ]


def predict_round(
    table: pd.DataFrame, season: int, round_: int, chosen: dict[str, str], params: EvaluationParams
) -> pd.DataFrame:
    earlier = (table["season"] < season) | (
        (table["season"] == season) & (table["round"] < round_)
    )
    train, test = table[earlier], table[(table["season"] == season) & (table["round"] == round_)]
    predictions = test.copy()
    for target, name in chosen.items():
        model = model_class(target, name)(params).fit(train, target)
        predictions[PREDICTIONS[target]] = np.asarray(model.predict(test), dtype=float)
    return predictions


def backtest(
    table: pd.DataFrame,
    matches: pd.DataFrame,
    roles: pd.DataFrame,
    evaluation: dict,
    params: EvaluationParams,
    registry: RegistryParams,
    engine: ScoreEngine,
) -> pd.DataFrame:
    chosen = {
        target: choose_model(target, evaluation[target], registry.skill_tolerance)
        for target in MODELS
    }
    season = int(table["season"].max())
    rounds = sorted(int(r) for r in table.loc[table["season"] == season, "round"].unique())
    checked = []
    for round_ in rounds:
        predicted = predict_round(table, season, round_, chosen, params)
        checked.append(predicted)
        logger.info(f"Round {round_}: {len(predicted)} players predicted")
    frame = pd.concat(checked, ignore_index=True)

    teams = conceded(matches)
    names = teams.drop_duplicates("team_id", keep="last").set_index("team_id")["team"]
    frame = frame.merge(
        teams[["match_id", "team_id", "goals_conceded"]], on=["match_id", "team_id"]
    )
    frame = frame.merge(roles[["player_key", "role"]], on="player_key", how="left")
    frame["role"] = frame["role"].astype(object).where(frame["role"].notna(), None)
    frame["team"] = frame["team_id"].map(names)
    frame["opponent"] = frame["opponent_id"].map(names)

    frame["exp_goals_conceded"] = goals_conceded(frame)
    columns = [*KEY_COLUMNS, "team", "opponent", "role", *PREDICTIONS.values()]
    scored = frame[[*columns, "exp_goals_conceded", *OUTCOME_COLUMNS]].copy()
    scored["exp_points"] = expected(scored, engine)
    scored["baseline_points"] = expected(baseline(frame), engine)
    scored["points"] = actual_points(scored, engine)
    for column in ("played", "yellow_card", "sent_off"):
        scored[column] = scored[column].astype(bool)
    for column in ("goals", "assists", "goals_conceded"):
        scored[column] = scored[column].astype(int)
    return scored.sort_values(["round", "match_id", "team_id", "player_key"], ignore_index=True)


def metrics(rows: pd.DataFrame) -> dict:
    values = check_metrics(
        rows["p_played"].tolist(),
        rows["played"].tolist(),
        rows["exp_goals"].tolist(),
        rows["goals"].tolist(),
        rows["exp_points"].tolist(),
        rows["baseline_points"].tolist(),
        rows["points"].tolist(),
    )
    return json.loads(json.dumps(asdict(values)), parse_float=lambda value: round(float(value), 4))


def summary(scored: pd.DataFrame) -> dict:
    rounds = {str(r): metrics(rows) for r, rows in scored.groupby("round")}
    keys = ["played_accuracy", "played_brier", "average_points", "best_points"]
    mean = {key: round(float(np.mean([r[key] for r in rounds.values()])), 4) for key in keys}
    for side in ("model", "baseline"):
        mean[side] = {
            key: round(float(np.mean([r[side][key] for r in rounds.values()])), 4)
            for key in ("error", "rank_correlation", "top_points")
        }
    return {
        "season": int(scored["season"].iloc[0]),
        "rounds": len(rounds),
        "players": len(scored),
        "mean": mean,
        "by_round": rounds,
    }


@app.command()
def main(
    input_path: Path = PROCESSED_DATA_DIR / "features.parquet",
    interim_dir: Path = INTERIM_DATA_DIR,
    roles_path: Path = PROCESSED_DATA_DIR / "roles.parquet",
    evaluation_path: Path = REPORTS_DIR / "evaluation.json",
    params_path: Path = PROJ_ROOT / "params.yaml",
    output_path: Path = PROCESSED_DATA_DIR / "backtest.parquet",
    report_path: Path = REPORTS_DIR / "backtest.json",
) -> None:
    scored = backtest(
        pd.read_parquet(input_path),
        pd.read_parquet(interim_dir / "matches.parquet"),
        pd.read_parquet(roles_path),
        json.loads(evaluation_path.read_text(encoding="utf-8")),
        load_params(params_path),
        load_registry_params(params_path),
        ScoreEngine(load_rules(params_path)),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)
    report = summary(scored)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    mean = report["mean"]
    logger.success(
        f"{report['rounds']} rounds of {report['season']}: rank correlation "
        f"{mean['model']['rank_correlation']:.3f} (recent form "
        f"{mean['baseline']['rank_correlation']:.3f}), top 10 "
        f"{mean['model']['top_points']:.2f} points (recent form "
        f"{mean['baseline']['top_points']:.2f}, best {mean['best_points']:.2f})"
    )


if __name__ == "__main__":
    app()
