import json
from pathlib import Path

from loguru import logger
import pandas as pd
import typer
import yaml

from mister.config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, PROJ_ROOT, REPORTS_DIR
from mister.domain.roles import role
from mister.domain.scoring import Role

app = typer.Typer()

DEFAULT_SEASONS = 2
ROLE_COLUMNS = ["player_key", "role", "starts", "share"]


def slot_roles(slots: pd.DataFrame) -> pd.Series:
    roles = [
        role(None if pd.isna(slot) else int(slot), None if pd.isna(system) else system)
        for slot, system in zip(slots["slot"], slots["system"], strict=True)
    ]
    return pd.Series([r.value if r else None for r in roles], index=slots.index, dtype=object)


def recent_starts(slots: pd.DataFrame, seasons: int) -> pd.DataFrame:
    recent = slots[slots["season"] > slots["season"].max() - seasons]
    return recent.assign(role=slot_roles(recent))


def player_roles(starts: pd.DataFrame) -> pd.DataFrame:
    known = starts.dropna(subset=["role"])
    counts = (
        known.groupby(["player_key", "role"])
        .agg(starts=("match_id", "size"), last_start=("kickoff_utc", "max"))
        .reset_index()
        .sort_values(["player_key", "starts", "last_start"], ascending=[True, False, False])
        .drop_duplicates("player_key")
    )
    totals = known.groupby("player_key").size()
    counts["share"] = (counts["starts"] / counts["player_key"].map(totals)).round(3)
    return counts[ROLE_COLUMNS].reset_index(drop=True)


def summary(roles: pd.DataFrame, starts: pd.DataFrame) -> dict:
    return {
        "seasons": sorted(int(season) for season in starts["season"].unique()),
        "starts": len(starts),
        "starts_without_role": int(starts["role"].isna().sum()),
        "players": len(roles),
        "by_role": {r.value: int((roles["role"] == r.value).sum()) for r in Role},
        "mean_share": round(float(roles["share"].mean()), 3),
    }


def load_seasons(path: Path) -> int:
    if not path.exists():
        return DEFAULT_SEASONS
    values = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("roles", {})
    return int(values.get("seasons", DEFAULT_SEASONS))


@app.command()
def main(
    input_path: Path = INTERIM_DATA_DIR / "lineup_slots.parquet",
    params_path: Path = PROJ_ROOT / "params.yaml",
    output_path: Path = PROCESSED_DATA_DIR / "roles.parquet",
    report_path: Path = REPORTS_DIR / "roles.json",
) -> None:
    starts = recent_starts(pd.read_parquet(input_path), load_seasons(params_path))
    roles = player_roles(starts)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    roles.to_parquet(output_path, index=False)
    report = summary(roles, starts)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    logger.success(f"Roles for {report['players']} players: {report['by_role']}")


if __name__ == "__main__":
    app()
