from dataclasses import dataclass
import json
from pathlib import Path

import great_expectations as gx
from great_expectations.data_context.types.base import ProgressBarsConfig
from loguru import logger
import pandas as pd
import typer

from mister.clean import Match, Report, goal_count, load_rounds, minute, number, unique_goals
from mister.config import RAW_DATA_DIR, REPORTS_DIR
from mister.domain.roles import lines

app = typer.Typer()

MAX_GOALS = 15
MAX_ROUND = 38
MAX_MINUTE = 130
LINEUP_SIZE = 11
CARDS = ["yellow card", "red card"]
LINEUP_TYPES = ["starting_lineups", "substitutes", "coach"]


@dataclass(frozen=True)
class Check:
    table: str
    name: str
    expectation: gx.expectations.Expectation
    critical: bool = False


def season_start(league_year: pd.Series) -> pd.Series:
    return pd.to_numeric(league_year.astype(str).str[:4], errors="coerce")


def matches_table(raw: list[Match]) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "match_id": [match.get("id") for match in raw],
            "season": season_start(pd.Series([match.get("leagueYear") for match in raw])),
            "round": pd.to_numeric(
                pd.Series([match.get("matchRound") for match in raw]), errors="coerce"
            ),
            "status": [match.get("matchStatus") for match in raw],
            "kickoff": pd.to_datetime(
                pd.Series([match.get("kickoffUtc") for match in raw]), utc=True, errors="coerce"
            ),
            "home_team_id": [match.get("homeTeamId") for match in raw],
            "away_team_id": [match.get("awayTeamId") for match in raw],
            "home_goals": pd.to_numeric(
                pd.Series([match.get("homeTeamFtScore") for match in raw]), errors="coerce"
            ),
            "away_goals": pd.to_numeric(
                pd.Series([match.get("awayTeamFtScore") for match in raw]), errors="coerce"
            ),
        }
    )
    season_begins = pd.to_datetime(
        table["season"].astype("Int64").astype(str) + "-07-01", utc=True, errors="coerce"
    )
    table["same_teams"] = table["home_team_id"] == table["away_team_id"]
    table["goals_match_score"] = [
        goal_count(unique_goals(match, Report())) == (home, away)
        for match, home, away in zip(
            raw, table["home_goals"].fillna(0), table["away_goals"].fillna(0), strict=True
        )
    ]
    table["kickoff_in_season"] = (table["kickoff"] >= season_begins) & (
        table["kickoff"] < season_begins + pd.DateOffset(years=1)
    )
    return table


def rounds_table(matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for season, played in matches.dropna(subset=["season", "round"]).groupby("season")["round"]:
        present = {int(number) for number in played}
        rows += [
            {"season": int(season), "round": number, "downloaded": number in present}
            for number in range(1, max(present) + 1)
        ]
    return pd.DataFrame(rows, columns=["season", "round", "downloaded"])


def lineups_table(raw: list[Match]) -> pd.DataFrame:
    rows = [
        {
            "match_id": match.get("id"),
            "side": entry.get("team"),
            "type": entry.get("type"),
            "slot": number(entry.get("lineupPosition")),
        }
        for match in raw
        for entry in match.get("lineups") or []
    ]
    return pd.DataFrame(rows, columns=["match_id", "side", "type", "slot"])


def starters_table(lineups: pd.DataFrame) -> pd.DataFrame:
    starters = lineups[lineups["type"] == "starting_lineups"]
    counts = starters.groupby(["match_id", "side"]).size().rename("starters")
    sides = lineups[lineups["side"].isin(["home", "away"])][["match_id", "side"]].drop_duplicates()
    table = sides.merge(counts.reset_index(), on=["match_id", "side"], how="left")
    return table.fillna({"starters": 0})


def formations_table(raw: list[Match], lineups: pd.DataFrame) -> pd.DataFrame:
    eleven = list(range(1, LINEUP_SIZE + 1))
    starters = lineups[lineups["type"] == "starting_lineups"]
    complete = (
        starters.groupby(["match_id", "side"])["slot"]
        .apply(lambda slots: sorted(int(slot) for slot in slots.dropna()) == eleven)
        .rename("slots_complete")
        .reset_index()
    )
    rows = [
        {
            "match_id": match.get("id"),
            "side": side,
            "system_readable": lines(match.get(f"{side}TeamSystem")) is not None,
        }
        for match in raw
        if match.get("lineups")
        for side in ("home", "away")
    ]
    table = pd.DataFrame(rows, columns=["match_id", "side", "system_readable"])
    table = table.merge(complete, on=["match_id", "side"], how="left")
    return table.fillna({"slots_complete": False}).astype({"slots_complete": bool})


def events_table(raw: list[Match]) -> pd.DataFrame:
    rows = []
    for match in raw:
        for kind, events in (
            ("goal", [e for e in match.get("events") or [] if e.get("type") == "GOAL"]),
            ("card", match.get("cards") or []),
            ("substitution", match.get("substitutions") or []),
        ):
            rows.extend(
                {
                    "match_id": match.get("id"),
                    "kind": kind,
                    "minute": minute(event.get("time")),
                    "card": event.get("card") if kind == "card" else None,
                }
                for event in events
            )
    return pd.DataFrame(rows, columns=["match_id", "kind", "minute", "card"])


def datahub_table(datahub_dir: Path) -> pd.DataFrame:
    frames = [
        pd.read_csv(path, encoding="utf-8", encoding_errors="replace").assign(file=path.name)
        for path in sorted(datahub_dir.glob("season-*.csv"))
    ]
    raw = pd.concat(frames, ignore_index=True).dropna(
        subset=["Date", "HomeTeam", "AwayTeam"], how="all"
    )
    return pd.DataFrame(
        {
            "file": raw["file"],
            "date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed", errors="coerce"),
            "home_team": raw["HomeTeam"],
            "away_team": raw["AwayTeam"],
            "home_goals": pd.to_numeric(raw["FTHG"], errors="coerce"),
            "away_goals": pd.to_numeric(raw["FTAG"], errors="coerce"),
        }
    )


def checks() -> list[Check]:
    e = gx.expectations
    return [
        Check("matches", "id_present", e.ExpectColumnValuesToNotBeNull(column="match_id"), True),
        Check(
            "rounds",
            "no_round_missing",
            e.ExpectColumnValuesToBeInSet(column="downloaded", value_set=[True]),
            True,
        ),
        Check(
            "matches", "season_readable", e.ExpectColumnValuesToNotBeNull(column="season"), True
        ),
        Check("matches", "round_readable", e.ExpectColumnValuesToNotBeNull(column="round"), True),
        Check(
            "matches", "kickoff_readable", e.ExpectColumnValuesToNotBeNull(column="kickoff"), True
        ),
        Check(
            "matches",
            "home_team_present",
            e.ExpectColumnValuesToNotBeNull(column="home_team_id"),
            True,
        ),
        Check(
            "matches",
            "away_team_present",
            e.ExpectColumnValuesToNotBeNull(column="away_team_id"),
            True,
        ),
        Check(
            "matches",
            "teams_differ",
            e.ExpectColumnValuesToBeInSet(column="same_teams", value_set=[False]),
            True,
        ),
        Check(
            "matches",
            "round_in_range",
            e.ExpectColumnValuesToBeBetween(column="round", min_value=1, max_value=MAX_ROUND),
            True,
        ),
        Check(
            "matches",
            "home_goals_in_range",
            e.ExpectColumnValuesToBeBetween(column="home_goals", min_value=0, max_value=MAX_GOALS),
            True,
        ),
        Check(
            "matches",
            "away_goals_in_range",
            e.ExpectColumnValuesToBeBetween(column="away_goals", min_value=0, max_value=MAX_GOALS),
            True,
        ),
        Check(
            "matches", "id_unique", e.ExpectColumnValuesToBeUnique(column="match_id", mostly=0.99)
        ),
        Check(
            "matches",
            "one_match_per_pair_and_season",
            e.ExpectCompoundColumnsToBeUnique(
                column_list=["season", "home_team_id", "away_team_id"], mostly=0.99
            ),
        ),
        Check(
            "matches",
            "goal_events_match_score",
            e.ExpectColumnValuesToBeInSet(
                column="goals_match_score", value_set=[True], mostly=0.99
            ),
        ),
        Check(
            "matches",
            "finished",
            e.ExpectColumnValuesToBeInSet(column="status", value_set=["FINISHED"], mostly=0.99),
        ),
        Check(
            "matches",
            "score_present",
            e.ExpectColumnValuesToNotBeNull(column="home_goals", mostly=0.99),
        ),
        Check(
            "matches",
            "kickoff_in_season",
            e.ExpectColumnValuesToBeInSet(
                column="kickoff_in_season", value_set=[True], mostly=0.99
            ),
        ),
        Check(
            "lineups",
            "known_types",
            e.ExpectColumnValuesToBeInSet(column="type", value_set=LINEUP_TYPES),
        ),
        Check(
            "lineups",
            "known_sides",
            e.ExpectColumnValuesToBeInSet(column="side", value_set=["home", "away"]),
            True,
        ),
        Check(
            "starters",
            "eleven_starters",
            e.ExpectColumnValuesToBeBetween(
                column="starters", min_value=LINEUP_SIZE, max_value=LINEUP_SIZE, mostly=0.99
            ),
        ),
        Check(
            "formations",
            "system_readable",
            e.ExpectColumnValuesToBeInSet(column="system_readable", value_set=[True], mostly=0.9),
        ),
        Check(
            "formations",
            "slots_complete",
            e.ExpectColumnValuesToBeInSet(column="slots_complete", value_set=[True], mostly=0.9),
        ),
        Check(
            "events",
            "minute_readable",
            e.ExpectColumnValuesToNotBeNull(column="minute", mostly=0.99),
        ),
        Check(
            "events",
            "minute_in_range",
            e.ExpectColumnValuesToBeBetween(column="minute", min_value=0, max_value=MAX_MINUTE),
        ),
        Check(
            "events",
            "known_cards",
            e.ExpectColumnValuesToBeInSet(column="card", value_set=CARDS),
        ),
        Check("datahub", "date_readable", e.ExpectColumnValuesToNotBeNull(column="date"), True),
        Check(
            "datahub",
            "teams_present",
            e.ExpectColumnValuesToNotBeNull(column="home_team", mostly=0.99),
        ),
        Check(
            "datahub",
            "goals_in_range",
            e.ExpectColumnValuesToBeBetween(column="home_goals", min_value=0, max_value=MAX_GOALS),
            True,
        ),
    ]


def tables(goal_api_dir: Path, datahub_dir: Path) -> dict[str, pd.DataFrame]:
    raw = load_rounds(goal_api_dir)
    lineups = lineups_table(raw)
    matches = matches_table(raw)
    return {
        "matches": matches,
        "rounds": rounds_table(matches),
        "lineups": lineups,
        "starters": starters_table(lineups),
        "formations": formations_table(raw, lineups),
        "events": events_table(raw),
        "datahub": datahub_table(datahub_dir),
    }


def validate(data: dict[str, pd.DataFrame], expectations: list[Check]) -> dict:
    context = gx.get_context(mode="ephemeral")
    context.variables.progress_bars = ProgressBarsConfig(globally=False)
    source = context.data_sources.add_pandas("raw")
    batches = {
        name: source.add_dataframe_asset(name=name)
        .add_batch_definition_whole_dataframe("all")
        .get_batch(batch_parameters={"dataframe": table})
        for name, table in data.items()
    }

    report = {name: {"rows": len(table), "checks": {}} for name, table in data.items()}
    failed, warnings = [], []
    for check in expectations:
        result = batches[check.table].validate(check.expectation)
        unexpected = result.result.get("unexpected_percent") or 0.0
        report[check.table]["checks"][check.name] = {
            "success": bool(result.success),
            "critical": check.critical,
            "unexpected_percent": round(float(unexpected), 3),
        }
        label = f"{check.table}.{check.name}"
        if not result.success:
            (failed if check.critical else warnings).append(label)
        elif unexpected > 0:
            warnings.append(label)
    return {"tables": report, "failed": sorted(failed), "warnings": sorted(warnings)}


@app.command()
def main(
    goal_api_dir: Path = RAW_DATA_DIR / "goal_api",
    datahub_dir: Path = RAW_DATA_DIR / "datahub",
    report_path: Path = REPORTS_DIR / "validation.json",
) -> None:
    report = validate(tables(goal_api_dir, datahub_dir), checks())
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for label in report["warnings"]:
        logger.warning(f"{label}: some rows do not meet the expectation")
    if report["failed"]:
        logger.error(f"Critical expectations failed: {', '.join(report['failed'])}")
        raise typer.Exit(code=1)
    logger.success(f"Raw data valid, {len(report['warnings'])} warnings")


if __name__ == "__main__":
    app()
