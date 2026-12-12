from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from loguru import logger
import pandas as pd
import typer

from mister.config import INTERIM_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR

MATCH_MINUTES = 90
FIRST_GOAL_API_SEASON = 2021
OWN_GOAL_SUFFIXES = {"o.g.", "og"}
PENALTY_SUFFIXES = {"pg"}

TIME = re.compile(r"(?<![-\d])(\d+)(?:\+\d+)?\s*$")
NAME_SUFFIX = re.compile(r"\s*\(([^)]*)\)\s*$")

app = typer.Typer()

Match = dict[str, Any]


@dataclass
class Report:
    """Counts of everything the cleaning changed or flagged."""

    counts: Counter = field(default_factory=Counter)

    def add(self, name: str, n: int = 1) -> None:
        self.counts[name] += n


# ---------------------------------------------------------------- parsing helpers


def minute(value: Any) -> int | None:
    """Base minute of '45', '45+2' or 'Pen 90+3'; None for missing or invalid values."""
    found = TIME.search(str(value)) if value is not None else None
    return int(found.group(1)) if found else None


def split_suffix(name: str | None) -> tuple[str | None, str | None]:
    """'J. Doe (o.g.)' -> ('J. Doe', 'o.g.')."""
    if not name:
        return name, None
    found = NAME_SUFFIX.search(name)
    if not found:
        return name.strip(), None
    return name[: found.start()].strip(), found.group(1).strip()


def score_key(score: Any) -> str:
    """'[2 - 1]' and '2 - 1' are the same partial score."""
    return str(score or "").strip("[] ")


def number(value: Any) -> float | None:
    """'55%' -> 55.0, '12' -> 12.0, anything else -> None."""
    try:
        return float(str(value).strip().rstrip("%"))
    except ValueError:
        return None


def snake(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def final_score(match: Match) -> tuple[int, int]:
    return int(match["homeTeamFtScore"] or 0), int(match["awayTeamFtScore"] or 0)


# ---------------------------------------------------------------- goals


def unique_goals(match: Match, report: Report) -> list[Match]:
    """Goal events without repetitions (same minute, side, scorer and partial score)."""
    seen, goals = set(), []
    for event in match.get("events") or []:
        if event.get("type") != "GOAL":
            continue
        side = "home" if event.get("homeScorer") else "away"
        key = (
            minute(event.get("time")),
            side,
            event.get(f"{side}ScorerId"),
            score_key(event.get("score")),
        )
        if key in seen:
            report.add("repeated goals removed")
            continue
        seen.add(key)
        goals.append(event)
    return goals


def goal_count(goals: list[Match]) -> tuple[int, int]:
    home = sum(bool(e.get("homeScorer")) for e in goals)
    return home, len(goals) - home


# ---------------------------------------------------------------- matches


def deduplicate(matches: list[Match], report: Report) -> list[Match]:
    """One match per season, home and away team.

    Prefer the copy whose goal events add up to the final score, then the most recently updated.
    """
    groups: dict[tuple, list[Match]] = {}
    for match in matches:
        groups.setdefault(
            (match["leagueYear"], match["homeTeamId"], match["awayTeamId"]), []
        ).append(match)

    silent = Report()
    kept = []
    for group in groups.values():
        if len(group) > 1:
            report.add("duplicate matches removed", len(group) - 1)

        def rank(m: Match) -> tuple[bool, str]:
            consistent = goal_count(unique_goals(m, silent)) == final_score(m)
            return consistent, str(m.get("updatedAt") or "")

        kept.append(max(group, key=rank))
    return kept


def match_row(match: Match, goals: list[Match]) -> dict[str, Any]:
    home_goals, away_goals = final_score(match)
    return {
        "match_id": match["id"],
        "season": int(str(match["leagueYear"])[:4]),
        "round": int(match["matchRound"]),
        "kickoff_utc": match["kickoffUtc"],
        "home_team_id": match["homeTeamId"],
        "home_team": match["homeTeamName"],
        "away_team_id": match["awayTeamId"],
        "away_team": match["awayTeamName"],
        "home_goals": home_goals,
        "away_goals": away_goals,
        "score_mismatch": goal_count(goals) != (home_goals, away_goals),
    }


# ---------------------------------------------------------------- appearances


def appearance_rows(match: Match, goals: list[Match], report: Report) -> list[dict[str, Any]]:
    """One row per player in the squad list of a match, unused substitutes included."""
    players: dict[str, dict[str, Any]] = {}
    coaches = set()
    for entry in match.get("lineups") or []:
        key = entry.get("playerKey")
        if entry.get("type") == "coach":
            coaches.add(key)
            continue
        if not key or key in players:
            continue
        side = entry["team"]
        players[key] = {
            "side": side,
            "name": entry.get("lineupPlayer"),
            "shirt_number": int(entry["lineupNumber"]) if entry.get("lineupNumber") else None,
            "started": entry["type"] == "starting_lineups",
            "minute_in": 0 if entry["type"] == "starting_lineups" else None,
            "minute_out": None,
            "goals": 0,
            "penalty_goals": 0,
            "own_goals": 0,
            "assists": 0,
            "yellows": 0,
            "reds": 0,
            "card_minutes": [],
        }

    for sub in match.get("substitutions") or []:
        parts = [p.strip() for p in str(sub.get("substitutionPlayerId") or "").split("|")]
        off, on = (parts + [None, None])[:2]
        if off not in players or on not in players or players[on]["started"]:
            report.add("substitutions dropped")
            continue
        at = minute(sub.get("time"))
        if at is None:
            report.add("substitutions dropped")
            continue
        players[off]["minute_out"] = at
        players[on]["minute_in"] = at

    for event in goals:
        side = "home" if event.get("homeScorer") else "away"
        key = event.get(f"{side}ScorerId")
        _, suffix = split_suffix(event.get(f"{side}Scorer"))
        suffix = (suffix or "").lower()
        if key not in players:
            report.add("goals with unknown scorer")
            continue
        if suffix in OWN_GOAL_SUFFIXES:
            players[key]["own_goals"] += 1
            continue
        players[key]["goals"] += 1
        if event.get("info") == "Penalty" or suffix in PENALTY_SUFFIXES:
            players[key]["penalty_goals"] += 1
        assist = event.get(f"{side}AssistId")
        if assist in players:
            players[assist]["assists"] += 1
        elif assist:
            report.add("assists with unknown player")

    for card in match.get("cards") or []:
        key = card.get("homePlayerId") or card.get("awayPlayerId")
        if key in coaches:
            report.add("cards to coaches")
            continue
        if key not in players:
            report.add("cards with unknown player")
            continue
        kind = "reds" if card.get("card") == "red card" else "yellows"
        players[key][kind] += 1
        players[key]["card_minutes"].append((kind, minute(card.get("time"))))

    team = {"home": match["homeTeamId"], "away": match["awayTeamId"]}
    scored = dict(zip(("home", "away"), final_score(match), strict=True))
    rows = []
    for key, p in players.items():
        sent_off = p["reds"] > 0 or p["yellows"] >= 2
        if sent_off:
            red_minutes = [m for kind, m in p["card_minutes"] if kind == "reds" and m is not None]
            yellow_minutes = sorted(
                m for kind, m in p["card_minutes"] if kind == "yellows" and m is not None
            )
            expelled_at = min(red_minutes) if red_minutes else (yellow_minutes[1:2] or [None])[0]
            if expelled_at is not None and (
                p["minute_out"] is None or expelled_at < p["minute_out"]
            ):
                p["minute_out"] = expelled_at
        played = p["minute_in"] is not None
        minute_out = p["minute_out"] if p["minute_out"] is not None else MATCH_MINUTES
        minutes = max(0, min(minute_out, MATCH_MINUTES) - p["minute_in"]) if played else 0
        opponent = "away" if p["side"] == "home" else "home"
        rows.append(
            {
                "match_id": match["id"],
                "team_id": team[p["side"]],
                "opponent_id": team[opponent],
                "home": p["side"] == "home",
                "player_key": key,
                "player_name": p["name"],
                "shirt_number": p["shirt_number"],
                "started": p["started"],
                "played": played,
                "minute_in": p["minute_in"],
                "minute_out": minute_out if played else None,
                "minutes": minutes,
                "goals": p["goals"],
                "penalty_goals": p["penalty_goals"],
                "own_goals": p["own_goals"],
                "assists": p["assists"],
                "yellow_card": p["yellows"] >= 1 and not sent_off,
                "sent_off": sent_off,
                "team_goals": scored[p["side"]],
                "goals_conceded": scored[opponent],
            }
        )
    return rows


# ---------------------------------------------------------------- team statistics


def team_stat_rows(match: Match) -> list[dict[str, Any]]:
    """Full-match team statistics in long format; repeated statistics keep the last value."""
    stats: dict[tuple[str, str], float | None] = {}
    for stat in match.get("statistics") or []:
        if stat.get("half") != "full":
            continue
        for side in ("home", "away"):
            stats[(side, snake(stat["type"]))] = number(stat.get(side))
    team = {"home": match["homeTeamId"], "away": match["awayTeamId"]}
    return [
        {"match_id": match["id"], "team_id": team[side], "stat": name, "value": value}
        for (side, name), value in stats.items()
        if value is not None
    ]


# ---------------------------------------------------------------- DataHub results


def results_history(datahub_dir: Path, last_season: int) -> pd.DataFrame:
    """Team results from the DataHub season files up to ``last_season`` (first year)."""
    frames = []
    for path in sorted(datahub_dir.glob("season-*.csv")):
        code = path.stem.removeprefix("season-")
        start = int(code[:2])
        season = start + (2000 if start < 90 else 1900)
        if season > last_season:
            continue
        raw = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
        frames.append(
            pd.DataFrame(
                {
                    "season": season,
                    "date": pd.to_datetime(raw["Date"], dayfirst=True, format="mixed"),
                    "home_team": raw["HomeTeam"],
                    "away_team": raw["AwayTeam"],
                    "home_goals": raw["FTHG"].astype("Int64"),
                    "away_goals": raw["FTAG"].astype("Int64"),
                }
            ).dropna(subset=["home_team", "away_team"])
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- stage


def load_rounds(goal_api_dir: Path) -> list[Match]:
    return [
        match
        for path in sorted(goal_api_dir.glob("*/round_*.json"))
        for match in json.loads(path.read_text(encoding="utf-8"))
    ]


def clean_matches(raw: list[Match], report: Report) -> dict[str, pd.DataFrame]:
    report.add("raw matches", len(raw))
    match_rows, appearance_rows_, stat_rows = [], [], []
    for match in deduplicate(raw, report):
        goals = unique_goals(match, report)
        match_rows.append(match_row(match, goals))
        appearance_rows_.extend(appearance_rows(match, goals, report))
        stat_rows.extend(team_stat_rows(match))

    matches = pd.DataFrame(match_rows).sort_values(["kickoff_utc", "match_id"], ignore_index=True)
    matches["kickoff_utc"] = pd.to_datetime(matches["kickoff_utc"], utc=True)
    context = matches[["match_id", "season", "round", "kickoff_utc"]]

    appearances = pd.DataFrame(appearance_rows_).merge(context, on="match_id")
    for column in ("shirt_number", "minute_in", "minute_out"):
        appearances[column] = appearances[column].astype("Int64")
    appearances = appearances.sort_values(["kickoff_utc", "match_id", "team_id", "player_key"])

    report.add("matches", len(matches))
    report.add("score mismatches flagged", int(matches["score_mismatch"].sum()))
    report.add("appearances", len(appearances))
    return {
        "matches": matches,
        "appearances": appearances.reset_index(drop=True),
        "team_stats": pd.DataFrame(stat_rows),
    }


@app.command()
def main(
    goal_api_dir: Path = RAW_DATA_DIR / "goal_api",
    datahub_dir: Path = RAW_DATA_DIR / "datahub",
    output_dir: Path = INTERIM_DATA_DIR,
    report_path: Path = REPORTS_DIR / "cleaning.json",
) -> None:
    report = Report()
    tables = clean_matches(load_rounds(goal_api_dir), report)
    tables["results_history"] = results_history(datahub_dir, FIRST_GOAL_API_SEASON - 1)

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(output_dir / f"{name}.parquet", index=False)
        logger.info(f"{name}: {len(table)} rows")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {name.replace(" ", "_"): n for name, n in sorted(report.counts.items())}
    report_path.write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    logger.success(f"Cleaning report written to {report_path}")


if __name__ == "__main__":
    app()
