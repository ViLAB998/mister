from datetime import date
import json
from pathlib import Path
from typing import Annotated
import zipfile

from loguru import logger
import requests
from tqdm import tqdm
import typer

from mister.adapters.outbound.goal_api import (
    FINISHED,
    SERIE_A_ID,
    GoalApiClient,
    RoundStatus,
    rounds_status,
)
from mister.config import RAW_DATA_DIR

TRANSFERMARKT_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip"
)
DATAHUB_URL = "https://datahub.io/football/italian-serie-a/_r/-/season-{code}.csv"
DATAHUB_FIRST_SEASON = 2015
DATAHUB_LAST_SEASON = 2025

CURRENT_SEASON = 2026
ROUNDS_PER_SEASON = 38
DEFAULT_MAX_REQUESTS = 900
LIST_COST = 5
NEXT_ROUND_FILE = "next_round.json"
SEASON_FILE = "season.json"

app = typer.Typer()


@app.callback()
def main() -> None:
    pass


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with (
            dest.open("wb") as file,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar,
        ):
            for chunk in response.iter_content(chunk_size=1 << 20):
                file.write(chunk)
                bar.update(len(chunk))
    return dest


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_dir(start_year: int) -> str:
    return f"{start_year}-{start_year + 1}"


def season_window(start_year: int, today: date) -> tuple[date, date]:
    return date(start_year, 7, 1), min(date(start_year + 1, 6, 30), today)


def season_over(start_year: int, today: date) -> bool:
    return date(start_year + 1, 6, 30) < today


def rounds_to_download(
    status: dict[int, RoundStatus], over: bool, rounds: list[int] | None = None
) -> list[int]:
    if rounds:
        return rounds
    return [
        number
        for number, round_ in status.items()
        if round_.complete or (over and round_.finished)
    ]


def out_of_budget(client: GoalApiClient, cost: int, max_requests: int) -> bool:
    remaining = client.requests_remaining
    return client.requests_made + cost > max_requests or (
        remaining is not None and remaining < cost
    )


def download_season(
    client: GoalApiClient,
    start_year: int,
    dest_dir: Path,
    max_requests: int,
    today: date,
    rounds: list[int] | None = None,
    force: bool = False,
) -> bool:
    label = season_dir(start_year)
    over = season_over(start_year, today)
    saved = len(list(dest_dir.glob("round_*.json")))
    if over and not rounds and not force and saved >= ROUNDS_PER_SEASON:
        logger.info(f"{label}: all rounds already on disk")
        return True
    if out_of_budget(client, LIST_COST, max_requests):
        return False

    fixtures = client.league_fixtures(SERIE_A_ID, *season_window(start_year, today))
    status = rounds_status(fixtures)
    dest_dir.mkdir(parents=True, exist_ok=True)

    for number in rounds_to_download(status, over, rounds):
        round_ = status.get(number)
        if round_ is None or not round_.finished:
            logger.warning(f"{label} round {number}: no finished matches, skipped")
            continue
        dest = dest_dir / f"round_{number:02d}.json"
        if dest.exists() and not force:
            continue
        if out_of_budget(client, len(round_.finished), max_requests):
            return False
        if round_.pending:
            logger.warning(
                f"{label} round {number}: "
                f"{len(round_.pending)} matches not finished, saved without them"
            )
        details = [client.fixture(fixture_id) for fixture_id in round_.finished]
        dest.write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
        logger.info(f"{label} round {number}: {len(details)} matches saved")
    return True


def next_round(status: dict[int, RoundStatus]) -> int | None:
    upcoming = [
        number for number, round_ in status.items() if len(round_.pending) > len(round_.finished)
    ]
    return min(upcoming) if upcoming else None


def download_next_round(client: GoalApiClient, start_year: int, dest: Path) -> int | None:
    fixtures = client.league_fixtures(
        SERIE_A_ID, date(start_year, 7, 1), date(start_year + 1, 6, 30)
    )
    status = rounds_status(fixtures)
    number = next_round(status)
    if number is None:
        return None
    details = [client.fixture(fixture_id) for fixture_id in status[number].pending]
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"season": start_year, "round": number, "fixtures": details}
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    remaining = {"season": start_year, "fixtures": not_played(fixtures)}
    dest.with_name(SEASON_FILE).write_text(
        json.dumps(remaining, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return number


def not_played(fixtures: list[dict]) -> list[dict]:
    return [
        fixture
        for fixture in fixtures
        if fixture.get("matchStatus") != FINISHED
        and str(fixture.get("matchRound") or "").isdigit()
    ]


@app.command()
def transfermarkt(
    output_dir: Path = RAW_DATA_DIR / "transfermarkt",
    url: str = TRANSFERMARKT_URL,
) -> None:
    zip_path = download(url, output_dir / "transfermarkt-datasets.zip")
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(output_dir)
    zip_path.unlink()
    logger.success(f"Transfermarkt Datasets extracted to {output_dir}")


@app.command()
def datahub(
    output_dir: Path = RAW_DATA_DIR / "datahub",
    first_season: int = DATAHUB_FIRST_SEASON,
    last_season: int = DATAHUB_LAST_SEASON,
) -> None:
    for year in range(first_season, last_season + 1):
        code = season_code(year)
        download(DATAHUB_URL.format(code=code), output_dir / f"season-{code}.csv")
    n_seasons = last_season - first_season + 1
    logger.success(f"{n_seasons} DataHub seasons downloaded to {output_dir}")


@app.command()
def goal_api(
    seasons: Annotated[
        list[int] | None,
        typer.Option(
            "--season",
            help="First year of the season (2021 = 2021/22); repeat it for more. "
            "Default: the current season.",
        ),
    ] = None,
    rounds: Annotated[
        list[int] | None,
        typer.Option(
            "--round", help="Round to download; repeat it for more. Default: all complete rounds."
        ),
    ] = None,
    force: Annotated[bool, typer.Option(help="Download again rounds already on disk.")] = False,
    max_requests: Annotated[
        int, typer.Option(help="Stop before using more requests than this in one run.")
    ] = DEFAULT_MAX_REQUESTS,
    output_dir: Path = RAW_DATA_DIR / "goal_api",
) -> None:
    client = GoalApiClient()
    today = date.today()
    for year in seasons or [CURRENT_SEASON]:
        dest_dir = output_dir / season_dir(year)
        if not download_season(client, year, dest_dir, max_requests, today, rounds, force):
            logger.warning(f"Request budget reached at {season_dir(year)}: run again tomorrow")
            break
    logger.success(f"{client.requests_made} requests used, {client.requests_remaining} left today")


@app.command()
def fixtures(
    season: int = CURRENT_SEASON,
    output_dir: Path = RAW_DATA_DIR / "fixtures",
) -> None:
    client = GoalApiClient()
    number = download_next_round(client, season, output_dir / NEXT_ROUND_FILE)
    if number is None:
        logger.warning(f"{season_dir(season)}: no round left to play")
        return
    logger.success(
        f"{season_dir(season)} round {number}: fixtures saved, "
        f"{client.requests_made} requests used, {client.requests_remaining} left today"
    )


if __name__ == "__main__":
    app()
