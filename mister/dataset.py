from datetime import date
import json
from pathlib import Path
from typing import Annotated
import zipfile

from loguru import logger
import requests
from tqdm import tqdm
import typer

from mister.adapters.outbound.goal_api import SERIE_A_ID, GoalApiClient, rounds_status
from mister.config import RAW_DATA_DIR

TRANSFERMARKT_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip"
)
DATAHUB_URL = "https://datahub.io/football/italian-serie-a/_r/-/season-{code}.csv"
DATAHUB_FIRST_SEASON = 2015
DATAHUB_LAST_SEASON = 2025
GOAL_API_SEASON = "2026-2027"
GOAL_API_SEASON_START = date(2026, 7, 1)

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
    rounds: Annotated[
        list[int] | None,
        typer.Option(
            "--round", help="Round to download; repeat it for more. Default: all complete rounds."
        ),
    ] = None,
    force: Annotated[bool, typer.Option(help="Download again rounds already on disk.")] = False,
    output_dir: Path = RAW_DATA_DIR / "goal_api" / GOAL_API_SEASON,
) -> None:
    client = GoalApiClient()
    fixtures = client.league_fixtures(SERIE_A_ID, GOAL_API_SEASON_START, date.today())
    status = rounds_status(fixtures)
    wanted = rounds or [number for number, round_ in status.items() if round_.complete]
    output_dir.mkdir(parents=True, exist_ok=True)

    for number in wanted:
        round_ = status.get(number)
        if round_ is None or not round_.finished:
            logger.warning(f"Round {number}: no finished matches yet, skipped")
            continue
        if round_.pending:
            logger.warning(f"Round {number}: {len(round_.pending)} matches not finished yet")
        dest = output_dir / f"round_{number:02d}.json"
        if dest.exists() and not force:
            continue
        details = [client.fixture(fixture_id) for fixture_id in round_.finished]
        dest.write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf-8")
        logger.info(f"Round {number}: {len(details)} matches saved to {dest}")

    logger.success(f"{client.requests_made} requests used, {client.requests_remaining} left today")


if __name__ == "__main__":
    app()
