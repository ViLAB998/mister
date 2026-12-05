from pathlib import Path
import zipfile

from loguru import logger
import requests
from tqdm import tqdm
import typer

from mister.config import RAW_DATA_DIR

TRANSFERMARKT_URL = (
    "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.zip"
)
DATAHUB_URL = "https://datahub.io/football/italian-serie-a/_r/-/season-{code}.csv"
DATAHUB_FIRST_SEASON = 2015
DATAHUB_LAST_SEASON = 2025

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


if __name__ == "__main__":
    app()