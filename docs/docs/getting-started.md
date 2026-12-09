# Getting started

## Requirements

- [uv](https://docs.astral.sh/uv/) (it also installs the right Python version)
- Git
- A free API key from [GOAL API](https://goal-api.com/documentation), for the current-season data

## Set up the environment

```bash
git clone https://github.com/ViLAB998/mister.git
cd mister
uv sync
uv run pre-commit install
```

`uv sync` creates the virtual environment in `.venv` with the exact versions locked in `uv.lock`, including the development tools.

## Configure the secrets

Create a file named `.env` in the project root. It is ignored by Git and must never be committed.

```
GOAL_API_KEY=your-key
```

## Get the data

The raw data is versioned with DVC: Git stores only small `.dvc` files with the hash of each folder, while the data itself lives in a private remote storage. The data is never committed to Git.

### From the DVC remote

With read access to the remote, store the credentials in `.dvc/config.local` (ignored by Git), then pull the exact version of the data used by the current commit:

```bash
uv run dvc remote modify --local storage access_key_id <key-id>
uv run dvc remote modify --local storage secret_access_key <secret>
uv run dvc pull
```

### From the original sources

Without access to the remote, download the data again:

```bash
uv run python -m mister.dataset transfermarkt   # player history
uv run python -m mister.dataset datahub         # team results
uv run python -m mister.dataset goal-api        # current season, all completed rounds
```

`goal-api` is incremental: rounds already on disk are skipped, so it can be run after every round. Use `--round N` to download a single round and `--force` to download it again.

### After a new download

When the raw data changes, record the new version and upload it:

```bash
uv run dvc add data/raw/transfermarkt data/raw/datahub data/raw/goal_api
git add data/raw/*.dvc
uv run dvc push
```

## Run the checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## Browse the documentation

```bash
uv run mkdocs serve -f docs/mkdocs.yml
```

Then open <http://127.0.0.1:8000>.