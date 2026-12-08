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

## Download the data

```bash
uv run python -m mister.dataset transfermarkt   # player history
uv run python -m mister.dataset datahub         # team results
uv run python -m mister.dataset goal-api        # current season, all completed rounds
```

The raw data is saved under `data/raw/` and is not committed to Git. `goal-api` is incremental: rounds already on disk are skipped, so it can be run after every round. Use `--round N` to download a single round and `--force` to download it again.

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