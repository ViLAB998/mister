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
uv run python -m mister.dataset goal-api        # current season, all complete rounds
```

`goal-api` is incremental: rounds already on disk are skipped, so it can be run after every round. Use `--round N` to download a single round and `--force` to download it again.

The match history of past seasons comes from GOAL API too. Pass the first year of each season with `--season`:

```bash
uv run python -m mister.dataset goal-api --season 2021 --season 2022 --season 2023 --season 2024 --season 2025
```

The whole history takes about 1,900 requests, more than the free daily quota. Each run stops before using more than `--max-requests` requests (900 by default) and the next run continues from where it stopped, so running the same command on three consecutive days downloads everything.

### After a new download

When the raw data changes, record the new version and upload it:

```bash
uv run dvc add data/raw/transfermarkt data/raw/datahub data/raw/goa# Getting started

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
uv run python -m mister.dataset goal-api        # current season, all complete rounds
```

`goal-api` is incremental: rounds already on disk are skipped, so it can be run after every round. Use `--round N` to download a single round and `--force` to download it again.

The match history of past seasons comes from GOAL API too. Pass the first year of each season with `--season`:

```bash
uv run python -m mister.dataset goal-api --season 2021 --season 2022 --season 2023 --season 2024 --season 2025
```

The whole history takes about 1,900 requests, more than the free daily quota. Each run stops before using more than `--max-requests` requests (900 by default) and the next run continues from where it stopped, so running the same command on three consecutive days downloads everything.

### After a new download

When the raw data changes, record the new version and upload it:

```bash
uv run dvc add data/raw/transfermarkt data/raw/datahub data/raw/goal_api
git add data/raw/*.dvc
uv run dvc push
```

## Run the pipeline

The processing steps are DVC stages, declared in `dvc.yaml`. Run them with:

```bash
uv run dvc repro
```

DVC runs only the stages whose code or input data changed since the last run, and records the hash of every output in `dvc.lock`. The stages so far:

| Stage | Input | Output |
| --- | --- | --- |
| `clean` | raw GOAL API rounds, DataHub results | `matches`, `appearances`, `team_stats`, `results_history` in `data/interim/`, `reports/cleaning.json` |
| `elo` | `matches`, `results_history`, `params.yaml` (`elo`) | `team_elo` (pre-match ratings), `team_ratings` (current ratings) in `data/interim/`, `reports/elo.json` |
| `snapshots` | `matches`, `appearances`, `params.yaml` (`snapshots`) | `player_snapshots` in `data/interim/` (one row per roster player per team match, pre-match features and outcomes), `reports/snapshots.json` |
| `features` | `player_snapshots`, `matches`, `team_elo` | `features` in `data/processed/` (snapshots plus team and opponent Elo, recent goals, calendar), `reports/features.json` |
| `evaluate` | `features`, `params.yaml` (`evaluation`, `lightgbm`) | walk-forward scores of the baselines, the linear models and LightGBM for the five targets (plays, goals, assists, yellow and red card) in `reports/evaluation.json`; runs logged to MLflow |

`reports/cleaning.json` counts what the cleaning changed or flagged (duplicate matches, repeated goals, dropped substitutions, score mismatches); `reports/elo.json` holds the Brier score of the Elo forecasts against a constant forecast. Compare the metrics with the last committed version with:

```bash
uv run dvc metrics diff
```

Hyperparameters live in `params.yaml`. To try a different value without editing the file, run an experiment and compare it with the others:

```bash
uv run dvc exp run --set-param elo.k=30
uv run dvc exp show --only-changed --sort-by brier --sort-order asc
```

Run experiments one at a time as above: on Windows the experiment queue (`dvc exp run --queue`) may never start its workers. To keep the best experiment, apply it with `uv run dvc exp apply <name>` and commit `params.yaml`, `dvc.lock` and the metrics.

After a run, upload the new outputs with `uv run dvc push` and commit `dvc.lock`.

## Track the experiments

The `evaluate` stage logs every model and every test season to MLflow. By default the runs are stored locally in `mlflow.db` (ignored by Git); set `MLFLOW_TRACKING_URI` in `.env` to use a remote server instead. Browse them with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open <http://127.0.0.1:5000> and the `walk-forward` experiment: one parent run per target and model, with one nested run per test season.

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

Then open <http://127.0.0.1:8000>.l_api
git add data/raw/*.dvc
uv run dvc push
```

## Run the pipeline

The processing steps are DVC stages, declared in `dvc.yaml`. Run them with:

```bash
uv run dvc repro
```

DVC runs only the stages whose code or input data changed since the last run, and records the hash of every output in `dvc.lock`. The stages so far:

| Stage | Input | Output |
| --- | --- | --- |
| `clean` | raw GOAL API rounds, DataHub results | `matches`, `appearances`, `team_stats`, `results_history` in `data/interim/`, `reports/cleaning.json` |
| `elo` | `matches`, `results_history`, `params.yaml` (`elo`) | `team_elo` (pre-match ratings), `team_ratings` (current ratings) in `data/interim/`, `reports/elo.json` |
| `snapshots` | `matches`, `appearances`, `params.yaml` (`snapshots`) | `player_snapshots` in `data/interim/` (one row per roster player per team match, pre-match features and outcomes), `reports/snapshots.json` |
| `features` | `player_snapshots`, `matches`, `team_elo` | `features` in `data/processed/` (snapshots plus team and opponent Elo, recent goals, calendar), `reports/features.json` |
| `evaluate` | `features`, `params.yaml` (`evaluation`, `lightgbm`) | walk-forward scores of the baselines, the linear models and LightGBM for both targets in `reports/evaluation.json`; runs logged to MLflow |

`reports/cleaning.json` counts what the cleaning changed or flagged (duplicate matches, repeated goals, dropped substitutions, score mismatches); `reports/elo.json` holds the Brier score of the Elo forecasts against a constant forecast. Compare the metrics with the last committed version with:

```bash
uv run dvc metrics diff
```

Hyperparameters live in `params.yaml`. To try a different value without editing the file, run an experiment and compare it with the others:

```bash
uv run dvc exp run --set-param elo.k=30
uv run dvc exp show --only-changed --sort-by brier --sort-order asc
```

Run experiments one at a time as above: on Windows the experiment queue (`dvc exp run --queue`) may never start its workers. To keep the best experiment, apply it with `uv run dvc exp apply <name>` and commit `params.yaml`, `dvc.lock` and the metrics.

After a run, upload the new outputs with `uv run dvc push` and commit `dvc.lock`.

## Track the experiments

The `evaluate` stage logs every model and every test season to MLflow. By default the runs are stored locally in `mlflow.db` (ignored by Git); set `MLFLOW_TRACKING_URI` in `.env` to use a remote server instead. Browse them with:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open <http://127.0.0.1:5000> and the `walk-forward` experiment: one parent run per target and model, with one nested run per test season.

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