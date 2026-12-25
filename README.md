# Mister

[![CI](https://github.com/ViLAB998/mister/actions/workflows/ci.yml/badge.svg)](https://github.com/ViLAB998/mister/actions/workflows/ci.yml)

Mister predicts how every Serie A player is likely to perform in the next round and turns the predictions into fantasy-football advice. It runs at **https://mister-jxyu.onrender.com** (web app, API docs at `/docs`, MCP server at `/mcp`); the free service sleeps when idle, so the first visit may take about a minute. It is the project work for *Software Engineering for AI-enabled Systems* (University of Bari, 2026/27).

For each player in a team's roster it estimates the chance of playing, the expected goals and assists, and the chance of a yellow and a red card, then combines them into expected fantasy points.

## Pipeline

The offline pipeline is a sequence of DVC stages, with data on a private remote and experiments tracked in MLflow:

```
validate → clean → roles → elo → snapshots → features → evaluate → ablation → backtest → train → predict → score → project → publish
```

| Stage | What it does |
| --- | --- |
| `validate` | checks the raw data with Great Expectations and stops the pipeline on critical problems |
| `clean` | cleans the GOAL API rounds and the DataHub results |
| `roles` | the fantasy role of every player (P, D, C, A), from his lineup slots in the last two seasons |
| `elo` | rates every team before each match |
| `snapshots`, `features` | one row per roster player and match, with features from earlier matches only |
| `evaluate`, `ablation` | walk-forward evaluation of baselines, linear models and LightGBM on five targets |
| `backtest` | checks every round of the current season: trains on the earlier rounds only, predicts the round and compares with what happened |
| `train` | trains the chosen model of each target and registers it in MLflow as champion or challenger |
| `monitor` | trend of the metrics by round, drift of features and predictions, alerts |
| `predict`, `score` | predictions and expected fantasy points for the next round, by role |
| `project` | expected fantasy points of every player over the rest of the season |
| `publish` | stores them in PostgreSQL as a new prediction run, with the rounds checked, read by the API |

## Quick start

```bash
uv sync
uv run pre-commit install
uv run dvc pull
uv run dvc repro
uv run pytest
```

`dvc pull` needs read access to the data remote; without it, the data can be downloaded again from the original sources. The tests do not need the data: they run the whole pipeline on synthetic data generated on the fly. See [Getting started](docs/docs/getting-started.md).

## API

`uv run uvicorn mister.adapters.inbound.main:create --factory` serves, as a REST API and as an MCP server at `/mcp`, the predictions of the next round and of the rest of the season, the best lineup of a roster, auction prices and advice, cheaper similar players, how the predictions did on the rounds already played and the models in use; the interactive documentation is at `/docs`.

`uv run uvicorn webapp.main:create --factory` serves the same, plus a temporary web app at `/`; `docker build -t mister .` packs all of it in one image. The web app lives in `webapp/`, outside the package, and can be removed with that folder and `tests/test_webapp.py`.

## Documentation

The documentation is in `docs/` and is built with MkDocs (`uv run mkdocs serve -f docs/mkdocs.yml`):

- [Getting started](docs/docs/getting-started.md): environment, secrets, data and pipeline
- [Requirements](docs/docs/requirements.md) and [ML Canvas](docs/docs/ml_canvas.md)
- [Dataset Card](docs/docs/dataset_card.md): sources, licenses, structure, quality issues and limits of the data
- [Decisions](docs/docs/decision.md): every choice made so far and why

## Project structure

```
├── data/                  raw, interim and processed data, versioned with DVC
├── docs/                  MkDocs documentation
├── models/                trained models, versioned with DVC
├── notebooks/             exploration and diagnosis notebooks
├── reports/               metrics of every stage, committed to Git
├── scripts/               development helpers
├── tests/                 unit tests
├── webapp/                temporary web app on top of the API, outside the package
├── mister/
│   ├── dataset.py         downloads from GOAL API, DataHub and Transfermarkt
│   ├── clean.py, roles.py, elo.py, snapshot.py, features.py
│   ├── modeling/          evaluate, ablation, backtest, train, predict, score, project
│   ├── domain/            pure domain code: teams, roles, ScoreEngine, lineup, auction, checks
│   ├── application/       inbound ports (use cases), outbound ports, use-case services
│   └── adapters/          implementations of the ports
├── dvc.yaml, dvc.lock     pipeline and versions of its outputs
└── params.yaml            parameters of every stage
```