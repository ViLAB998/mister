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

`pre-commit install` runs the checks of `.pre-commit-config.yaml` before every commit. Ruff formats the staged Python files, fixes what it can and adds the fixes to the commit, so formatting never stops a commit; the commit stops only for errors that need a manual fix, large files, private keys, merge conflict markers and invalid YAML, TOML or JSON.

## Configure the secrets

Create a file named `.env` in the project root. It is ignored by Git and must never be committed.

```
GOAL_API_KEY=your-key
DATABASE_URL=postgresql://user:password@host/neondb?sslmode=require
MLFLOW_TRACKING_URI=postgresql+psycopg://user:password@host/mlflow?sslmode=require
MLFLOW_ARTIFACT_ROOT=s3://mister-dvc/mlflow/test
MLFLOW_S3_ENDPOINT_URL=https://s3.eu-central-003.backblazeb2.com
AWS_DEFAULT_REGION=eu-central-003
AWS_ACCESS_KEY_ID=your-b2-key-id
AWS_SECRET_ACCESS_KEY=your-b2-application-key
```

The databases are hosted on Neon, with two branches in use: `test` for development, whose URLs go in `.env`, and `mister-production`, created from `test`, whose URLs live only in the production environment (Render and the `production` environment of the GitHub repository). Each branch has two databases:

- `neondb`, where the pipeline publishes the predictions and the API reads them (`DATABASE_URL`);
- `mlflow`, the runs and the model registry of MLflow (`MLFLOW_TRACKING_URI`, with the scheme `postgresql+psycopg://` and the direct host, not the pooled one).

The model files of MLflow go to the B2 bucket of DVC, under `mlflow/test` for development and `mlflow/production` for production (`MLFLOW_ARTIFACT_ROOT`), with a B2 key that can read and write the bucket. Without the MLflow variables the runs stay in a local `mlflow.db`. The tests never read these variables: they start their own embedded PostgreSQL and a local MLflow.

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

### Fixtures of the next round and of the rest of the season

The predictions need the fixtures of the next round, and the projection those of the rest of the season, which the other commands do not download:

```bash
uv run python -m mister.dataset fixtures
uv run dvc add data/raw/fixtures
```

It uses about 15 requests: the season calendar and the details of the matches of the next round. It writes `next_round.json` and `season.json`, every fixture not played yet, taken from the calendar with no further request. Run it again after every round, then `uv run dvc repro` updates the predictions.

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
| `validate` | raw GOAL API rounds, DataHub results | `reports/validation.json`: result of every expectation; the stage fails, and the pipeline stops, if a critical one fails |
| `clean` | raw GOAL API rounds, DataHub results | `matches`, `appearances`, `lineup_slots` (slot and team system of every starter), `team_stats`, `results_history` in `data/interim/`, `reports/cleaning.json` |
| `roles` | `lineup_slots`, `params.yaml` (`roles`) | `roles.parquet` in `data/processed/` (the most frequent role of each player among his starts in the last two seasons), `reports/roles.json` |
| `elo` | `matches`, `results_history`, `params.yaml` (`elo`) | `team_elo` (pre-match ratings), `team_ratings` (current ratings) in `data/interim/`, `reports/elo.json` |
| `snapshots` | `matches`, `appearances`, `params.yaml` (`snapshots`) | `player_snapshots` in `data/interim/` (one row per roster player per team match, pre-match features and outcomes), `reports/snapshots.json` |
| `features` | `player_snapshots`, `matches`, `team_elo` | `features` in `data/processed/` (snapshots plus team and opponent Elo, recent goals, calendar), `reports/features.json` |
| `evaluate` | `features`, `params.yaml` (`evaluation`, `lightgbm`) | walk-forward scores of the baselines, the linear models and LightGBM for the five targets (plays, goals, assists, yellow and red card) in `reports/evaluation.json`; runs logged to MLflow |
| `ablation` | `features`, `params.yaml` (`evaluation`, `lightgbm`) | change in skill of the production model of each target without each feature group in `reports/ablation.json`; runs logged to MLflow |
| `backtest` | `features`, `matches`, `roles.parquet`, `reports/evaluation.json`, `params.yaml` (`lightgbm`, `registry`, `scoring`) | for every round of the current season, the models chosen by the evaluation trained on the earlier rounds only, their predictions for the round and what happened: `backtest.parquet` in `data/processed/` (one row per roster player: predictions, expected points, those of the recent-form baseline, outcome and scored points), `reports/backtest.json` (per round and on average: share of players whose taking the field was predicted right, expected and scored goals, mean points of the 10 players with the most expected points, of the best 10 and of a random roster player, rank correlation between expected and scored points, the same for the baseline) |
| `train` | `features`, `reports/evaluation.json`, `params.yaml` (`lightgbm`, `registry`) | the chosen model of each target trained on every match played, in `models/`; registered in MLflow as `mister-<target>`: always `challenger`, `champion` only if not worse than the current champion on the last rounds of the season; `reports/train.json` |
| `predict` | fixtures of the next round, `matches`, `appearances`, `team_elo`, `team_ratings`, champion models | `predictions.parquet` in `data/processed/` (one row per roster player: chance of playing, expected goals and assists, chance of a yellow and a red card), `reports/predictions.json` |
| `monitor` | `features.parquet`, `backtest.parquet`, `predictions.parquet`, `reports/backtest.json`, `params.yaml` (`monitoring`) | `reports/monitoring.json` (metrics of the latest round, drift of every feature and prediction, alerts), `reports/figures/monitoring.png` (trend by round); a run in the `monitoring` experiment of MLflow with the metrics of every round as steps |
| `score` | `predictions.parquet`, `roles.parquet`, `params.yaml` (`scoring`) | `scores.parquet` in `data/processed/` (role, expected goals conceded per team, expected fantasy points for the role; players without a role are scored as outfield players), `reports/scores.json` |
| `project` | fixtures of the rest of the season, the same inputs as `predict`, `roles.parquet`, `params.yaml` (`scoring`) | `projection.parquet` in `data/processed/` (one row per roster player: remaining matches, expected appearances, goals, assists, cards, goals conceded per appearance, clean sheets and fantasy points over the rest of the season), `reports/projection.json` |
| `publish` | `scores.parquet`, `projection.parquet`, `backtest.parquet`, `reports/train.json`, `DATABASE_URL` | a new prediction run in PostgreSQL (teams, players, predictions, projection, models in use) and the rounds checked by `backtest`, which replace those of the same season; `reports/publish.json` with the run id |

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

The `evaluate` stage logs every model and every test season to MLflow, in the database and the bucket folder set in `.env` (local `mlflow.db` without them). Browse them with:

```powershell
uv run mlflow ui --backend-store-uri $env:MLFLOW_TRACKING_URI
```

PowerShell does not read `.env`: set `MLFLOW_TRACKING_URI` and the B2 variables in the shell first, or use `uv run --env-file .env mlflow ui --backend-store-uri <url>`.

Then open <http://127.0.0.1:5000> and the `walk-forward` experiment: one parent run per target and model, with one nested run per test season.

## Run the API

```bash
uv run uvicorn mister.adapters.inbound.main:create --factory --reload
```

The API reads the latest prediction run and its models from PostgreSQL when `DATABASE_URL` is set, otherwise from the pipeline output files; in both cases `uv run dvc repro` must have run first. The interactive documentation is at http://127.0.0.1:8000/docs.

| Endpoint | Answer |
| --- | --- |
| `GET /health` | `{"status": "ok"}` when the service is up |
| `GET /predictions` | every roster player of the next round with his role, ranked by expected points; filters `team`, `player` (part of the name, case and accents ignored), `role` (`P`, `D`, `C`, `A`) and `limit` |
| `GET /predictions/{player_key}` | one player, or 404 |
| `POST /lineup` | the best eleven of a roster for the next round: body with `players` (player keys), and optionally `roles` (roles to use instead of ours), `formations` (allowed, default 3-4-3, 3-5-2, 4-3-3, 4-4-2, 4-5-1, 5-3-2, 5-4-1), `locked`, `excluded`, `max_per_team`; answers the formation, the starters and the bench ordered by role and expected points, or 422 with the players that prevent it |
| `GET /projections` | every roster player with his expected appearances, goals, assists, cards and fantasy points over the rest of the season, ranked by expected points; same filters as `/predictions` |
| `GET /auction/prices` | the fair price of every player with a role from his expected points over the rest of the season, with a bargain price (`low`) and the most worth paying (`high`); league settings `teams`, `credits`, `goalkeepers`, `defenders`, `midfielders`, `forwards` (default 10 teams, 500 credits, 3/8/8/6), `budget_goalkeepers`, `budget_defenders`, `budget_midfielders`, `budget_forwards` (percent of the credits for each role, default 8/17/30/45, adding up to 100), `bench_weight` (share of the points of a bench player that counts in the target team, default 0.15) and the filters of `/predictions` |
| `POST /auction/advice` | a target team for the auction: body with `league`, `credits_left` (default the credits of the league), `owned` (players kept, e.g. at the January auction), `taken` (players of other teams), `alternatives` (default 3); answers the formation and the starting eleven of the target team, its expected points and those of the bench, and the players to buy, ordered by role, each with its price range, alternatives of the same role and whether he starts, or 422 with the players that prevent it |
| `GET /auction/similar/{player_key}` | players of the same role with a similar profile per match and a lower fair price, with their similarity; same league settings, `limit` (default 5) |
| `GET /models` | the champion model of each target, with version, walk-forward skill and training rows |
| `GET /checks` | every round of the current season already played, with its source and how the predictions did: share of players whose taking the field was predicted right, expected and scored goals, mean points of Mister's top 10, of the top 10 by recent form, of the best 10 and of a random roster player, rank correlation between expected and scored points |
| `GET /checks/{round_number}`, `GET /checks/latest` | the same for one round, with every roster player's expected and scored points, ranked by expected points; 404 for a round not played |

The source of a round is `live` when a prediction run for it was published before it was played: the check then uses those predictions, the ones a user saw. Otherwise it is `walk-forward`, the predictions of `backtest`. Without `DATABASE_URL` every round is `walk-forward`.

When the pipeline outputs are missing, the prediction, model and check endpoints answer 503.

## Use the web app

Start the API together with the web app:

```bash
uv run uvicorn webapp.main:create --factory --reload
```

and open http://127.0.0.1:8000/. The web app is a single page served by the same process, next to the REST API and the MCP server, and calls the REST endpoints:

| Page | What it does |
| --- | --- |
| Round | players of the next round ranked by expected points, filtered by team, name and role; Add puts a player in the roster |
| Season | the same for the rest of the season |
| Lineup | the roster, with a role to use instead of ours, players to lock or exclude, players kept at the auction; the best lineup for the next round with the allowed formations and the most players from one team |
| Auction | the league settings, the target team with the credits left, the players kept and those of other teams, the fair prices and the cheaper similar players |
| Check | how the predictions did on every round already played: the last one in detail, the season round by round, the players of a round with expected and scored points |
| Models in use (link at the bottom) | the champion models |

The page is in Italian and English: it opens in the language of the browser, and the IT/EN switch at the top keeps the choice. It adapts to phone screens: on narrow screens the less important columns are hidden and the tables scroll sideways.

The roster, the league settings and the players of other teams stay in the browser (local storage): Mister does not store them. The page needs no build: Preact and htm are kept in `webapp/static/vendor/`, with their licenses.

The web app is temporary and lives outside the `mister` package, in `webapp/`: `webapp/main.py` takes the API built by `mister.adapters.inbound.main:create` and adds the page at `/` and its files at `/static`. Nothing in `mister` imports it, so deleting `webapp/` and `tests/test_webapp.py` removes it.

## Use the MCP server

The same service exposes an MCP server at http://127.0.0.1:8000/mcp (Streamable HTTP), with one read-only tool per use case: `next_round_predictions`, `player_forecast`, `season_projections`, `best_lineup`, `auction_prices`, `auction_advice`, `similar_players`, `champion_models`, `prediction_checks`, `round_check`. The tools that need players take player keys, found with `next_round_predictions` or `season_projections` filtered by part of the name. Errors come back as tool errors naming the players involved.

Check it with the MCP Inspector (Node.js needed), with the API running:

```bash
npx @modelcontextprotocol/inspector
```

In the Inspector choose the Streamable HTTP transport, URL `http://127.0.0.1:8000/mcp`, then Connect, List Tools and run a tool.

Use it from Claude Code:

```bash
claude mcp add --transport http mister http://127.0.0.1:8000/mcp
```

Use it from Claude Desktop, through the `mcp-remote` bridge, by adding to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "mister": {
      "command": "npx",
      "args": ["mcp-remote", "http://127.0.0.1:8000/mcp"]
    }
  }
}
```

The server accepts requests for `localhost`, `127.0.0.1` and the hosts listed in `PUBLIC_HOSTS`, with their `https` origins; any other host gets 421 and any other origin 403.

### Online

The deployed server is at https://mister-jxyu.onrender.com/mcp. To use it from Claude, add it as a custom connector (Settings, Connectors, Add custom connector) with that URL, then ask in a chat with the connector enabled, for example *Who should I start up front between Malen, Thuram and Krstović next round?* or *How did Mister do in round 16?*.

`notebooks/5.0-vl-mcp-online-check.ipynb` checks the deployed server without Node.js: it wakes the service, lists the tools, calls each of them, sends the requests that must fail and checks that the server refuses an origin of another site. `MISTER_URL` points it to another deployment.

## Run with Docker

The image holds the API, the MCP server and the web app, with the runtime dependencies only:

```bash
docker build -t mister .
docker run --rm -p 8000:8000 --env-file .env mister
```

and open http://127.0.0.1:8000/. With `DATABASE_URL` in `.env` the container reads the latest prediction run from PostgreSQL; the image holds no data, so without it every data endpoint answers 503 and only `/health` and the page work. The port comes from the `PORT` variable (8000 by default), as hosting platforms expect.

The image is built in two stages: the first installs the locked dependencies with uv, before copying the code, so a change to the code does not reinstall them; the second copies the environment and the code onto a clean Python image and runs as a user without privileges. `.dockerignore` lets in only `pyproject.toml`, `uv.lock`, `README.md`, `mister/` and `webapp/`: data, models, secrets and notebooks never enter the image.

## Deploy

Mister runs on Render's free tier as a Docker web service, built from the `Dockerfile` of `main`. Every push to `main` whose checks pass deploys it: Render waits for the GitHub Actions checks of the commit (`checks` and `image`) and deploys only if all of them pass, so a commit that breaks the tests or the image never goes online.

Set up once, in the Render dashboard:

1. New, Web Service, connect the GitHub repository, branch `main`, language Docker, instance type Free.
2. Health check path `/health`; Auto-Deploy *After CI Checks Pass*.
3. Environment variables: `DATABASE_URL` with the connection string of the `mister-production` branch of Neon, and `PUBLIC_HOSTS` with the host name of the service (`mister-jxyu.onrender.com`), which the MCP server accepts besides `localhost`.

The `mister-production` branch of Neon was created from `test`, so it started with every prediction run published until then, round 16 included. From then on it is filled by the publish stage run with its URL in the shell only, never in `.env`:

```powershell
$env:DATABASE_URL = "<production connection string>"
uv run python -m mister.publish --report-path $env:TEMP\publish-prod.json
Remove-Item Env:DATABASE_URL
```

A variable set in the shell wins over `.env`, and the report goes outside the repository, so `reports/publish.json` keeps the run of the development database.

The free service sleeps after 15 minutes without traffic: the first request after that waits about a minute.

## Retrain after every round

`.github/workflows/retrain.yml` runs every morning at 05:17 UTC, and on demand from the Actions tab (with *force* to run the pipeline even without a new round). It:

1. pulls the raw data from the DVC remote;
2. downloads the rounds completed since the last run; if there is none, it stops there;
3. downloads the fixtures, runs `dvc repro` (retraining, backtest, predictions, publish to the production database) and pushes the new data to the remote;
4. opens a pull request to `main` with the new `dvc.lock`, `.dvc` files and reports, which starts the CI, and turns on auto-merge: the pull request is merged when the CI passes, and stays open for review when it fails; when it is closed, `.github/workflows/cleanup.yml` deletes its `retrain/` branch;
5. if the `monitor` stage raised alerts, opens an issue that lists them and links the pull request.

The site reads the new predictions from the database as soon as the publish stage ends; the pull request records the versions that produced them.

The workflow uses the MLflow of production: the `mlflow` database of the `mister-production` branch and the `mlflow/production` folder of the bucket. Development uses the same layout on the `test` branch and `mlflow/test`, so a training on the development machine never changes the champion of production.

Set up once:

1. In Neon, create a database `mlflow` on both the `test` and the `mister-production` branch (Databases, New database). Copy each connection string from the direct host, not the pooled one, and change the scheme from `postgresql://` to `postgresql+psycopg://`: the `test` one goes in `.env`, the `mister-production` one in the secret below.
2. In GitHub, Settings, Environments, `production`, add the environment secrets `GOAL_API_KEY`, `DATABASE_URL` (the `neondb` database of the `mister-production` branch), `MLFLOW_TRACKING_URI` (the `mlflow` database), `B2_KEY_ID` and `B2_APPLICATION_KEY` (a B2 application key that can read and write the bucket), and `RETRAIN_TOKEN`: a fine-grained personal access token limited to this repository, with *Contents*, *Pull requests* and *Issues* read and write. The workflow pushes and opens the pull request with it, so the CI starts on the pull request like on any other; with the workflow token GitHub would not start it, or would wait for an approval. The token expires: renew it before its date.
3. In GitHub, Settings: set `main` as default branch (scheduled workflows run from it only); in General, Pull Requests, allow auto-merge; in Rules, add a ruleset on `main` that requires the status checks `checks` and `image`. Auto-merge is turned on by the workflow for its own pull requests only; the others are merged by hand as before.
4. Run the workflow once with *force*: the first training registers version 1 of every model and promotes it to champion.

## Monitor the models

The `monitor` stage watches the models after every round:

- **Performance**: the metrics of the backtest for each round of the season (Brier score of playing, rank correlation between expected and scored points, mean points of the top 10, expected and scored goals), for the model and for the recent-form baseline. They are drawn in `reports/figures/monitoring.png` and logged in MLflow, experiment `monitoring`, one step per round, so the charts of a run show the trend.
- **Drift**: the population stability index (PSI) of every feature in the last `drift_rounds` rounds against the same rounds of earlier seasons, and of every prediction for the next round against those of the last rounds. A PSI below 0.1 means the distribution is stable; above 0.25, it changed.
- **Alerts**, with the thresholds in `params.yaml` (`monitoring`): rank correlation of the latest round below `min_rank_correlation`, Brier score of playing above `max_played_brier`, rank correlation below the recent-form baseline, PSI above `psi_alert`. They are listed in `reports/monitoring.json`, logged as warnings, and become an issue when the workflow runs.

To browse the runs and the registry of production, set its `MLFLOW_TRACKING_URI` in the shell only, never in `.env`, and run `mlflow ui` as above.

## Run the checks

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

To see which lines the tests run, add the coverage report (`mister` and `webapp`, branches included):

```bash
uv run pytest --cov --cov-report=term-missing
```

## Check the code quality

Every push to a milestone branch or to `main` and every pull request runs the same checks in GitHub Actions (`.github/workflows/ci.yml`): lint, format, tests with coverage. A second job builds the Docker image, starts it and checks that `/health` and the page answer and that a data endpoint answers 503 without a database. Render deploys `main` when both pass. Then SonarQube Cloud analyses the code and the coverage report: bugs, code smells, duplications, security hotspots and the coverage of the new code. On a pull request it posts the result of the quality gate. The project settings live in `sonar-project.properties`; the vendored Preact and htm are left out.

The analysis needs the `SONAR_TOKEN` secret of the repository (Settings, Secrets and variables, Actions) and Automatic Analysis turned off in SonarQube Cloud, since the analysis runs in CI. Without the secret the step is skipped and the other checks still run.

## Browse the documentation

```bash
uv run mkdocs serve -f docs/mkdocs.yml
```

Then open <http://127.0.0.1:8000>.