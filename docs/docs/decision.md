# Decision log

Each entry records a decision, why it was taken and what it changes. Newest first.

## 2026-12-25 · Monitoring: trend by round, drift and alerts
 
**Context.** Once the models are retrained after every round without anyone looking at them, a worse model, a change in the league or a broken input would only be noticed on the site. The backtest already measures every round of the season, but only on demand and with no threshold.
 
**Decision.**
 
- A `monitor` stage after `backtest` and `predict` writes `reports/monitoring.json` and `reports/figures/monitoring.png`, and logs a run in the MLflow experiment `monitoring`.
- Performance by round: the backtest metrics of the model and of the recent-form baseline, logged with the round as step, so MLflow draws their trend over the season.
- Drift with the population stability index, on 10 quantile bins of the reference plus one for missing values. Features: the last 3 rounds against the same rounds of earlier seasons, so that features that grow during a season, like the season totals, are compared with the same point of the season. Predictions: those for the next round against those of the last 3 rounds of the backtest.
- Alerts with thresholds in `params.yaml`: rank correlation of the latest round below 0.5 (the season mean is about 0.69), Brier score of playing above 0.15 (season mean about 0.11), rank correlation below the recent-form baseline, PSI above 0.25, the usual limit for a changed distribution. The retraining workflow opens an issue listing them.
 
**Alternatives considered.** Evidently or a similar library: richer reports, but another dependency for a few statistics. Drift against the whole training set: the season totals and the start-of-season features would drift every week by construction. A dashboard on the site: more code for a page only the maintainer reads; MLflow and the chart in the pull request are enough.
 
**Consequences.** One run per round in MLflow and possibly one issue. The thresholds are a first guess from the season so far and may raise false alarms in the first rounds of a season, when the models know little about the new players.

## 2026-12-25 · Promotion gate on the latest rounds
 
**Context.** The registry promoted a new model if its walk-forward skill was at least the skill stored on the champion. Once the retraining runs after every round, the two skills come from different evaluations: the last test season grows by one round each time, so the comparison mixes the model with the data it was scored on. The gate must compare the two models on the same matches, and on the most recent ones, where a change in the league shows first.
 
**Decision.**
 
- Before registering, `train` takes the last `registry.gate_rounds` rounds of the current season (3) as a hold-out. The model chosen now (challenger) and the model of the current champion, read from the `model` tag of its version, are both fitted on every match before those rounds and scored on them with the metric of the evaluation: Brier score for playing and the cards, Poisson deviance for goals and assists.
- The challenger becomes champion if its score is not worse than the champion's by more than `registry.gate_tolerance` (0). With no champion yet, the first version is promoted.
- The scores of both models, the champion model and the outcome are logged on the MLflow run of the challenger (`recent_score_challenger`, `recent_score_champion`, tag `promoted`) and written to `reports/train.json`.
 
**Alternatives considered.** Scoring the registered champion as it is on the latest rounds: it was trained on some of them, so it would be favoured. Keeping the stored skill: cheap, but the comparison is not on the same data. A hold-out with the round just played only: one round of 10 matches is too noisy.
 
**Consequences.** Two extra fits per target at each training, a few seconds in all. When the chosen model does not change, the two scores are equal and the new version, trained on more matches, is promoted. A change of model, of hyperparameters or of features is promoted only if it is at least as good on the latest rounds.

## 2026-12-25 · Scheduled retraining in GitHub Actions with a shared MLflow
 
**Context.** After every round the data, the models, the backtest and the predictions must be updated without anyone running the pipeline by hand. The prediction stage loads the champion models from the MLflow registry, which so far was a file on the development machine, so a machine in the cloud could not find them. DagsHub, the hosted MLflow of the course, cannot be used.
 
**Decision.**
 
- A scheduled workflow on GitHub Actions, every morning, and on demand: it downloads the rounds completed since the last run and stops if there is none; otherwise it runs the whole pipeline, pushes the data to the DVC remote and publishes the predictions to the production database. Standard runners are free for a public repository and have the memory the training needs, unlike the free tier of Render.
- The workflow does not push to `main`: it opens a pull request with `dvc.lock`, the `.dvc` files and the reports, and starts the CI on it (a pull request opened with the workflow token does not trigger the CI by itself, a dispatch does). The site does not wait for the merge: it reads the database.
- MLflow on services already in use: runs and registry in a `mlflow` database on the production branch of Neon, model files in the B2 bucket of DVC. The pipeline reads `MLFLOW_TRACKING_URI` and `MLFLOW_ARTIFACT_ROOT`; without them it keeps the local `mlflow.db`, so experiments on the development machine do not touch the registry used in production.
- The secrets live in the `production` environment of the repository: the GOAL API key, the two database URLs and a B2 key.
 
**Alternatives considered.** DagsHub: not available. The registry file versioned with DVC: no new service, but two runs at the same time would leave two diverging registries. Loading the joblib files instead of the registry: simpler, but it drops the champion and challenger aliases the promotion gate needs. A cron job on Render: paid, and too small to train.
 
**Consequences.** Every round costs about 12 GOAL API requests and a few minutes of runner time. The champion of production is decided by the workflow; a training on the development machine registers into the local MLflow only.

## 2026-12-25 · One Docker image for the API, the MCP server and the web app, deployed on Render
 
**Context.** Mister has to run outside the development machine, on a free host, with the same dependencies as the tests. The API, the MCP server and the web app already run in one process (`webapp.main:create`); the data lives in PostgreSQL on Neon. Hugging Face Spaces, planned in the backlog, no longer runs Docker Spaces on the free tier, and a pay-per-use cloud would leave the bill open to anyone with the link.
 
**Decision.**
 
- One image, built in two stages from `python:3.12-slim` with uv: the locked dependencies are installed before the code is copied (`uv sync --locked --no-dev --no-install-project`), so a code change reuses that layer; the final stage copies the environment and the code and runs as an unprivileged user.
- No development dependencies, no data, no models, no secrets in the image: `.dockerignore` lets in only the project files, the package and the web app. The database URL comes from the environment of the container.
- The port comes from `PORT`, as hosting platforms set it; uvicorn trusts the forwarded headers of the platform's proxy.
- A health check on `/health`, and in CI a job that builds the image, starts it and checks `/health`, the page and a 503 without database.
- FastAPI and uvicorn are declared as dependencies: they were installed only because MLflow and the MCP SDK need them.
- Hosting on Render's free tier, without a card: the service sleeps after 15 minutes without traffic and takes about a minute to wake up, and it stops instead of billing when the free quota runs out.
- Deployment from CI, not from Render: Render's auto-deploy is off and the `deploy` job calls the deploy hook only on `main` and only after the tests and the image check pass. The hook URL is a secret of the `production` environment of the repository.
- The MCP server keeps its protection against DNS rebinding: it accepts `localhost` and the hosts in `PUBLIC_HOSTS`, with their `https` origins, and refuses the others (421 for a host, 403 for an origin).
- The production database is filled by the publish stage run with its URL in the shell only: the development `.env` never holds it. Publishing at every round is left to the scheduled workflow of the monitoring milestone.
- No Docker Compose: in development Mister runs with uv against the development branch of Neon, so there is no local service to start.
 
**Alternatives considered.** Hugging Face Spaces: the host of the course labs, but Docker Spaces now need a PRO subscription. Google Cloud Run: more memory and faster starts, but it needs a billing account and a budget only warns, it does not stop the service. Koyeb: similar to Render, with conflicting information on whether a card is needed. A separate image for the web app: two deployments and CORS for a page of 17 KB of libraries.
 
**Consequences.** The runtime environment has about 700 MB of packages, since the package carries the pipeline dependencies (MLflow, LightGBM, Great Expectations); serving uses about 240 MB of memory on the synthetic data, within the 512 MB of the free host. Splitting the serving dependencies into their own group would shrink the image, at the cost of a second set of dependencies to keep in step.

## 2026-12-25 · Code quality with SonarQube Cloud and test coverage
 
**Context.** Ruff checks style and lint, and the tests check behaviour, but nothing measured how much of the code the tests run, nor looked for bugs, duplications and security hotspots across the code base. The repository is public.
 
**Decision.**
 
- Tests in CI run with `pytest-cov`, on `mister` and `webapp`, branches included, and write `coverage.xml` with relative paths.
- SonarQube Cloud, free for public projects, analyses the code in the same CI job, after the tests, with the coverage report; it decorates pull requests with the quality gate. The analysis runs in CI rather than as Automatic Analysis, which cannot read the coverage.
- `sonar-project.properties` declares the sources (`mister`, `webapp`), the tests and the vendored libraries left out. The quality gate starts from the default one (Sonar way) and is tightened after the first analyses.
- Without the `SONAR_TOKEN` secret the step is skipped, so a fork or a missing secret does not break the build.
 
**Result** (first local run): 338 tests, 96% of the statements and branches of `mister` and `webapp`. The least covered modules are `dataset.py` (69%: the download commands call the live sources, tested through their pure helpers) and `plots.py` (0%: the empty module of the project template).
 
**Alternatives considered.** GitHub CodeQL: free on public repositories and with no external account, but it covers security only, without code smells, duplications or coverage. SonarQube Server: the same analysis, but a server to host.
 
**Consequences.** The CI job takes about a minute longer. A failed quality gate is shown on the pull request but does not block it: merging stays a decision of the reviewer.


## 2026-12-25 · Checking the predictions round by round
 
**Context.** The walk-forward evaluation scores the models season by season, with the metrics of the models (Brier score, Poisson deviance). It does not say whether the advice of the current season is good in fantasy terms: whether the players Mister expects to score most do score most. The models in use were trained up to round 15 and had never seen round 16, which is the kind of check the user asked for, but it should hold for every round and keep holding as the season goes on.
 
**Decision.**
 
- A `backtest` stage, after `ablation`: for every round of the current season, the model chosen by the evaluation for each target is trained on the earlier rounds only (earlier seasons included) and predicts that round. The point-in-time features already describe each player before the match, so the only thing to keep out is the later rounds, and a test checks that removing them does not change the predictions.
- What happened is scored with the same league rules as the predictions: base vote 6 for playing, bonuses and penalties, goals conceded and clean sheet for goalkeepers (`ScoreEngine.points`). The vote of the newspapers is not modelled, so it is not in the check either.
- Metrics per round, in the domain (`mister/domain/checks.py`): share of players whose taking the field was predicted right (chance at least 50%), Brier score of the chance of playing, expected against scored goals, mean points of Mister's top 10 against those of the top 10 by recent form (the mean of the last 5 matches, the baseline of the requirements), of the best 10 of the round and of a random roster player, mean absolute error and rank (Spearman) correlation between expected and scored points.
- The check of a round uses the predictions published before it when there are any (source `live`, the predictions a user saw), and those of the backtest otherwise (`walk-forward`). The publish stage keeps the backtest rows in a `walk_forward` table, replaced for the season at every run; the prediction runs already kept every round.
- A `CheckRepository` port with a Parquet and a PostgreSQL adapter, two use cases, `GET /checks`, `GET /checks/{round_number}`, `GET /checks/latest`, two MCP tools and a Check page in the web app.
 
**Alternatives considered.** Comparing only the published predictions with the outcomes: honest but empty until the next rounds are played, and it would lose the rounds before the database existed. Using the models in use on past rounds: they were trained on those rounds, so the check would look better than reality. Retraining only at the last round: cheaper, but a single round is too noisy to judge.
 
**Consequences.**
 
- The backtest trains three LightGBM models and two simple ones per round: about 16 trainings at round 16, 38 at the end of the season, a few minutes on a laptop. If it becomes too slow, rounds already checked can be cached, since their training data does not change.
- Roles come from the latest `roles` stage, also for past rounds: a player who changed role is scored with the new one. The roles do not enter the models, only the points.
- The top 10 is computed among all roster players of the round, as a user would pick: a player who then does not play scores 0.
- The first run on the real data checked rounds 1 to 14 and 16: round 15 had never been downloaded, and nothing had noticed. The `validate` stage now lists every round of each season up to the last one downloaded, and a missing round is a critical expectation (`rounds.no_round_missing`): the pipeline stops instead of training and predicting with a hole in the recent form.

## 2026-12-25 · Checking the predictions round by round
 
**Context.** The walk-forward evaluation scores the models season by season, with the metrics of the models (Brier score, Poisson deviance). It does not say whether the advice of the current season is good in fantasy terms: whether the players Mister expects to score most do score most. The models in use were trained up to round 15 and had never seen round 16, which is the kind of check the user asked for, but it should hold for every round and keep holding as the season goes on.
 
**Decision.**
 
- A `backtest` stage, after `ablation`: for every round of the current season, the model chosen by the evaluation for each target is trained on the earlier rounds only (earlier seasons included) and predicts that round. The point-in-time features already describe each player before the match, so the only thing to keep out is the later rounds, and a test checks that removing them does not change the predictions.
- What happened is scored with the same league rules as the predictions: base vote 6 for playing, bonuses and penalties, goals conceded and clean sheet for goalkeepers (`ScoreEngine.points`). The vote of the newspapers is not modelled, so it is not in the check either.
- Metrics per round, in the domain (`mister/domain/checks.py`): share of players whose taking the field was predicted right (chance at least 50%), Brier score of the chance of playing, expected against scored goals, mean points of Mister's top 10 against those of the top 10 by recent form (the mean of the last 5 matches, the baseline of the requirements), of the best 10 of the round and of a random roster player, mean absolute error and rank (Spearman) correlation between expected and scored points.
- The check of a round uses the predictions published before it when there are any (source `live`, the predictions a user saw), and those of the backtest otherwise (`walk-forward`). The publish stage keeps the backtest rows in a `walk_forward` table, replaced for the season at every run; the prediction runs already kept every round.
- A `CheckRepository` port with a Parquet and a PostgreSQL adapter, two use cases, `GET /checks`, `GET /checks/{round_number}`, `GET /checks/latest`, two MCP tools and a Check page in the web app.
 
**Alternatives considered.** Comparing only the published predictions with the outcomes: honest but empty until the next rounds are played, and it would lose the rounds before the database existed. Using the models in use on past rounds: they were trained on those rounds, so the check would look better than reality. Retraining only at the last round: cheaper, but a single round is too noisy to judge.
 
**Consequences.**
 
- The backtest trains three LightGBM models and two simple ones per round: about 16 trainings at round 16, 38 at the end of the season, a few minutes on a laptop. If it becomes too slow, rounds already checked can be cached, since their training data does not change.
- Roles come from the latest `roles` stage, also for past rounds: a player who changed role is scored with the new one. The roles do not enter the models, only the points.
- The top 10 is computed among all roster players of the round, as a user would pick: a player who then does not play scores 0.

## 2026-12-23 · Web app: a temporary single page outside the package
 
**Context.** Fantasy managers need a graphical interface to the predictions, the lineup and the auction. Issue #44 planned a Gradio interface, but Gradio Spaces on Hugging Face are no longer free, and Gradio gives the look of a demo rather than of a web app. The interface is meant for the exam and may be replaced, so it must be easy to remove.
 
**Decision.**
 
- A single-page app in plain JavaScript modules, with Preact and htm for the components, and no build step: `index.html`, `app.js` and `style.css` in `webapp/static/`.
- The web app lives in `webapp/`, at the root of the repository and outside the `mister` package and its hexagonal layers. `webapp/main.py` builds the API with `mister.adapters.inbound.main:create` and adds the page at `/` and its files at `/static`, ahead of the MCP server mounted at the root. Nothing in `mister` imports `webapp`: deleting the folder and `tests/test_webapp.py` removes the web app and leaves the API and the MCP server as they are.
- Preact (11.3) and htm (3.1) are vendored, 17 KB in all, with their licenses, and mapped in an import map: no CDN at run time and no Node.js toolchain to install.
- The app is a client of the REST API like any other: it calls the same endpoints, so a single process serves web app, REST API and MCP server, with no CORS.
- Pages for the next round, the season, the lineup, the auction and the models. The roster, the league settings and the players of other teams stay in the browser's local storage, in line with the decision of 7 December not to store users' rosters.
- Python tests check that the page, the scripts and the vendored modules are served with the right types, that every module imported is mapped, that the endpoints the app calls exist, that the API and the MCP server still answer and that the API alone serves no page. The pages were checked in a headless browser through the lineup and the auction.
 
**Alternatives considered.** The page inside the inbound adapters of `mister`: one command fewer, but the hexagon would carry a temporary piece. Gradio mounted in the API: quickest, but its free hosting is gone and its widgets fit a demo. A React and TypeScript app built with Vite and hosted on a static host: the natural next step if the interface grows, at the cost of a Node.js toolchain, a second deployment and CORS.
 
**Consequences.** Two entry points: `mister.adapters.inbound.main:create` for the API and MCP server, `webapp.main:create` for the same plus the page. The JavaScript has no unit tests of its own; a move to a built SPA would add them.

## 2026-12-23 · Clean sheet bonus and target team valued by its best eleven
 
**Context.** The check of the MCP server on the data of round 17 showed two gaps. Goalkeepers only lost points for the goals conceded, while most leagues also give a bonus when they keep a clean sheet. And the target team bought the three best goalkeepers at 21 credits each, though only one plays each round: the auction maximised the points of all 25 players as if all of them played.
 
**Decision.**
 
- A `clean_sheet` rule (default +1, `params.yaml`): a goalkeeper who plays and concedes no goal gets the bonus. With the goals conceded as a Poisson count, the chance of a clean sheet is `exp(-expected goals conceded)`, so the expected bonus of a match is chance of playing × that chance × bonus.
- Season totals become their own type, `SeasonTotals`, with the expected clean sheets summed match by match, and the ScoreEngine gives the season points from them (`season_points`). Before, the season totals reused the match forecast, with appearances in place of a probability.
- The target team is valued as a fantasy manager uses it: the points of the best eleven in an allowed formation, plus a share of the points of the bench (`bench_weight`, default 0.15, for the rounds a starter misses). The integer program gets one more binary variable per player, starter, at most when bought, and the formation constraints of the lineup. Players kept at the January auction are forced in at no cost.
- The advice returns the formation, the starters and the points of the bench, and marks each purchase as starter or not.
 
**Alternatives considered.** Capping the goalkeepers bought at a high price: a rule for one role, while the bench problem touches every role.
 
**Consequences.** The target team spends on one goalkeeper and buys two cheap ones, and moves credits from the bench to the eleven. The integer program has about 900 binary variables on the real market and solves in about 0.2 seconds. The `projections` table has a new column: the development database needs `drop table mister.projections` before the next `publish`.

## 2026-12-23 · MCP server mounted in the API
 
**Context.** Mister must be usable by an AI assistant, which asks in plain language for a lineup or auction advice and needs tools it can call. The use cases already exist behind inbound ports; the question is how to expose them.
 
**Decision.**
 
- An MCP server built with the official Python SDK (`mcp` 2.x, `MCPServer`), in a new inbound adapter, `mcp_server.py`, next to the REST API. One tool per use case, each with a description written for the model and a read-only annotation; the arguments and results reuse the Pydantic schemas of the API, so the two adapters validate in the same way.
- The server is mounted in the FastAPI app at `/mcp` with the Streamable HTTP transport, and the app's lifespan runs its session manager: one process and one port serve REST and MCP.
- The composition root builds the use cases once, in a `UseCases` bundle, and gives the same bundle to the API and to the MCP server.
- Application errors become tool errors with a readable message and the player keys involved; data not yet available is a tool error too, instead of a crash.
- Tests call every tool through an in-process MCP client and check the HTTP endpoint with an `initialize` request.
 
**Alternatives considered.** A library that turns the FastAPI endpoints into tools automatically: quicker, but the tools would inherit names and descriptions written for HTTP, not for a model. A separate MCP process over stdio: one more thing to run and deploy, with the same use cases.
 
**Consequences.**
 
- The tools are read-only: nothing an assistant does changes the data.

## 2026-12-23 · Auction prices, target team and cheaper similar players
 
**Context.** Fantasy leagues buy players at an auction at the start of the season and again in January. Mister must say what each player is worth, which team to aim for with the credits available, what to bid, and which cheaper players look alike. The decision of 7 December rules out prices from outside sources: the value comes from our expected points.
 
**Decision.**
 
- League settings in every request: teams, credits, quotas per role and the share of the credits spent on each role (default 10 teams, 500 credits, 3 P, 8 D, 8 C, 6 A, budgets 8%, 17%, 30%, 45%, minimum price 1).
- Fair price, value over replacement: the expected points of the rest of the season, minus those of the first player of the same role left unsold when every team fills its quota. The budget of each role, above the minimum price of its places, is shared among its players in proportion to this surplus, so the players that will be bought cost exactly the credits of the league.
- Budgets per role, because a single budget priced a starting goalkeeper close to the best forward (Maignan 52 credits, Thuram 61 on the data of round 17): ten teams buy 30 goalkeepers but Serie A has 20 starters, so the replacement goalkeeper scores almost nothing and every starter shows a large surplus. Real auctions spend little on goalkeepers and most on forwards, and the shares follow that habit.
- Price range: the fair price of the expected points minus and plus their standard deviation, estimated from the season totals (appearances as a binomial, goals, assists, cards and goals conceded as Poisson counts). Below `low` the player is a bargain; above `high` paying more is not worth it.
- Target team: an integer program, solved with PuLP and HiGHS like the lineup, chooses the players for the open places of each role that maximise the expected points with total fair price within the credits. Players kept (January auction) fill their places, players of other teams are out of the market. Each purchase comes with the best alternatives of the same role that cost at most its `high`.
- Similar players: the profile per match (share of matches played, goals, assists, cards per appearance, goals conceded) standardised within the role; the closest players with a lower fair price, with similarity 1 / (1 + distance).
- Players without a role cannot be priced: they are left out of the market and named in the errors.
 
**Alternatives considered.** A price range around the fair price by a fixed percentage: arbitrary, while the deviation of the expected points widens the range for the players whose output is less certain. A willingness to pay from solving the target team again with each player forced in: exact, but one integer program per player and price.
 
**Consequences.** The fixed base vote gives about 120 points to any regular starter over 20 matches, so the differences between players come mostly from goals, assists and cards, and prices within a role stay closer than at a real auction. Prices inherit the limits of the projection: today's form, no injuries or transfers ahead, players new to Serie A undervalued. Real auctions often push the stars above value over replacement; the `high` price is the guide to how far to follow.

## 2026-12-23 · Auction prices, target team and cheaper similar players
 
**Context.** Fantasy leagues buy players at an auction at the start of the season and again in January. Mister must say what each player is worth, which team to aim for with the credits available, what to bid, and which cheaper players look alike. The decision of 7 December rules out prices from outside sources: the value comes from our expected points.
 
**Decision.**
 
- League settings in every request: teams, credits, quotas per role (default 10 teams, 500 credits, 3 P, 8 D, 8 C, 6 A, minimum price 1).
- Fair price, value over replacement: the expected points of the rest of the season, minus those of the first player of the same role left unsold when every team fills its quota. The credits above the minimum price of every roster place are shared in proportion to this surplus, so the players that will be bought cost exactly the credits of the league.
- Price range: the fair price of the expected points minus and plus their standard deviation, estimated from the season totals (appearances as a binomial, goals, assists, cards and goals conceded as Poisson counts). Below `low` the player is a bargain; above `high` paying more is not worth it.
- Target team: an integer program, solved with PuLP and HiGHS like the lineup, chooses the players for the open places of each role that maximise the expected points with total fair price within the credits. Players kept (January auction) fill their places, players of other teams are out of the market. Each purchase comes with the best alternatives of the same role that cost at most its `high`.
- Similar players: the profile per match (share of matches played, goals, assists, cards per appearance, goals conceded) standardised within the role; the closest players with a lower fair price, with similarity 1 / (1 + distance).
- Players without a role cannot be priced: they are left out of the market and named in the errors.
 
**Alternatives considered.** A price range around the fair price by a fixed percentage: arbitrary, while the deviation of the expected points widens the range for the players whose output is less certain. A willingness to pay from solving the target team again with each player forced in: exact, but one integer program per player and price.
 
**Consequences.** Prices inherit the limits of the projection: today's form, no injuries or transfers ahead, players new to Serie A undervalued. Real auctions often push the stars above value over replacement; the `high` price is the guide to how far to follow.
 
## 2026-12-23 · Expected points over the rest of the season
 
**Context.** An auction buys players for the whole season, or for its second half at the January auction, so the value of a player is his expected fantasy points over the matches left, not over the next round alone.
 
**Decision.**
 
- `dataset fixtures` also saves every fixture not played yet (`season.json`). The season calendar already downloaded for the next round has teams, round and kickoff of every match, so it costs no further request.
- A `project` stage, after `score`, builds one row per roster player and remaining match of his team. The player features (form, minutes, season and career rates) are those of the next round, frozen; the match features (home, Elo of team and opponent with the expected result, recent goals of team and opponent, start of season) are those of each match, with the current ratings. The champion models predict every row, and the expected points use the player's role.
- Per player the stage keeps the sums over the remaining matches (appearances, goals, assists, cards, goals conceded while playing), so the ScoreEngine gives the season points from them with any league rules: the points are linear in these totals, and the goals conceded of a goalkeeper are kept as conceded while playing divided by appearances.
- The projection is published with each run, in a `projections` table, and served by `GET /projections`, ranked by expected points. `RoundQuery` becomes `PlayerQuery`, since it now filters the season too.
- Tests check that the rows of the next round are exactly the rows of `predict`, and that the season totals give back the sum of the points of every match.
 
**Alternatives considered.** Rolling the player features forward match by match: the models would read the unplayed matches as absences, and the chance of playing would fade over the season. Multiplying the points of the next round by the matches left: it ignores the opponents and the home matches still to play.
 
**Consequences.**
 
- The projection keeps today's form for the whole season: it sees neither injuries nor transfers ahead, and players new to Serie A, with no history, are undervalued.
- About 11,000 rows at the January auction (600 players, 19 matches), predicted in a few seconds.

## 2026-12-23 · Best lineup as an integer program with PuLP and HiGHS
 
**Context.** Given the roster of a fantasy team, Mister must choose the eleven starters with the highest expected points in an allowed formation. Rosters are not stored, so the user sends the roster with every request.
 
**Decision.**
 
- Request: the roster as player keys; optionally roles that replace ours, the allowed formations (default the seven of classic fantasy football: 3-4-3, 3-5-2, 4-3-3, 4-4-2, 4-5-1, 5-3-2, 5-4-1), players that must start (`locked`) or must not play (`excluded`), and the most starters from one team.
- Model: a binary variable per player and per formation; exactly one formation; for each role, the players picked equal the slots of the chosen formation; locked players are picked; the starters of each team stay under the cap. The objective is the sum of the expected points, computed with each player's role.
- PuLP 4 models the problem and HiGHS solves it (`pulp[highs]`): PuLP 4 ships without a solver, and HiGHS is open source with wheels for Windows, Linux and macOS.
- The solver sits behind an outbound port, `LineupSolver`; the `BuildLineup` use case checks the request, applies the roles given by the user, computes the expected points, and orders starters and bench by role and expected points.
- Requests that cannot be answered get a 422 naming the players involved: no prediction for the next round, not in the roster, both locked and excluded, no role, or no allowed formation that can be filled.
 
**Alternatives considered.** Taking the best players of each role for every formation is exact as long as the only constraint is the formation, and stops being so with locked players and a cap per team, or with later constraints such as players of the same match. The integer program keeps one model for every constraint. The tests compare it with an exhaustive search on small random rosters.
 
**Consequences.** A lineup takes a few milliseconds. A new constraint is one more line in the model. The bench is ordered by role and expected points, not optimised for substitutions.
 
## 2026-12-21 · Use cases as inbound ports
 
**Context.** The application layer had only outbound ports (`ForecastRepository`, `ModelCatalog`); the API built and called two concrete services. The next features (lineup, auction, similar players) each add an operation, and the API should not depend on how any of them is implemented.
 
**Decision.**
 
- `mister/application/ports/inbound.py`: one abstract use case per operation, each with a single `execute` method, `RankNextRound`, `GetPlayerForecast` and `ListChampionModels`, with their input and output types (`RoundQuery`, `PlayerPoints`, `RoundPoints`).
- `mister/application/ports/outbound.py`: the existing repository ports.
- `mister/application/use_cases/`: the services that implement the use cases on top of the outbound ports and the ScoreEngine.
- `mister/application/errors.py`: `DataUnavailableError` and `PlayerNotFoundError`, shared by use cases and adapters.
- `create_app` receives the use cases; `main.py` is the composition root that builds adapters, use cases and API.
 
**Consequences.** The API only turns HTTP parameters into a query and the answer into JSON; a test checks it against a stub use case. Each new feature adds a use case next to the others, without touching the existing ones.

## 2026-12-21 · PostgreSQL on Neon, embedded PostgreSQL for tests
 
**Context.** The decision of 7 December puts operational data in PostgreSQL and has the API only read predictions computed in batch. The first endpoints still read the pipeline files.
 
**Decision.**
 
- Hosting: Neon (Lakebase Postgres), free plan, region Europe (Frankfurt), chosen over Supabase and Aiven because an idle database scales to zero and wakes on the next query instead of being paused. Two branches of one project: `main` for production, `test` for development. Each environment reads a single `DATABASE_URL`.
- Tables: `teams`, `players` (latest team), `prediction_runs` (season, round, creation time), `predictions` (one row per player and run) and `run_models` (the champion of each target used in the run). SQLAlchemy Core defines them and writes the queries.
- A `publish` DVC stage, after `score`, writes a new run in one transaction: teams and players are upserted, the predictions and models of the run are inserted. Earlier runs are kept, so the history of predictions stays available for monitoring.
- `PostgresForecastRepository` and `PostgresModelCatalog` implement the existing ports and serve the latest run. `main.py` uses them when `DATABASE_URL` is set, and the files otherwise; services and API are unchanged.
- Tests start an embedded PostgreSQL 17 (`pgembed`, binaries in the pip package, no Docker) once per session, in a fixed folder of the system temporary directory, and each test works in its own schema, created and dropped around it. They never read `DATABASE_URL`, so they cannot reach Neon, and CI runs them the same way.
 
**Alternatives considered.** SQLite in memory for tests, like H2 in Java: discarded because it is a different database (no schemas, different time zones and upserts), so a test could pass on it and fail on PostgreSQL. Testcontainers: discarded because it needs Docker.
 
**Consequences.**
 
- The first test run on a machine takes about 12 seconds to initialise PostgreSQL; later runs reuse the folder.
- The pipeline needs `DATABASE_URL` to publish; the earlier stages do not.
- Every publication adds about 600 prediction rows; a season stays far below the 1 GB of the free plan.

## 2026-12-21 · Application core and first endpoints
 
**Context.** The pipeline writes the predictions of the next round to files; the application must serve them, and later the lineup and auction advice, without depending on how or where they are stored.
 
**Decision.**
 
- Domain (`mister/domain`): plain data classes for a player's forecast, a round and a model in use, next to the ScoreEngine. No framework and no storage code.
- Application (`mister/application`): two ports as abstract base classes, `ForecastRepository` (the forecasts of the next round) and `ModelCatalog` (the models in use), and two services. The prediction service computes the expected points with the ScoreEngine, ranks the players, and filters them by team and by part of the name, ignoring case and accents. Missing data is a `DataUnavailableError`, an unknown player a `PlayerNotFoundError`.
- Outbound adapters: a Parquet repository over `data/processed/scores.parquet` and a catalog over `reports/train.json`. The catalog reads the training report rather than the MLflow registry, because the report travels with the code and the registry is local to the machine that trained.
- Inbound adapter: FastAPI, built by `create_app` from the two ports, with the adapters wired in one place (`mister/adapters/inbound/main.py`). Endpoints: `/health`, `/predictions` (filters `team`, `player`, `limit`), `/predictions/{player_key}`, `/models`. Missing data answers 503, an unknown player 404.
 
**Consequences.**
 
- Services and API are tested with in-memory fakes of the ports, the adapters on the outputs of the synthetic pipeline.
- The Parquet repository is temporary: the PostgreSQL adapter replaces it in `main.py` only, as decided on 7 December.

## 2026-12-19 · Validation of the raw data with Great Expectations
 
**Context.** The cleaning stage tolerates and counts many anomalies of the GOAL API data (repeated goals, duplicate matches, unknown scorers), but it would also accept data broken in ways that make every later result wrong, such as a team playing itself, an unreadable date or an impossible score, without stopping.
 
**Decision.** A `validate` stage runs before `clean` and checks the raw data with Great Expectations (GX Core, ephemeral context: the expectations live in the code, versioned with Git). The raw JSON and CSV files are flattened into five tables: matches, lineup entries, starters per team, events and DataHub results.
 
- Critical expectations stop the pipeline: identifiers, season, round, kickoff and teams present and readable; home and away team different; round between 1 and 38; goals between 0 and 15; lineup sides home or away; readable DataHub dates and valid goals.
- Other expectations are warnings, with a tolerance (`mostly`) where the source is known to be imperfect: one match per pair of teams and season (the source lists a few matches twice, with different identifiers), goal events consistent with the final score, unique identifiers, finished status, score present, kickoff within its season, 11 starters per team, readable event minutes, known card and lineup types.
- `reports/validation.json` records, for every expectation, whether it passed and the share of unexpected rows; `clean` depends on it, so it runs only after a successful validation.
 
**Result** (2,050 raw matches, 98,945 lineup entries, 32,879 events, 4,180 DataHub results). Every critical expectation passes. Three warnings: 0.98% of the matches belong to a pair of teams listed twice in a season (the 10 duplicates that cleaning removes, counted with both copies), 0.39% have goal events that disagree with the final score (8 raw matches, 6 after removing duplicates), and 1 event in 32,879 has an unreadable minute. The match identifiers are unique: duplicates cannot be found by identifier.
 
**Consequences.**
 
- Broken data stops the pipeline at the first stage, with the name of the failed expectation, instead of producing plausible but wrong models.
- Known anomalies stay visible as warnings without blocking every run. The duplicates are close to the 1% tolerance: a few more would make that expectation fail, still as a warning, which is the signal to look at the source again.
- Great Expectations is a large dependency, which makes the installation, also in CI, slower.

## 2026-12-19 · Point-in-time and behavioral tests
 
**Context.** Unit tests checked each function on hand-made examples. Two risks were not covered: a feature that looks at the match it predicts or at a later one, which would inflate every score without any visible error, and models that score well on average but behave against common sense on single players.
 
**Decision.**
 
- A point-in-time test rebuilds the Elo ratings, snapshots and features on the synthetic data, then changes every match from a cutoff onwards (results, goals, minutes, cards, missing players) and rebuilds again. The features and pre-match ratings of every row up to the cutoff, the cutoff match included, must be identical. A second check removes the later matches and expects the same rows. Removing the `shift` from the player form, the team context or the last red card, on purpose, makes the test fail.
- Behavioral tests, in the style of CheckList, train the production model classes on the synthetic data:
  - minimum functionality: players who never played get a much lower chance of playing (0.14 against 0.87 for regulars) and almost no expected goals; probabilities stay between 0 and 1;
  - invariance: identifiers (player, match, teams) and row order do not change the predictions of any champion;
  - direction: full recent form raises the chance of playing (0.83 against 0.23), a stronger opponent lowers the expected goals, a better scoring record raises them, more recent bookings raise the chance of a yellow card.
- Directional checks compare average predictions over all rows rather than single rows, because tree models are not monotonic in each feature.
 
**Consequences.**
 
- A future change that leaks information from the future, or that makes a model react the wrong way, fails in CI.
- The behavioral tests run on models trained on synthetic data, with the same classes and code as production; on the real data the opponent effect is small (feature ablation), so the directional checks are not repeated there.

## 2026-12-19 · Synthetic test data and continuous integration
 
**Context.** The GOAL API data cannot leave the private DVC remote, so an automatic check on GitHub has no data to work on. The unit tests covered each stage alone, not whether the stages fit together.
 
**Decision.**
 
- A test helper (`tests/synthetic_data.py`) writes synthetic raw data in the format of the real sources: GOAL API rounds with lineups, substitutions, goals, assists and cards, DataHub results and the fixtures of the next round. It simulates 6 invented teams over 6 seasons of 10 rounds, with team strengths, player roles, goal and assist rates, chances of starting and of being booked, and one transfer per team each season. The same seed gives the same data. It belongs to the tests, not to the package: the project is meant to run on its own data, and the generator only serves the checks.
- An end-to-end test generates the data in a temporary folder and runs every stage in order, from `clean` to `score`, with fewer LightGBM trees and a temporary MLflow store; it takes about 15 seconds.
- A GitHub Actions workflow runs Ruff (lint and format check) and every test on each pull request and on pushes to `main` and to the milestone branches, with the exact versions of `uv.lock`.
 
**Consequences.**
 
- Every change is checked on GitHub without access to the real data.
- The synthetic data proves that the stages work and fit together, not that the models are good: its scores say nothing about the real data. The Poisson regression, for example, is unstable on its 6,000 rows.
- The DVC pipeline itself (`dvc repro`) still runs only where the data is available.

## 2026-12-13 · Expected fantasy score: fixed base vote and league rules as input
 
**Context.** The fantasy score of a player is the newspaper vote plus bonuses and penalties. The data has no newspaper votes and does not say who is a goalkeeper.
 
**Decision.**
 
- The ScoreEngine is domain code (`mister/domain/scoring.py`), with no dependency on pandas or storage. The expected score is the chance of playing times a fixed base vote, plus the expected bonuses and penalties: P(plays) × 6 + 3 × E[goals] + 1 × E[assists] − 0.5 × P(yellow) − 1 × P(red).
- Goalkeepers also lose 1 point per expected goal conceded, weighted by their chance of playing. The expected goals conceded by a team are the expected goals of the opposing players.
- The role comes from the user's squad, with the letters of the official list (P, D, C, A). The pipeline stage `score` computes the score both as an outfield player and as a goalkeeper; the application picks one by role.
- Bonuses and penalties are a `ScoringRules` input with the classic values as defaults, set in `params.yaml` under `scoring`, because every league has its own.
- The expected score if the player plays (the expected score divided by the chance of playing) is also available, for choosing between starters and bench.
 
**Result** (round 16 of 2026/27). Expected goals conceded per team 1.34, half of the 2.68 expected goals per match; 5.69 expected points for players with at least 80% chance of playing; best player 7.22.
 
**Consequences.**
 
- Two players who play without bonuses are worth the same: the expected score ranks players by how likely they are to play and to score, not by how well they play.
- A model of the newspaper vote would need a source of votes, which is not available for free.

## 2026-12-13 · Batch predictions for the next round
 
**Context.** The application needs, for every player, the five predictions for the next round. The download commands only fetched finished rounds, and the features were built only for matches already played.
 
**Decision.**
 
- A `fixtures` download command saves the next round: the first round with more matches to play than played, so a single postponed match does not hold back the round. It costs about 15 GOAL API requests.
- The matches to play are appended to the history with no result, and the same snapshot and feature code runs on them. Every feature uses only earlier matches, so a missing result changes nothing; the roster is the one of the last 10 matches, as in training; the pre-match Elo is the current rating plus the home advantage.
- A `predict` stage loads the champion of each target from the registry and writes `data/processed/predictions.parquet`, one row per roster player, with the versions of the champions in `reports/predictions.json`.
 
**Result** (round 16 of 2026/27). 604 players in 10 matches. The averages match the training data: chance of playing 0.497 (0.49 in the history), yellow card 5.5%, red card 0.25%, and 2.68 expected goals per match, in line with the Serie A average.
 
**Consequences.**
 
- Feature code is shared between training and prediction, so the two cannot drift apart.
- Fixtures already played are dropped; a stale fixtures file stops the stage with a message instead of predicting old matches.
- Predictions use the latest Elo ratings without the regression applied at the start of a season, so the first round of a new season needs the ratings regressed first.
 
## 2026-12-13 · Model registry: champion and challenger per target
 
**Context.** The evaluation picks a model per target on the walk-forward folds, but the production models must be trained on every match played, stored, versioned and replaced only when a better one is available.
 
**Decision.** A `train` stage:
 
- chooses the model of each target from `reports/evaluation.json`: the simplest model within 0.5 points of skill from the best (`registry.skill_tolerance`), in the order baseline, linear, LightGBM; the constant is only the reference. With the current scores the choice matches the entry on assists and cards;
- trains it on every match played, including the current season (126,152 rows, 2021/22–2026/27), and saves it to `models/<target>.joblib`, versioned with DVC;
- registers it in the MLflow Model Registry as `mister-<target>` with the alias `challenger`, and moves the alias `champion` to it if its walk-forward skill is at least the champion's. The skill is stored as a tag of each version, so later versions are compared with it;
- writes the choice, the version and the promotion to `reports/train.json`.
 
Models are registered as MLflow pyfunc models, so every model, from LightGBM to the constant rate for red cards, is loaded the same way: `models:/mister-<target>@champion`.
 
**Consequences.**
 
- Predictions always use the champion; a worse model can be registered but never replaces it.
- The registry lives in the local MLflow store, like the runs: another machine rebuilds it with `dvc repro`, and the version numbers can differ between machines.
- Promotion compares walk-forward skills, so it is only meaningful while the evaluation protocol stays the same; a change to the protocol needs a new comparison of the current champion.

## 2026-12-13 · Feature-group ablation: recent form carries the models
 
**Context.** The 39 features are split into six groups: recent form (last 3, 5 and 10 matches, last match, days since the last match played), current season totals, career rates, team (Elo, recent goals), opponent (Elo, recent goals, Elo difference) and context (home, first rounds of the season). The production model of each target is retrained on the same folds without one group at a time (stage `ablation`, `reports/ablation.json`).
 
**Result** (change in skill without each group, four test seasons).
 
| Group | Plays | Goals | Assists | Yellow |
|---|---|---|---|---|
| all features (skill) | 51.3% | 22.2% | 15.2% | 3.9% |
| form | −17.2 | −2.8 | −3.2 | −4.6 |
| career | −0.1 | −2.0 | −1.2 | 0.0 |
| season | −0.6 | −0.3 | −0.1 | −0.1 |
| team | −0.1 | +0.1 | −0.2 | 0.0 |
| opponent | 0.0 | −0.1 | −0.2 | 0.0 |
| context | 0.0 | −0.2 | −0.1 | 0.0 |
 
**Findings.**
 
- Recent form carries every model: without it, whether a player plays loses a third of its skill, and the yellow card model falls below the constant.
- Career rates matter only for goals and assists, where they separate scorers from the rest.
- Team and opponent strength barely change the predictions (at most 0.2 points), although the Elo ratings rank the teams well. Per player, the noise of a single match hides the effect of the opponent.
- Groups are removed one at a time, so groups that describe the same history (form, season, career) partly replace each other: a small drop means redundant, not useless.
 
**Decision.** All features are kept: none makes the models worse, and the team and opponent context is needed later to explain the predictions to the user. The ablation is a pipeline stage, so it is repeated whenever the features change.
 
**Consequences.** More gains are expected from new information about the player than from more team context: the playing position is the missing signal for goals, assists and cards.

## 2026-12-13 · Assists and cards: one model per target, chosen on the folds
 
**Context.** The fantasy score also needs expected assists and the chance of a yellow and of a red card. The outcomes were already in the table, so the walk-forward evaluation was extended from two to five targets: yes/no targets (plays, yellow, red) are scored with the Brier score and the calibration error, counts (goals, assists) with the mean Poisson deviance.
 
**Baselines.** Assists use the shrunk career rate times recent minutes, as goals do. Cards use the league rate per appearance times the share of the last 10 matches played. A first baseline for yellow cards, the share of the last 10 matches with a yellow, was 5.6% worse than the constant: with no shrinkage, 2 yellows in 10 matches become a 20% chance.
 
**Result** (four test seasons, 2022/23–2025/26).
 
| Target | Model | Score | Skill | Calibration error |
|---|---|---|---|---|
| assists | rate × minutes | 0.1776 | 11.6% | – |
| assists | Poisson | 0.1717 | 14.6% | – |
| assists | LightGBM | 0.1705 | 15.2% | – |
| yellow | rate × played | 0.0521 | 2.4% | 0.012 |
| yellow | logistic | 0.0514 | 3.9% | 0.007 |
| yellow | LightGBM | 0.0518 | 3.1% | 0.012 |
| red | rate × played | 0.00263 | 0.1% | 0.001 |
| red | logistic | 0.00263 | 0.1% | 0.001 |
| red | LightGBM | 0.00264 | −0.3% | 0.003 |
 
**Decision.** The production model is chosen per target, as the best score on the folds:
 
| Target | Model |
|---|---|
| plays, goals, assists | LightGBM |
| yellow card | logistic regression |
| red card | league rate per appearance × chance of playing |
 
**Consequences.**
 
- Cards are barely predictable from the current features: most of the skill on yellows comes from whether the player plays. Role, referee and opponent style are the missing signals.
- Red cards (about 0.26% of the rows) are not predictable at all: a constant rate per appearance is the honest model, and no learned model is kept for them.
- The model registry (#24) promotes the best model of each target, so the choice above is applied automatically and revised when new seasons change the scores.

## 2026-12-13 · First models: linear and gradient boosted trees, with stable features
 
**Context.** The plan of 07/12 required a baseline, a linear model and gradient boosted trees on the same folds. The first runs exposed two problems. Career totals (minutes, matches, goals, assists) grow every season, so the test season always lies outside the range seen in training; with them, the calibration error of the logistic model rose from about 0.02 to 0.11 in a simulation. And the per-90 career rates of players with very few minutes reached 45 assists and 22.5 goals per 90: the Poisson regression turned them into predictions up to 20,035 goals in the 2024 fold and was 144% worse than the constant (notebook `2.1-vl-poisson-diagnosis`).
 
**Decision.**
 
- Career totals stay in the table for the baselines and the analysis, but are not model features.
- Per-90 career rates are shrunk toward zero with 900 phantom minutes, `total / (minutes + 900) * 90`, and are 0 for players who never played. The prior is `snapshots.rate_prior_minutes` in `params.yaml`.
- Models: logistic regression and Poisson regression (median imputation with missing-value indicators, standardization), and LightGBM with a binary and a Poisson objective. The LightGBM hyperparameters are in `params.yaml` and logged to MLflow; they are not tuned yet.
- Whether a player plays is also scored with the expected calibration error (10 bins), because its probability feeds the expected points directly.
 
**Result** (four test seasons, 2022/23–2025/26).
 
| Target | Model | Score | Skill | Calibration error |
|---|---|---|---|---|
| plays | recent form | 0.1553 | 38.0% | 0.057 |
| plays | logistic | 0.1239 | 50.5% | 0.009 |
| plays | LightGBM | 0.1218 | 51.3% | 0.010 |
| goals | rate × minutes | 0.2116 | 18.9% | – |
| goals | Poisson | 0.2079 | 20.4% | – |
| goals | LightGBM | 0.2033 | 22.2% | – |
 
**Consequences.** LightGBM is the best model for both targets and goes forward, confirming the choice of 07/12; the linear models stay as a reference. The gap to the linear models is small (0.8 points of skill for playing, 1.8 for goals), so tuning is expected to bring little. The model for playing needs no separate calibration step for now.

## 2026-12-13 · Evaluation protocol and experiment tracking
 
**Context.** The models predict the future from the past, so a random split would let them learn from matches played after the ones they predict. The two targets are a yes/no event (whether a player plays) and a count that is zero most of the time (goals).
 
**Decision.** Walk-forward validation by season: each test season from 2022/23 to 2025/26 is predicted by models trained on every earlier season only, as in production. Whether a player plays is scored with the Brier score; goals with the mean Poisson deviance, since the mean absolute error would reward a model that always predicts zero. Every model is compared with a constant forecast (the training mean) through a skill score, and with a simple baseline: the share of the last 10 matches played, and goals per 90 minutes times recent minutes. The goal rate is shrunk towards the league average with the weight of 900 minutes of play: without it, players with few minutes get extreme rates (1 goal in 10 minutes is 9 goals per 90) and the baseline is 12% worse than the constant. Runs are tracked with MLflow on a local SQLite store until a shared server is available; the summary of every model goes to `reports/evaluation.json` as a DVC metric.
 
**Result.** Baselines on the four test seasons: 38% better than the constant for whether a player plays (Brier 0.155 vs 0.250), 19% better for goals (Poisson deviance 0.212 vs 0.261).
 
**Consequences.** The current season is kept out of the evaluation: it is incomplete and it is the season the models will be monitored on. A model is worth keeping only if it beats the baseline on the same folds.

## 2026-12-13 · Player rows: the team roster, not the matchday squad
 
**Context.** Predictions are made before a round, when the matchday squads are not known yet. A model trained only on called-up players learns the probability of playing given the call-up, and overestimates injured or excluded players at prediction time.
 
**Decision.** Each team match has one row per player of the team's roster at that moment: every player listed in the team's matchday squad in its previous 10 matches, unless he has been listed by another team since. Players not called up stay in the roster with `played = False`. A player's first call-up is not a row (no history to predict from: cold start, handled separately). The call-up is stored as an outcome (`listed`) but never used as a feature, so a second model can use it later, once squads are announced.
 
**Consequences.** All player features are computed from earlier matches only (form over the last 3, 5 and 10 team matches, season and career totals, last match, days since the last appearance). The roster window is a parameter in `params.yaml`.

## 2026-12-13 · Elo hyperparameters

**Context.** The team ratings follow the World Football Elo rules (home advantage, goal-difference multiplier), the Elo variant with the best predictive power for football in published comparisons. Three hyperparameters remain: K (how much each match moves the ratings), the home advantage and the regression towards the mean between seasons.

**Experiment.** 18 DVC experiments (K 10–40, regression 0–0.5, home advantage 20–80), scored with the Brier score of the expected home result on 2,040 matches.

**Decision.** K = 20, home advantage 30, regression 0.2: Brier 0.1479, 18.7% better than a constant forecast.

- K = 20 is the value suggested in the literature and used by public club ratings. The error surface is flat between K 10–20 and regression 0.1–0.2 (differences below 0.0003, within noise) and gets worse with K above 30 or with regression 0 or 0.5.
- The home advantage is the clearest effect: 80 points is 0.002 worse than the minimum, which is flat between 30 and 40. 30 is also the value implied by the data: the home side scores 0.542 on average, i.e. 400·log10(0.542/0.458) ≈ 30 points. It is far below the 100 points used for national teams and within the 40–73 points estimated for European club competitions.

**Consequences.** Long-term team strength predicts match results better than recent form: the slow reaction of the ratings is a feature, not a defect. The score obtained is in line with published Elo forecasts for club football (mean squared error 0.147–0.150). The hyperparameters were chosen on the same matches used to report the score; the walk-forward evaluation of the models will tune them on past seasons only.

**References.** Hvattum & Arntzen, *Using ELO ratings for match result prediction in association football*, International Journal of Forecasting 26(3), 2010. Lasek, Szlávik & Bhulai, *The predictive power of ranking systems in association football*, International Journal of Applied Pattern Recognition 1(1), 2013. *Match forecasts in UEFA club competitions: Elo ratings versus Transfermarkt valuations*, arXiv:2609.21674. World Football Elo Ratings, eloratings.net.

## 2026-12-13 · Architecture: data pipeline and hexagonal application
 
**Context.** The project has two parts with different needs. The offline part turns raw data into features, models and batch predictions, and must be reproducible step by step. The online part answers user requests (predictions, best lineup, auction prices) and must stay independent of where data and models are stored.
 
**Decision.** The offline part follows the Cookiecutter Data Science layout: each step is a module in `mister/` (`dataset`, `clean`, `elo`, …) run as a DVC stage declared in `dvc.yaml`, with parameters in `params.yaml`. The online part follows a light hexagonal architecture: business rules in `mister/domain`, use cases and ports (abstract base classes) in `mister/application`, implementations in `mister/adapters` (inbound: API and MCP server; outbound: database, model store, data sources).
 
**Consequences.** Knowledge needed by both parts lives in `mister/domain` and is imported by the pipeline too (for example the canonical team names). The application reads what the pipeline produces only through outbound adapters, so storage can change without touching the use cases.

**Decision.** All match statistics from 2021/22 onwards (lineups, minutes, goals, assists, cards) come from the live source only. Team results before 2021/22 keep coming from the results dataset, used only to warm up the team ratings. The historical player source stays versioned and is used only for what the live source lacks or to check it: the previous-career history of players new to the league, static player attributes, and cross-source data-quality checks. Player matching becomes an enrichment step: an unmatched player loses only those extra attributes.

## 2026-12-09 · Match history from a single source
 
**Context.** The history came from one source and the current season from another, so players had to be matched across sources every season, and the historical source had paused its updates.
 
**Spike** (notebook `1.3-vl-goal-api-history`). The live source covers every season of the training window with the same detail as the current one: complete rounds, full lineups with stable player keys, goals consistent with the final score, assists, cards and substitutions.
 
**Decision.** All match statistics from 2021/22 onwards (lineups, minutes, goals, assists, cards) come from the live source only. Team results before 2021/22 keep coming from the results dataset, used only to warm up the team ratings. The historical player source stays versioned and is used only for what the live source lacks or to check it: the previous-career history of players new to the league, static player attributes, and cross-source data-quality checks. Player matching becomes an enrichment step: an unmatched player loses only those extra attributes.
 
**Rationale.** With two sources, the model would be trained on statistics counted by one provider and fed at prediction time with statistics counted by another. Differences in definitions (what counts as an assist, how minutes are rounded) would create a training–serving skew that offline evaluation cannot detect, since it uses the training source too. A single source keeps training and serving consistent.
 
**Constraints.** The history is downloaded once and incrementally: matches already on disk are skipped and each run stops below a daily request threshold, so the free quota is never exceeded. After the backfill, each round costs about a dozen requests.
 
**Alternatives considered.** Keeping the historical source and querying the live source only for missing data: discarded because it saves only the one-off backfill while keeping cross-source matching and the training–serving skew. Player market value as a feature: discarded because it reflects transfer-market and budget dynamics more than on-pitch performance.
 
**Open points.** Player role and age need an extra request per match: decided when features are built. Whether previous-career features improve predictions for newcomers is tested when features are built.

## 2026-12-08 · Data versioning: DVC with a private S3-compatible remote
 
**Context.** The planned platform for the DVC remote and experiment tracking was closed to new registrations at the time of this decision. The raw data cannot be published: one source has no license that allows redistribution, and the repository is public.
 
**Decision.** Raw data is versioned with DVC. Git keeps only the hashes; the data is stored in a private bucket on Backblaze B2, which is S3-compatible and free up to 10 GB. Credentials stay in the local DVC configuration and never reach Git. Experiment tracking runs locally for now.
 
**Alternatives considered.** An all-in-one MLOps platform with a free hosted tier was evaluated and discarded: it would replace both the data versioning and the experiment tracking tools with its own, instead of only providing storage for them.
 
**Consequences.** Switching to another remote changes only the remote URL, not the code or the history. Anyone without access to the bucket can rebuild the raw data from the original sources with the download commands.

## 2026-12-08 · Player matching across sources: automatic and periodically refreshed

**Context.** The historical source and the current-season source identify players with different ids and spellings. The link must survive from one season to the next without manual work.

**Spike** (notebook `1.2-vl-player-matching`). Candidates are searched first among the players of the previous Serie A season; teams are mapped between sources automatically; players are linked by club and shirt number, then by exact name, then by weaker name rules only within the same club. About 97.6% of the players with a history were matched unambiguously, above the 95% target. Almost all unmatched players are newcomers or youth players with no history; the few real failures come from special letters lost during normalization and from abbreviated names.

**Decision.** Go. Matching becomes a pipeline step that runs without manual intervention:

- special letters are transliterated before names are compared;
- links already found are kept, so each run only matches new players;
- unmatched players never block the pipeline: they are treated as newcomers;
- the historical source is checked every two weeks; when a new version is published, it is downloaded and versioned, unmatched players are matched again, weaker links are replaced by stronger ones, and conflicts are reported instead of being applied;
- the match rate is monitored.

**Note.** At the time of this decision, Transfermarkt Datasets states that its updates are paused. The periodic check costs nothing when nothing changes and picks up new versions automatically if updates resume.



## 2026-12-07 · Model family: gradient boosted trees

**Decision.** Gradient boosted trees for all five predictions, with a binary objective for the chance of playing and of being booked, and a Poisson objective for goals and assists.

**Rationale.** The data is tabular. On medium-sized tabular data, tree-based ensembles consistently outperform deep learning (Grinsztajn et al., NeurIPS 2022; Shwartz-Ziv & Armon, Information Fusion 2022), and efficient implementations train fast enough to retrain after every round (Ke et al., NeurIPS 2017). They handle missing values and can explain individual predictions.

**To be validated in M2.** A moving-average baseline, a linear model and gradient boosted trees are compared on the same chronological splits.


## 2026-12-07 · PostgreSQL for operational data

**Context.** The application keeps state that changes while it runs: players and teams with their ids in each source, predictions per round, the ingestion log and the monitoring metrics.

**Decision.** Operational data lives in PostgreSQL. Raw data, training sets and models stay as files versioned with DVC, because reproducibility requires restoring them exactly as they were.

**Consequences.**

- The application core accesses the database only through repository ports.
- The database runs as a container next to the application; deployment needs a hosted database.
- No user data is stored: there are no user accounts, and squads and budgets are sent with each request and discarded after the answer.



## 2026-12-05 · Live data source: GOAL API instead of API-Football

**Context.** Predictions must be made on the current season, which neither Transfermarkt Datasets nor DataHub covers.

**Tested.**

- **API-Football, free plan:** requests for the current season fail with *"Free plans do not have access to this season, try from 2022 to 2024."*, so it was rejected.
- **GOAL API, free plan** (notebook `1.1-vl-goal-api-test`): the current season is available, with complete lineups, goals with assists, cards and substitutions; the free quota is enough for an update after every round.

**Decision.** GOAL API is the source for the current season.

**Consequences.**

- Players must be matched between the historical source and GOAL API: see the entry of 08/12.
- Minutes played are reconstructed from lineups and substitutions.
- **Terms of use:** GOAL API grants no license on the underlying data, and fantasy sports "may require additional licenses from the relevant rights holders". This is an academic, non-commercial project: the data is kept private and never redistributed, as stated in the Dataset Card.


## 2026-12-05 · Training window: the five-substitution era

**Context.** The historical data covers many Serie A seasons, but older seasons reflect a different game.

**Evidence** (notebook `1.0-vl-data-check`): the share of called-up players who take the field rises from 0.63 to 0.67–0.68 from 2020/21, consistent with the five-substitution rule. Older seasons would underestimate the chance of playing for bench players.

**Decision.** Train on the seasons from 2021/22 onwards. Older team results are used only to warm up the team strength ratings.


## 2026-12-05 · Process: milestone branches

**Decision.** Work branches are merged through pull requests into `milestones/milestone-N`; at the end of each milestone, the milestone branch is merged into `main`.