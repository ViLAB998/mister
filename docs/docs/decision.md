# Decision log

Each entry records a decision, why it was taken and what it changes. Newest first.

## 2026-12-13 · Architecture: data pipeline and hexagonal application
 
**Context.** The project has two parts with different needs. The offline part turns raw data into features, models and batch predictions, and must be reproducible step by step. The online part answers user requests (predictions, best lineup, auction prices) and must stay independent of where data and models are stored.
 
**Decision.** The offline part follows the Cookiecutter Data Science layout: each step is a module in `mister/` (`dataset`, `clean`, `elo`, …) run as a DVC stage declared in `dvc.yaml`, with parameters in `params.yaml`. The online part follows a light hexagonal architecture: business rules in `mister/domain`, use cases and ports (abstract base classes) in `mister/application`, implementations in `mister/adapters` (inbound: API and MCP server; outbound: database, model store, data sources).
 
**Consequences.** Knowledge needed by both parts lives in `mister/domain` and is imported by the pipeline too (for example the canonical team names). The application reads what the pipeline produces only through outbound adapters, so storage can change without touching the use cases.

**Decision.** All match statistics from 2021/22 onwards (lineups, minutes, goals, assists, cards) come from the live source only. Team results before 2021/22 keep coming from the results dataset, used only to warm up the team ratings. The historical player source stays versioned and is used only for what the live source lacks or to check it: the previous-career history of players new to the league, static player attributes, and cross-source data-quality checks. Player matching becomes an enrichment step: an unmatched player loses only those extra attributes.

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

---

## 2026-12-07 · Model family: gradient boosted trees

**Decision.** Gradient boosted trees for all five predictions, with a binary objective for the chance of playing and of being booked, and a Poisson objective for goals and assists.

**Rationale.** The data is tabular. On medium-sized tabular data, tree-based ensembles consistently outperform deep learning (Grinsztajn et al., NeurIPS 2022; Shwartz-Ziv & Armon, Information Fusion 2022), and efficient implementations train fast enough to retrain after every round (Ke et al., NeurIPS 2017). They handle missing values and can explain individual predictions.

**To be validated in M2.** A moving-average baseline, a linear model and gradient boosted trees are compared on the same chronological splits.

---

## 2026-12-07 · PostgreSQL for operational data

**Context.** The application keeps state that changes while it runs: players and teams with their ids in each source, predictions per round, the ingestion log and the monitoring metrics.

**Decision.** Operational data lives in PostgreSQL. Raw data, training sets and models stay as files versioned with DVC, because reproducibility requires restoring them exactly as they were.

**Consequences.**

- The application core accesses the database only through repository ports.
- The database runs as a container next to the application; deployment needs a hosted database.
- No user data is stored: there are no user accounts, and squads and budgets are sent with each request and discarded after the answer.

---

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

---

## 2026-12-05 · Training window: the five-substitution era

**Context.** The historical data covers many Serie A seasons, but older seasons reflect a different game.

**Evidence** (notebook `1.0-vl-data-check`): the share of called-up players who take the field rises from 0.63 to 0.67–0.68 from 2020/21, consistent with the five-substitution rule. Older seasons would underestimate the chance of playing for bench players.

**Decision.** Train on the seasons from 2021/22 onwards. Older team results are used only to warm up the team strength ratings.

---

## 2026-12-05 · Process: milestone branches

**Decision.** Work branches are merged through pull requests into `milestones/milestone-N`; at the end of each milestone, the milestone branch is merged into `main`.