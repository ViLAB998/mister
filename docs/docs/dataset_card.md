# Dataset Card

## Summary

The Mister dataset holds Serie A match statistics at player level, built to predict, before each round, whether a player takes the field and how many goals, assists, yellow and red cards he collects. It is assembled from three sources, versioned with DVC and kept in a private bucket: it is not published with the project, because the main source grants no right to redistribute its data.

| | |
| --- | --- |
| League | Serie A (Italy), men's first division |
| Seasons with player statistics | 2021/22 to 2025/26, complete, and 2026/27 up to round 16 |
| Seasons with team results only | 2015/16 to 2025/26 |
| Unit of the modelling table | one player of a team's roster in one match |
| Size of the modelling table | 127,355 rows, 2,078 players, 39 features, 5 targets |
| Versioning | DVC, remote on Backblaze B2 (private) |
| Language of names | as written by the source, with accented letters |

## Sources

| Source | Content | Coverage | Size on disk | License or terms | Used by |
| --- | --- | --- | --- | --- | --- |
| [GOAL API](https://goal-api.com/) | per match: lineups with slots and team systems, goals with scorer and assist, cards, substitutions, team statistics; the fixtures still to play | 2021/22 to 2026/27, one JSON file per round, plus the fixtures of the next round and of the rest of the season | 206 files, about 79 MB; fixtures 33 KB | Terms of use grant no license on the data; fantasy sports may need licenses from the rights holders | every stage of the pipeline |
| [DataHub, Italian Serie A](https://datahub.io/core/italian-serie-a) | match results (date, teams, goals) | 2015/16 to 2025/26, one CSV per season | 11 files, 278 KB | Open Data Commons Public Domain Dedication and License (ODC-PDDL-1.0); data from football-data.co.uk | Elo warm-up before 2021/22, validation |
| [Transfermarkt Datasets](https://github.com/dcaribou/transfermarkt-datasets) | players, clubs, games, appearances | many leagues and seasons | 12 files, 241 MB | Repository released under CC0 1.0; the underlying data comes from transfermarkt.com, whose terms also apply | notebooks only (player matching spike, data checks); no stage of the pipeline |

The sources are downloaded with `mister/dataset.py` (`goal-api`, `fixtures`, `datahub`, `transfermarkt` commands). GOAL API is queried incrementally, below a daily request threshold, so that the free quota is never exceeded; rounds already on disk are skipped.

## Why these sources

- **One source for player statistics.** Training and prediction use statistics counted by the same provider, so differences in definitions (what is an assist, how minutes are rounded) cannot create a skew between training and serving. See the decision of 9 December.
- **Seasons from 2021/22.** From 2020/21 the share of listed players who take the field rises from 0.63 to 0.67–0.68, consistent with the five-substitution rule; older seasons would underestimate the chance of playing of bench players. See the decision of 5 December.
- **Older results only for the team ratings.** DataHub results from 2015/16 warm up the Elo ratings, so that team strength is meaningful from the first round of 2021/22.

## Structure

### Raw tables, as validated

`mister.validate` flattens the raw files into seven tables, one of them listing every round of each season up to the last one downloaded, and checks them with Great Expectations before anything else runs.

| Table | Rows | One row per |
| --- | ---: | --- |
| matches | 2,070 | match of GOAL API |
| rounds | 206 | round of a season, up to the last one downloaded |
| lineups | 99,891 | player or coach listed in a match |
| starters | 4,140 | team in a match |
| formations | 4,140 | team in a match, with its system |
| events | 33,230 | goal, card or substitution |
| datahub | 4,180 | DataHub result |

### Cleaned tables (`data/interim/`)

| Table | Content |
| --- | --- |
| `matches.parquet` | 2,060 matches: identifier, season, round, kickoff, teams, final score |
| `appearances.parquet` | 95,509 rows, one per listed player and match: team, opponent, home, player key and name, shirt number, started, played, minutes in and out, minutes, goals, penalty goals, own goals, assists, yellow card, sent off, team goals, goals conceded |
| `lineup_slots.parquet` | the slot of each starter in the team system |
| `team_stats.parquet` | team statistics of each match |
| `results_history.parquet` | DataHub results before 2021/22 |

### Derived tables

| Table | Content |
| --- | --- |
| `data/interim/team_elo.parquet`, `team_ratings.parquet` | Elo rating of each team before each match |
| `data/processed/roles.parquet` | fantasy role (P, D, C, A) of 667 players, from their slots in the last two seasons |
| `data/interim/player_snapshots.parquet` | 127,355 rows: every player of a team's recent roster (last 10 matches) for each match of that team, whether listed or not |
| `data/processed/features.parquet` | the snapshots with 39 point-in-time features and the 5 targets |

### Features and targets

The 39 features are known before the round starts:

- recent form over the last 3, 5 and 10 matches (starts, appearances, minutes, goals, assists, yellow cards);
- the last match (started, minutes, sent off) and the days since the last appearance;
- the season so far and career rates per 90 minutes, shrunk towards the mean with a prior of 900 minutes;
- team and opponent strength (Elo, expected result, recent goals for and against);
- home or away, and whether it is the first match of a new season.

| Target | Type |
| --- | --- |
| `played` | binary: the player takes the field (49.3% of the rows, 68.2% of the listed players) |
| `goals` | count |
| `assists` | count |
| `yellow_card` | binary: booked and not sent off |
| `sent_off` | binary |

Missing values are rare: `days_since_played` is missing for 14.1% of the rows (players with no previous appearance), the recent goals of the opponent for 0.16%.

### Splits

No fixed split is stored. Models are evaluated walk-forward by season: each test season from 2022/23 to 2025/26 is predicted by a model trained on the seasons before it (`evaluation` in `params.yaml`). The production models are trained on every complete round.

## Creation

| Stage | What it does | Report |
| --- | --- | --- |
| `validate` | critical expectations stop the pipeline (identifiers, readable dates, round 1–38, goals 0–15, different teams); the others are warnings with a tolerance | `reports/validation.json` |
| `clean` | removes duplicate matches, rebuilds minutes from lineups and substitutions, attaches goals, assists and cards to players | `reports/cleaning.json` |
| `roles` | derives the fantasy role from lineup slots | `reports/roles.json` |
| `elo` | team ratings, Brier skill 0.187 against a constant forecast | `reports/elo.json` |
| `snapshot` | one row per roster player and match, with outcomes | `reports/snapshots.json` |
| `features` | point-in-time features | `reports/features.json` |
| `backtest` | for every round of the current season, predictions of models trained on the earlier rounds only, compared with the outcomes | `reports/backtest.json` |

Labels come for free: they are what happened in the match.

## Known quality issues

From the latest run:

| Issue | Count | Treatment |
| --- | ---: | --- |
| matches listed twice with different identifiers | 10 | removed in `clean` |
| matches whose goal events disagree with the final score | 6 | kept and flagged |
| starters without a slot in the system | 2,728 | role taken from the other matches |
| substitutions that cannot be applied | 62 | dropped |
| cards to coaches | 186 | dropped |
| cards, goals or assists with an unknown player | 156, 27, 2 | dropped |
| starts with no role | 154 of 11,880 | player without a role |
| events with an unreadable minute | 1 of 33,230 | warning |

Until 25 December round 15 of 2026/27 was missing: it had never been downloaded, and the first check of the predictions round by round found the hole. Since then `validate` stops the pipeline when a round is missing (`rounds.no_round_missing`).

## Personal and sensitive information

The data names professional football players and links them to their public match events (appearances, goals, cards). It holds no contact details, health data or other sensitive information, and no data about the users of Mister: rosters and budgets are sent with each request and never stored.

Player names stay in the private data and in the predictions served by the API. They never appear in the reports committed to Git, which hold only aggregate counts.

## Bias and limitations

- **One league, one era.** Only men's Serie A from 2021/22: the models do not transfer to other leagues or to the rules before five substitutions.
- **Newcomers.** A player new to Serie A has no history in the dataset, so his first predictions rest on the team features and on shrunk career rates. Previous careers in other leagues (Transfermarkt) are future work.
- **Provider counting.** Assists, minutes and cards are counted as GOAL API counts them, which may differ from the official fantasy game.
- **No lineups before the match.** The dataset does not know injuries, suspensions announced late or probable lineups: the chance of playing comes from recent form only.
- **Absolute numbers change.** Every new round adds rows: the figures above refer to the latest run of the pipeline.

## Access and reproduction

The data is private. With access to the bucket, `dvc pull` restores it as it was at any commit. Without access, it can be rebuilt from the original sources with the download commands (a GOAL API key is needed) and `dvc repro`. The tests never use the real data: they run on synthetic data (`tests/synthetic_data.py`).

## Licensing of this dataset

Mister does not redistribute any of the data. The derived tables inherit the most restrictive terms among their sources, those of GOAL API: they are kept private and used only for this academic, non-commercial project.