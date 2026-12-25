# ML Canvas

Template: Machine Learning Canvas v1.2 (L. Dorard). The boxes are listed in the order of the template: the value proposition at the centre, the prediction side on the left, the learning side on the right.

## Value proposition

**Who:** a fantasy-football (*fantacalcio*) manager playing a Serie A league. **Problem:** every week they must pick the starting eleven from their squad, and during auctions they must spend a fixed budget well, with uncertain information on who will play and perform. **Value:** the best lineup for the next round and a fair price for every player at auction, based on calibrated predictions instead of gut feeling. Delivered through a REST API, an MCP server (usable from the manager's AI assistant) and a web GUI.

## Prediction task

For every player in a Serie A squad and the next round: **probability of playing** (binary classification), **expected goals** and **expected assists** (count regression), **probability of a yellow card** and **of a red card** (binary classification). Entity: player × match. Outcomes are observed at the end of the round. The predictions are combined into an **expected fantasy score** with the league's scoring rules: base rating, bonus for goals and assists, malus for cards.

## Decisions

The expected fantasy scores feed an integer linear program that selects the **best lineup** among the allowed formations. For the auction, the expected points over the remaining rounds are compared with those of a replacement player of the same role, and this value is converted into a **fair price** for the user's remaining budget. The manager always makes the final choice.

## Impact simulation

Before deployment: backtest on the last complete season. The recommended lineup must score more fantasy points per round than the lineup chosen with a simple baseline (recent average of each player). A new model replaces the one in use only if its error on the latest rounds is not worse. A wrong choice costs points in the game, with no harm outside it.

## Making predictions

**Batch**, once per round, after the new round's data is ingested and before the next deadline. Predictions are stored in a database and the API only reads them, so answers are fast.

## Data collection

History: downloaded once from public datasets. Current season: fetched from a football data API after every round. Labels come for free: they are the outcomes of the next round.

## Data sources

GOAL API (lineups, goals, assists, cards and substitutions of every match from 2021/22, and the fixtures still to play); DataHub Serie A results (public domain), only to warm up the team ratings before 2021/22. Transfermarkt Datasets is versioned for the previous careers of newcomers, but no stage uses it yet. Licensing and terms are described in the Dataset Card and in the decision log.

## Features

Known before the round deadline (point in time): recent form over the last 3, 5 and 10 matches (starts, appearances, minutes, goals, assists, yellow cards), the last match and the days since the last appearance, the season so far and career rates per 90 minutes, strength and recent goals of the player's team and of the opponent (Elo ratings), home or away, first rounds of a new season. The role is not a feature: it turns the predictions into fantasy points.

## Building models

One gradient-boosted-tree model per prediction, calibrated where it outputs probabilities, compared against moving-average baselines. Trained on the seasons played under the current substitution rules. Retrained after every round with walk-forward validation; tracked and registered in MLflow (champion and challenger), orchestrated with Prefect.

## Monitoring

Per round: calibration and error of each prediction on the round just played, points of the recommended lineup against the baseline, input drift (Alibi Detect). Service: uptime (Better Uptime), latency and errors (Prometheus and Grafana), load tests (Locust).