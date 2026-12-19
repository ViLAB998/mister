# Mister

Mister helps a fantasy-football manager playing a Serie A league. It predicts how each player is likely to perform in the next round and turns these predictions into advice: which players to field and how much to bid at auction.

It is the project work for *Software Engineering for AI-enabled Systems* (University of Bari, 2026/27).

## What it does

For every Serie A player, Mister estimates the chance of playing, the expected goals and assists, and the chance of being booked, and combines them into an expected fantasy score. On top of these predictions it suggests the best lineup for a squad and a fair price for each player at auction. The same features are available through a REST API, an MCP server for AI assistants and a web interface.

## How it is built

The project follows the six milestones of the course: inception, reproducibility, quality assurance, API, deployment and monitoring. The machine-learning pipeline is versioned with Git and DVC and tracked with MLflow; the application is organized around a pure domain core with adapters for its interfaces and data sources.

## Documentation

- [Getting started](getting-started.md): set up the environment and download the data.
- [Requirements](requirements.md): what the system must do and how well.
- [ML Canvas](ml_canvas.md): the machine-learning problem at a glance.
- [Decisions](decision.md): the main choices made so far and why.

## Future work

- Hyperparameter tuning: the LightGBM parameters in `params.yaml` are reasonable defaults, never optimized. A search over the number of trees, leaves and minimum samples per leaf, scored on the same walk-forward folds and tracked in MLflow, would show how much the models can still gain; the gap to the linear models (0.6 to 1.8 points of skill) suggests little.
- Playing position: the strongest missing signal for goals, assists and cards, according to the feature ablation.
- Newspaper votes: the expected fantasy score uses a fixed base vote, because no free source of votes is available.
- Bookmaker odds as a live signal for the predictions.
- User accounts, so that leagues and squads are saved instead of entered with every request.