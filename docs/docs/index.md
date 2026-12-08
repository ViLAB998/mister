# Mister-lite

Mister-lite helps a fantasy-football manager playing a Serie A league. It predicts how each player is likely to perform in the next round and turns these predictions into advice: which players to field and how much to bid at auction.

It is the project work for *Software Engineering for AI-enabled Systems* (University of Bari, 2026/27), and the machine-learning core of the larger Mister project.

## What it does

For every Serie A player, Mister-lite estimates the chance of playing, the expected goals and assists, and the chance of being booked, and combines them into an expected fantasy score. On top of these predictions it suggests the best lineup for a squad and a fair price for each player at auction. The same features are available through a REST API, an MCP server for AI assistants and a web interface.

## How it is built

The project follows the six milestones of the course: inception, reproducibility, quality assurance, API, deployment and monitoring. The machine-learning pipeline is versioned with Git and DVC and tracked with MLflow; the application is organized around a pure domain core with adapters for its interfaces and data sources.

## Documentation

- [Getting started](getting-started.md): set up the environment and download the data.
- [Requirements](requirements.md): what the system must do and how well.
- [ML Canvas](ml_canvas.md): the machine-learning problem at a glance.
- [Decisions](decision.md): the main choices made so far and why.
