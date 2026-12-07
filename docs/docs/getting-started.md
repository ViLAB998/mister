# Getting started

## Requirements

- [uv](https://docs.astral.sh/uv/) (it also installs the right Python version)
- Git

## Set up the environment

```bash
git clone https://github.com/ViLAB998/mister.git
cd mister
uv sync
uv run pre-commit install
```

`uv sync` creates the virtual environment in `.venv` with the exact versions locked in `uv.lock`, including the development tools.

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