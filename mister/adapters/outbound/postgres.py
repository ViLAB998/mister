from collections.abc import Iterator
from contextlib import contextmanager

import pandas as pd
from psycopg.errors import UndefinedTable
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    func,
    insert,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert as upsert
from sqlalchemy.exc import ProgrammingError

from mister.adapters.outbound.parquet_checks import outcome, role
from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import (
    CheckRepository,
    ForecastRepository,
    ModelCatalog,
    ProjectionRepository,
)
from mister.domain.checks import CheckedPlayer, RoundCheck, Source
from mister.domain.forecasts import (
    SEASON_TOTALS,
    ModelInfo,
    PlayerForecast,
    PlayerProjection,
    RoundForecast,
    SeasonProjection,
    season_totals,
)
from mister.domain.scoring import Forecast, Role

SCHEMA = "mister"
FORECAST_COLUMNS = [
    "p_played",
    "exp_goals",
    "exp_assists",
    "p_yellow_card",
    "p_sent_off",
    "exp_goals_conceded",
]

metadata = MetaData()

teams = Table(
    "teams",
    metadata,
    Column("team_id", String, primary_key=True),
    Column("name", String, nullable=False),
)

players = Table(
    "players",
    metadata,
    Column("player_key", String, primary_key=True),
    Column("name", String, nullable=False),
    Column("team_id", String, ForeignKey("teams.team_id"), nullable=False),
)

prediction_runs = Table(
    "prediction_runs",
    metadata,
    Column("run_id", Integer, primary_key=True, autoincrement=True),
    Column("season", Integer, nullable=False),
    Column("round", Integer, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

predictions = Table(
    "predictions",
    metadata,
    Column("run_id", Integer, ForeignKey("prediction_runs.run_id"), primary_key=True),
    Column("player_key", String, ForeignKey("players.player_key"), primary_key=True),
    Column("match_id", String, nullable=False),
    Column("team_id", String, ForeignKey("teams.team_id"), nullable=False),
    Column("opponent_id", String, ForeignKey("teams.team_id"), nullable=False),
    Column("kickoff", DateTime(timezone=True), nullable=False),
    Column("home", Boolean, nullable=False),
    Column("role", String(1)),
    *(Column(name, Float, nullable=False) for name in FORECAST_COLUMNS),
)

projections = Table(
    "projections",
    metadata,
    Column("run_id", Integer, ForeignKey("prediction_runs.run_id"), primary_key=True),
    Column("player_key", String, ForeignKey("players.player_key"), primary_key=True),
    Column("team_id", String, ForeignKey("teams.team_id"), nullable=False),
    Column("role", String(1)),
    Column("matches", Integer, nullable=False),
    *(Column(name, Float, nullable=False) for name in SEASON_TOTALS),
)

run_models = Table(
    "run_models",
    metadata,
    Column("run_id", Integer, ForeignKey("prediction_runs.run_id"), primary_key=True),
    Column("target", String, primary_key=True),
    Column("model", String, nullable=False),
    Column("version", String),
    Column("skill", Float, nullable=False),
    Column("score", Float, nullable=False),
    Column("rows", Integer, nullable=False),
    Column("seasons", String, nullable=False),
)


walk_forward = Table(
    "walk_forward",
    metadata,
    Column("match_id", String, primary_key=True),
    Column("player_key", String, ForeignKey("players.player_key"), primary_key=True),
    Column("season", Integer, nullable=False),
    Column("round", Integer, nullable=False),
    Column("team_id", String, ForeignKey("teams.team_id"), nullable=False),
    Column("opponent_id", String, ForeignKey("teams.team_id"), nullable=False),
    Column("role", String(1)),
    *(Column(name, Float, nullable=False) for name in FORECAST_COLUMNS),
    Column("baseline_points", Float, nullable=False),
    Column("played", Boolean, nullable=False),
    Column("goals", Integer, nullable=False),
    Column("assists", Integer, nullable=False),
    Column("yellow_card", Boolean, nullable=False),
    Column("sent_off", Boolean, nullable=False),
    Column("goals_conceded", Integer, nullable=False),
)
OUTCOME_COLUMNS = ["played", "goals", "assists", "yellow_card", "sent_off", "goals_conceded"]


def engine_for(url: str, schema: str = SCHEMA) -> Engine:
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return create_engine(
        url, connect_args={"options": f"-csearch_path={schema}"}, pool_pre_ping=True
    )


def create_tables(engine: Engine, schema: str = SCHEMA) -> None:
    with engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
    metadata.create_all(engine)


def save_teams(connection, frame: pd.DataFrame) -> None:
    team_rows = {
        **dict(zip(frame["team_id"], frame["team"], strict=True)),
        **dict(zip(frame["opponent_id"], frame["opponent"], strict=True)),
    }
    statement = upsert(teams).values(
        [{"team_id": key, "name": name} for key, name in team_rows.items()]
    )
    connection.execute(
        statement.on_conflict_do_update(
            index_elements=["team_id"], set_={"name": statement.excluded.name}
        )
    )


def save_players(connection, frame: pd.DataFrame) -> None:
    rows = frame[["player_key", "player_name", "team_id"]].drop_duplicates(
        "player_key", keep="last"
    )
    statement = upsert(players).values(
        rows.rename(columns={"player_name": "name"}).to_dict("records")
    )
    connection.execute(
        statement.on_conflict_do_update(
            index_elements=["player_key"],
            set_={"name": statement.excluded.name, "team_id": statement.excluded.team_id},
        )
    )


def save_walk_forward(connection, backtest: pd.DataFrame) -> None:
    ordered = backtest.sort_values(["kickoff_utc", "match_id"])
    save_teams(connection, ordered)
    save_players(connection, ordered)
    seasons = [int(season) for season in ordered["season"].unique()]
    connection.execute(delete(walk_forward).where(walk_forward.c.season.in_(seasons)))
    rows = ordered[
        [
            "match_id",
            "player_key",
            "season",
            "round",
            "team_id",
            "opponent_id",
            "role",
            *FORECAST_COLUMNS,
            "baseline_points",
            *OUTCOME_COLUMNS,
        ]
    ]
    rows = rows.assign(role=rows["role"].astype(object).where(rows["role"].notna(), None))
    connection.execute(insert(walk_forward), rows.to_dict("records"))


def publish(
    engine: Engine,
    scores: pd.DataFrame,
    report: dict,
    projection: pd.DataFrame,
    backtest: pd.DataFrame | None = None,
) -> int:
    with engine.begin() as connection:
        if backtest is not None and not backtest.empty:
            save_walk_forward(connection, backtest)
        save_teams(connection, scores)
        save_players(connection, scores)
        run_id = connection.execute(
            insert(prediction_runs)
            .values(season=int(scores["season"].iloc[0]), round=int(scores["round"].iloc[0]))
            .returning(prediction_runs.c.run_id)
        ).scalar_one()
        rows = scores.rename(columns={"kickoff_utc": "kickoff"})[
            [
                "player_key",
                "match_id",
                "team_id",
                "opponent_id",
                "kickoff",
                "home",
                "role",
                *FORECAST_COLUMNS,
            ]
        ]
        rows = rows.assign(role=rows["role"].astype(object).where(rows["role"].notna(), None))
        connection.execute(
            insert(predictions),
            [{"run_id": run_id, **row} for row in rows.to_dict("records")],
        )
        season = projection[["player_key", "team_id", "role", "matches", *SEASON_TOTALS]]
        season = season.assign(
            role=season["role"].astype(object).where(season["role"].notna(), None)
        )
        connection.execute(
            insert(projections),
            [{"run_id": run_id, **row} for row in season.to_dict("records")],
        )
        connection.execute(
            insert(run_models),
            [
                {
                    "run_id": run_id,
                    "target": target,
                    "model": values["model"],
                    "version": values.get("champion_version"),
                    "skill": values["skill"],
                    "score": values["score"],
                    "rows": values["rows"],
                    "seasons": values["seasons"],
                }
                for target, values in report.items()
            ],
        )
    return run_id


@contextmanager
def reading(engine: Engine) -> Iterator:
    try:
        with engine.connect() as connection:
            yield connection
    except ProgrammingError as error:
        if isinstance(error.orig, UndefinedTable):
            raise DataUnavailableError(
                "Nothing published yet: run the publish stage on this database"
            ) from error
        raise


def latest_run(connection) -> dict:
    run = connection.execute(
        select(prediction_runs).order_by(prediction_runs.c.run_id.desc()).limit(1)
    ).first()
    if run is None:
        raise DataUnavailableError("No predictions published yet: run the publish stage")
    return run._asdict()


class PostgresForecastRepository(ForecastRepository):
    def __init__(self, engine: Engine):
        self.engine = engine

    def next_round(self) -> RoundForecast:
        team, opponent = teams.alias("team"), teams.alias("opponent")
        with reading(self.engine) as connection:
            run = latest_run(connection)
            rows = connection.execute(
                select(
                    predictions,
                    players.c.name.label("player_name"),
                    team.c.name.label("team_name"),
                    opponent.c.name.label("opponent_name"),
                )
                .join(players, players.c.player_key == predictions.c.player_key)
                .join(team, team.c.team_id == predictions.c.team_id)
                .join(opponent, opponent.c.team_id == predictions.c.opponent_id)
                .where(predictions.c.run_id == run["run_id"])
            ).all()
        return RoundForecast(
            season=run["season"],
            round=run["round"],
            players=[
                PlayerForecast(
                    player_key=row.player_key,
                    name=row.player_name,
                    team=row.team_name,
                    opponent=row.opponent_name,
                    match_id=row.match_id,
                    kickoff=row.kickoff,
                    home=row.home,
                    forecast=Forecast(**{name: getattr(row, name) for name in FORECAST_COLUMNS}),
                    role=Role(row.role) if row.role else None,
                )
                for row in rows
            ],
        )


class PostgresProjectionRepository(ProjectionRepository):
    def __init__(self, engine: Engine):
        self.engine = engine

    def season(self) -> SeasonProjection:
        with reading(self.engine) as connection:
            run = latest_run(connection)
            rows = connection.execute(
                select(
                    projections,
                    players.c.name.label("player_name"),
                    teams.c.name.label("team_name"),
                )
                .join(players, players.c.player_key == projections.c.player_key)
                .join(teams, teams.c.team_id == projections.c.team_id)
                .where(projections.c.run_id == run["run_id"])
            ).all()
        return SeasonProjection(
            season=run["season"],
            from_round=run["round"],
            players=[
                PlayerProjection(
                    player_key=row.player_key,
                    name=row.player_name,
                    team=row.team_name,
                    role=Role(row.role) if row.role else None,
                    matches=row.matches,
                    totals=season_totals(row._mapping),
                )
                for row in rows
            ],
        )


class PostgresModelCatalog(ModelCatalog):
    def __init__(self, engine: Engine):
        self.engine = engine

    def champions(self) -> list[ModelInfo]:
        with reading(self.engine) as connection:
            run = latest_run(connection)
            rows = connection.execute(
                select(run_models)
                .where(run_models.c.run_id == run["run_id"])
                .order_by(run_models.c.target)
            ).all()
        return [
            ModelInfo(
                target=row.target,
                model=row.model,
                version=row.version,
                skill=row.skill,
                score=row.score,
                rows=row.rows,
                seasons=row.seasons,
            )
            for row in rows
        ]


class PostgresCheckRepository(CheckRepository):
    def __init__(self, engine: Engine):
        self.engine = engine

    def rounds(self) -> list[RoundCheck]:
        team, opponent = teams.alias("team"), teams.alias("opponent")
        with reading(self.engine) as connection:
            season = connection.execute(select(func.max(walk_forward.c.season))).scalar()
            if season is None:
                raise DataUnavailableError("No round to check yet: run the backtest stage")
            live = dict(
                connection.execute(
                    select(prediction_runs.c.round, func.max(prediction_runs.c.run_id))
                    .where(prediction_runs.c.season == season)
                    .group_by(prediction_runs.c.round)
                ).all()
            )
            rows = connection.execute(
                select(
                    walk_forward,
                    players.c.name.label("player_name"),
                    team.c.name.label("team_name"),
                    opponent.c.name.label("opponent_name"),
                )
                .join(players, players.c.player_key == walk_forward.c.player_key)
                .join(team, team.c.team_id == walk_forward.c.team_id)
                .join(opponent, opponent.c.team_id == walk_forward.c.opponent_id)
                .where(walk_forward.c.season == season)
                .order_by(walk_forward.c.round)
            ).all()
            published = {}
            if live:
                for row in connection.execute(
                    select(predictions).where(predictions.c.run_id.in_(list(live.values())))
                ).all():
                    published[(row.run_id, row.match_id, row.player_key)] = row

        by_round: dict[int, list] = {}
        for row in rows:
            by_round.setdefault(row.round, []).append(row)
        checks = []
        for round_, round_rows in by_round.items():
            run_id = live.get(round_)
            source = Source.LIVE if run_id is not None else Source.WALK_FORWARD
            players_checked = []
            for row in round_rows:
                forecast_row = row
                if run_id is not None:
                    forecast_row = published.get((run_id, row.match_id, row.player_key))
                    if forecast_row is None:
                        continue
                players_checked.append(
                    CheckedPlayer(
                        player_key=row.player_key,
                        name=row.player_name,
                        team=row.team_name,
                        opponent=row.opponent_name,
                        role=role(forecast_row.role),
                        forecast=Forecast(
                            **{name: getattr(forecast_row, name) for name in FORECAST_COLUMNS}
                        ),
                        baseline_points=row.baseline_points,
                        outcome=outcome(row),
                    )
                )
            checks.append(RoundCheck(season, round_, source, players_checked))
        return checks
