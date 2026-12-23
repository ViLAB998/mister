import pandas as pd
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
    func,
    insert,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert as upsert

from mister.application.errors import DataUnavailableError
from mister.application.ports.outbound import (
    ForecastRepository,
    ModelCatalog,
    ProjectionRepository,
)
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


def engine_for(url: str, schema: str = SCHEMA) -> Engine:
    url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return create_engine(
        url, connect_args={"options": f"-csearch_path={schema}"}, pool_pre_ping=True
    )


def create_tables(engine: Engine, schema: str = SCHEMA) -> None:
    with engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{schema}"'))
    metadata.create_all(engine)


def publish(engine: Engine, scores: pd.DataFrame, report: dict, projection: pd.DataFrame) -> int:
    team_rows = {
        **dict(zip(scores["team_id"], scores["team"], strict=True)),
        **dict(zip(scores["opponent_id"], scores["opponent"], strict=True)),
    }
    with engine.begin() as connection:
        statement = upsert(teams).values(
            [{"team_id": key, "name": name} for key, name in team_rows.items()]
        )
        connection.execute(
            statement.on_conflict_do_update(
                index_elements=["team_id"], set_={"name": statement.excluded.name}
            )
        )
        statement = upsert(players).values(
            scores[["player_key", "player_name", "team_id"]]
            .rename(columns={"player_name": "name"})
            .to_dict("records")
        )
        connection.execute(
            statement.on_conflict_do_update(
                index_elements=["player_key"],
                set_={"name": statement.excluded.name, "team_id": statement.excluded.team_id},
            )
        )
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
        with self.engine.connect() as connection:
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
        with self.engine.connect() as connection:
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
        with self.engine.connect() as connection:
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
