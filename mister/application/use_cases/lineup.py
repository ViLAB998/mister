from dataclasses import replace

from mister.application.errors import InvalidLineupError
from mister.application.ports.inbound import BuildLineup, LineupPoints, LineupQuery, PlayerPoints
from mister.application.ports.outbound import ForecastRepository, LineupSolver
from mister.application.use_cases.predictions import points
from mister.domain.forecasts import PlayerForecast
from mister.domain.lineup import Candidate, Formation, by_role, formations
from mister.domain.scoring import ScoreEngine


def checked_formations(query: LineupQuery) -> list[Formation]:
    try:
        return formations(query.formations)
    except ValueError as error:
        raise InvalidLineupError(str(error)) from error


def roster(query: LineupQuery, known: dict[str, PlayerForecast]) -> list[PlayerForecast]:
    keys = list(dict.fromkeys(query.players))
    unknown = [key for key in keys if key not in known]
    if unknown:
        raise InvalidLineupError("No prediction for these players in the next round", unknown)
    outside = [
        key
        for key in dict.fromkeys([*query.roles, *query.locked, *query.excluded])
        if key not in keys
    ]
    if outside:
        raise InvalidLineupError("These players are not in the roster", outside)
    clash = [key for key in query.locked if key in query.excluded]
    if clash:
        raise InvalidLineupError("These players are both locked and excluded", clash)
    players = [replace(known[key], role=query.roles.get(key, known[key].role)) for key in keys]
    missing = [
        p.player_key for p in players if p.role is None and p.player_key not in query.excluded
    ]
    if missing:
        raise InvalidLineupError("These players have no role: give it in roles", missing)
    return [p for p in players if p.player_key not in query.excluded]


class BuildLineupService(BuildLineup):
    def __init__(
        self,
        forecasts: ForecastRepository,
        solver: LineupSolver,
        engine: ScoreEngine | None = None,
    ):
        self.forecasts = forecasts
        self.solver = solver
        self.engine = engine or ScoreEngine()

    def execute(self, query: LineupQuery) -> LineupPoints:
        allowed = checked_formations(query)
        current = self.forecasts.next_round()
        players = roster(query, {p.player_key: p for p in current.players})
        scored = {p.player_key: points(self.engine, p) for p in players}
        candidates = [
            Candidate(p.player_key, p.role, p.team, scored[p.player_key].exp_points)
            for p in players
        ]
        solution = self.solver.solve(candidates, allowed, set(query.locked), query.max_per_team)
        if solution is None:
            raise InvalidLineupError("No allowed formation can be filled with these players")
        formation, keys = solution
        chosen = set(keys)
        starters = self.ordered(scored, [c for c in candidates if c.key in chosen])
        bench = self.ordered(scored, [c for c in candidates if c.key not in chosen])
        return LineupPoints(
            season=current.season,
            round=current.round,
            formation=str(formation),
            exp_points=sum(p.exp_points for p in starters),
            starters=starters,
            bench=bench,
        )

    @staticmethod
    def ordered(
        scored: dict[str, PlayerPoints], candidates: list[Candidate]
    ) -> list[PlayerPoints]:
        return [scored[c.key] for c in by_role(candidates)]
