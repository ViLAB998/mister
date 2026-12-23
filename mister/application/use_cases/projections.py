from mister.application.ports.inbound import PlayerQuery, ProjectedPoints, RankSeason, SeasonPoints
from mister.application.ports.outbound import ProjectionRepository
from mister.application.use_cases.predictions import matches
from mister.domain.scoring import ScoreEngine


class RankSeasonService(RankSeason):
    def __init__(self, projections: ProjectionRepository, engine: ScoreEngine | None = None):
        self.projections = projections
        self.engine = engine or ScoreEngine()

    def execute(self, query: PlayerQuery) -> SeasonPoints:
        season = self.projections.season()
        ranked = sorted(
            (
                ProjectedPoints(player, self.engine.expected_points(player.totals, player.role))
                for player in season.players
                if matches(player, query)
            ),
            key=lambda projected: projected.exp_points,
            reverse=True,
        )
        return SeasonPoints(season.season, season.from_round, ranked[: query.limit])
