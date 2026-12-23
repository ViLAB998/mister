from mister.application.errors import InvalidAuctionError, PlayerNotFoundError
from mister.application.ports.inbound import (
    AdviceQuery,
    AdviseAuction,
    AuctionAdvice,
    FindSimilarPlayers,
    GetAuctionPrices,
    PlayerQuery,
    PricedPlayer,
    PriceList,
    Purchase,
    SimilarPlayer,
)
from mister.application.ports.outbound import AuctionSolver, ProjectionRepository
from mister.application.use_cases.predictions import matches
from mister.domain.auction import League, Valuation, similar, valuations
from mister.domain.forecasts import SeasonProjection
from mister.domain.lineup import Candidate, by_role, formations
from mister.domain.scoring import Role, ScoreEngine


def priced(valuation: Valuation) -> PricedPlayer:
    return PricedPlayer(
        player=valuation.player,
        exp_points=valuation.exp_points,
        price=round(valuation.price),
        low=round(valuation.low),
        high=round(valuation.high),
    )


class ValuedMarket:
    def __init__(self, projections: ProjectionRepository, engine: ScoreEngine | None = None):
        self.projections = projections
        self.engine = engine or ScoreEngine()

    def market(self, league: League) -> tuple[SeasonProjection, list[Valuation]]:
        season = self.projections.season()
        return season, valuations(season.players, self.engine, league)


class GetAuctionPricesService(ValuedMarket, GetAuctionPrices):
    def execute(self, query: PlayerQuery, league: League) -> PriceList:
        season, values = self.market(league)
        players = [priced(v) for v in values if matches(v.player, query)]
        return PriceList(season.season, season.from_round, league, players[: query.limit])


class FindSimilarPlayersService(ValuedMarket, FindSimilarPlayers):
    def execute(self, player_key: str, league: League, limit: int) -> list[SimilarPlayer]:
        season, values = self.market(league)
        target = next((v for v in values if v.player.player_key == player_key), None)
        if target is None:
            if any(p.player_key == player_key for p in season.players):
                raise InvalidAuctionError("This player has no role", [player_key])
            raise PlayerNotFoundError(player_key)
        return [
            SimilarPlayer(priced(v), round(similarity, 3))
            for v, similarity in similar(target, values, limit)
        ]


class AdviseAuctionService(ValuedMarket, AdviseAuction):
    def __init__(
        self,
        projections: ProjectionRepository,
        solver: AuctionSolver,
        engine: ScoreEngine | None = None,
    ):
        super().__init__(projections, engine)
        self.solver = solver

    def execute(self, query: AdviceQuery) -> AuctionAdvice:
        league = query.league
        season, values = self.market(league)
        valued = {v.player.player_key: v for v in values}
        owned = self.owned(query, {p.player_key for p in season.players}, valued)
        slots = self.open_slots(owned, league)
        credits = league.credits if query.credits_left is None else query.credits_left
        if credits < sum(slots.values()) * league.min_price:
            raise InvalidAuctionError(
                f"{credits} credits cannot fill {sum(slots.values())} places at "
                f"{league.min_price} credit each"
            )

        excluded = {*query.owned, *query.taken}
        market = [v for v in values if v.player.player_key not in excluded]
        squad = [*owned, *market]
        prices = {v.player.player_key: round(v.price) for v in market}
        prices.update({v.player.player_key: 0 for v in owned})
        solution = self.solver.solve(
            [
                Candidate(v.player.player_key, v.player.role, v.player.team, v.exp_points)
                for v in squad
            ],
            prices,
            league.quotas(),
            credits,
            {v.player.player_key for v in owned},
            formations(None),
            league.bench_weight,
        )
        if solution is None:
            raise InvalidAuctionError("The market cannot fill the open places with these credits")
        formation, keys, starters = solution
        bought = [valued[key] for key in keys if key not in excluded]
        chosen, lineup = set(keys), set(starters)
        purchases = [
            Purchase(
                priced(v),
                self.alternatives(v, market, chosen, query.alternatives),
                v.player.player_key in lineup,
            )
            for v in self.ordered(bought)
        ]
        return AuctionAdvice(
            season=season.season,
            from_round=season.from_round,
            credits_left=credits,
            spent=sum(purchase.player.price for purchase in purchases),
            formation=str(formation),
            starters=[
                v.player.player_key for v in self.ordered([valued[key] for key in starters])
            ],
            exp_points=sum(valued[key].exp_points for key in starters),
            bench_points=sum(valued[key].exp_points for key in keys if key not in lineup),
            owned=[priced(v) for v in self.ordered(owned)],
            buy=purchases,
        )

    @staticmethod
    def owned(
        query: AdviceQuery, known: set[str], valued: dict[str, Valuation]
    ) -> list[Valuation]:
        named = list(dict.fromkeys([*query.owned, *query.taken]))
        unknown = [key for key in named if key not in known]
        if unknown:
            raise InvalidAuctionError("No projection for these players", unknown)
        clash = [key for key in query.owned if key in query.taken]
        if clash:
            raise InvalidAuctionError("These players are both owned and taken", clash)
        missing = [key for key in query.owned if key not in valued]
        if missing:
            raise InvalidAuctionError("These players have no role", missing)
        return [valued[key] for key in dict.fromkeys(query.owned)]

    @staticmethod
    def open_slots(owned: list[Valuation], league: League) -> dict[Role, int]:
        slots = {}
        for role, quota in league.quotas().items():
            players = [v.player.player_key for v in owned if v.player.role is role]
            if len(players) > quota:
                raise InvalidAuctionError(
                    f"More players in role {role.value} than the quota of {quota}", players
                )
            slots[role] = quota - len(players)
        return slots

    @staticmethod
    def alternatives(
        target: Valuation, market: list[Valuation], bought: set[str], count: int
    ) -> list[PricedPlayer]:
        options = [
            v
            for v in market
            if v.player.role is target.player.role
            and v.player.player_key not in bought
            and v.price <= target.high
        ]
        options.sort(key=lambda v: v.exp_points, reverse=True)
        return [priced(v) for v in options[:count]]

    @staticmethod
    def ordered(players: list[Valuation]) -> list[Valuation]:
        position = {
            candidate.key: index
            for index, candidate in enumerate(
                by_role(
                    Candidate(v.player.player_key, v.player.role, v.player.team, v.price)
                    for v in players
                )
            )
        }
        return sorted(players, key=lambda v: position[v.player.player_key])
