from dataclasses import dataclass
import math

from mister.domain.forecasts import PlayerProjection
from mister.domain.scoring import Role, ScoreEngine, ScoringRules, SeasonTotals

PERCENT = 100


@dataclass(frozen=True)
class League:
    teams: int = 10
    credits: int = 500
    goalkeepers: int = 3
    defenders: int = 8
    midfielders: int = 8
    forwards: int = 6
    budget_goalkeepers: int = 8
    budget_defenders: int = 17
    budget_midfielders: int = 30
    budget_forwards: int = 45
    bench_weight: float = 0.15
    min_price: int = 1

    def __post_init__(self) -> None:
        if sum(self.percentages().values()) != PERCENT:
            raise ValueError("The budgets of the four roles must add up to 100")

    def percentages(self) -> dict[Role, int]:
        return {
            Role.GOALKEEPER: self.budget_goalkeepers,
            Role.DEFENDER: self.budget_defenders,
            Role.MIDFIELDER: self.budget_midfielders,
            Role.FORWARD: self.budget_forwards,
        }

    def budgets(self) -> dict[Role, float]:
        return {
            role: self.spendable() * share / PERCENT for role, share in self.percentages().items()
        }

    def quotas(self) -> dict[Role, int]:
        return {
            Role.GOALKEEPER: self.goalkeepers,
            Role.DEFENDER: self.defenders,
            Role.MIDFIELDER: self.midfielders,
            Role.FORWARD: self.forwards,
        }

    def roster(self) -> int:
        return sum(self.quotas().values())

    def spendable(self) -> int:
        return self.teams * (self.credits - self.roster() * self.min_price)


@dataclass(frozen=True)
class Valuation:
    player: PlayerProjection
    exp_points: float
    spread: float
    price: float
    low: float
    high: float


def points_spread(
    totals: SeasonTotals, matches: int, role: Role | None, rules: ScoringRules
) -> float:
    if matches <= 0:
        return 0.0
    share = min(totals.exp_appearances / matches, 1.0)
    variance = (
        rules.base_vote**2 * matches * share * (1 - share)
        + rules.goal**2 * totals.exp_goals
        + rules.assist**2 * totals.exp_assists
        + rules.yellow_card**2 * totals.exp_yellow_cards
        + rules.red_card**2 * totals.exp_red_cards
    )
    if role is Role.GOALKEEPER:
        clean = min(totals.exp_clean_sheets / matches, 1.0)
        variance += (
            rules.goal_conceded** 2 * totals.exp_appearances * totals.exp_goals_conceded
            + rules.clean_sheet** 2 * matches * clean * (1 - clean)
        )
    return math.sqrt(variance)


def replacement_levels(points: dict[Role, list[float]], league: League) -> dict[Role, float]:
    levels = {}
    for role, quota in league.quotas().items():
        ranked = sorted(points.get(role, []), reverse=True)
        bought = league.teams * quota
        levels[role] = ranked[bought] if len(ranked) > bought else 0.0
    return levels


def valuations(
    players: list[PlayerProjection], engine: ScoreEngine, league: League
) -> list[Valuation]:
    known = [player for player in players if player.role is not None]
    points = {
        player.player_key: engine.season_points(player.totals, player.role) for player in known
    }
    by_role: dict[Role, list[float]] = {}
    for player in known:
        by_role.setdefault(player.role, []).append(points[player.player_key])
    levels = replacement_levels(by_role, league)
    surplus = {
        player.player_key: max(points[player.player_key] - levels[player.role], 0.0)
        for player in known
    }
    totals = dict.fromkeys(Role, 0.0)
    for player in known:
        totals[player.role] += surplus[player.player_key]
    rates = {
        role: budget / totals[role] if totals[role] > 0 else 0.0
        for role, budget in league.budgets().items()
    }

    def price(value: float, role: Role) -> float:
        return league.min_price + max(value - levels[role], 0.0) * rates[role]

    result = []
    for player in known:
        value = points[player.player_key]
        spread = points_spread(player.totals, player.matches, player.role, engine.rules)
        result.append(
            Valuation(
                player=player,
                exp_points=value,
                spread=spread,
                price=price(value, player.role),
                low=price(value - spread, player.role),
                high=price(value + spread, player.role),
            )
        )
    return sorted(result, key=lambda valuation: valuation.price, reverse=True)


def profile(valuation: Valuation) -> list[float]:
    totals, matches = valuation.player.totals, valuation.player.matches
    appearances = totals.exp_appearances
    per_game = [
        totals.exp_goals,
        totals.exp_assists,
        totals.exp_yellow_cards,
        totals.exp_red_cards,
        totals.exp_clean_sheets,
    ]
    rates = [value / appearances if appearances > 0 else 0.0 for value in per_game]
    share = appearances / matches if matches > 0 else 0.0
    return [share, *rates, totals.exp_goals_conceded]


def similar(target: Valuation, pool: list[Valuation], limit: int) -> list[tuple[Valuation, float]]:
    peers = [v for v in pool if v.player.role is target.player.role]
    vectors = {v.player.player_key: profile(v) for v in peers}
    columns = list(zip(*vectors.values(), strict=True))
    means = [sum(column) / len(column) for column in columns]
    spreads = [
        math.sqrt(sum((x - mean) ** 2 for x in column) / len(column)) or 1.0
        for column, mean in zip(columns, means, strict=True)
    ]

    def scaled(key: str) -> list[float]:
        return [
            (x - mean) / spread
            for x, mean, spread in zip(vectors[key], means, spreads, strict=True)
        ]

    origin = scaled(target.player.player_key)
    cheaper = [
        v
        for v in peers
        if v.player.player_key != target.player.player_key and v.price < target.price
    ]
    distances = [(v, math.dist(origin, scaled(v.player.player_key))) for v in cheaper]
    distances.sort(key=lambda pair: pair[1])
    return [(v, 1 / (1 + distance)) for v, distance in distances[:limit]]
