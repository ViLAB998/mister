from itertools import combinations
import random

from fakes import MARKET, FakeProjections, projected
import pytest

from mister.adapters.outbound.pulp_solver import PulpAuctionSolver
from mister.application.errors import InvalidAuctionError, PlayerNotFoundError
from mister.application.ports.inbound import AdviceQuery, PlayerQuery
from mister.application.use_cases.auction import (
    AdviseAuctionService,
    FindSimilarPlayersService,
    GetAuctionPricesService,
)
from mister.domain.auction import League, points_spread, replacement_levels, similar, valuations
from mister.domain.lineup import Candidate, Formation, formations
from mister.domain.scoring import Role, ScoreEngine, ScoringRules

SMALL = League(teams=2, credits=100)


def test_league_settings():
    league = League()

    assert league.quotas() == {
        Role.GOALKEEPER: 3,
        Role.DEFENDER: 8,
        Role.MIDFIELDER: 8,
        Role.FORWARD: 6,
    }
    assert league.roster() == 25
    assert league.spendable() == 10 * (500 - 25)
    assert league.budgets() == {
        Role.GOALKEEPER: 380.0,
        Role.DEFENDER: 807.5,
        Role.MIDFIELDER: 1425.0,
        Role.FORWARD: 2137.5,
    }


def test_the_role_budgets_must_add_up_to_100():
    with pytest.raises(ValueError, match="add up to 100"):
        League(budget_forwards=50)


def test_the_replacement_is_the_first_player_left_unsold():
    points = {Role.FORWARD: [10.0, 30.0, 20.0, 5.0], Role.GOALKEEPER: [9.0]}
    league = League(teams=1, goalkeepers=1, forwards=2)

    levels = replacement_levels(points, league)

    assert levels[Role.FORWARD] == 10.0
    assert levels[Role.GOALKEEPER] == 0.0
    assert levels[Role.DEFENDER] == 0.0


def test_fair_prices_spend_every_credit_on_the_players_bought():
    values = valuations(MARKET.players, ScoreEngine(), SMALL)

    budgets = SMALL.budgets()
    for role, quota in SMALL.quotas().items():
        ranked = [v for v in values if v.player.role is role]
        bought = sorted(ranked, key=lambda v: v.exp_points, reverse=True)[: SMALL.teams * quota]
        places = SMALL.teams * quota * SMALL.min_price
        assert sum(v.price for v in bought) == pytest.approx(places + budgets[role])
    assert all(v.low <= v.price <= v.high for v in values)
    assert [v.price for v in values] == sorted((v.price for v in values), reverse=True)
    assert "newcomer" not in {v.player.player_key for v in values}


def test_the_spread_grows_with_goals_and_counts_goals_conceded_for_goalkeepers():
    rules = ScoringRules()
    striker = projected("a", "A", "X", Role.FORWARD, 18.0, 12.0).totals
    defender = projected("d", "D", "X", Role.DEFENDER, 18.0, 1.0).totals
    keeper = projected("p", "P", "X", Role.GOALKEEPER, 18.0, 0.0, conceded=1.2).totals

    assert points_spread(striker, 20, Role.FORWARD, rules) > points_spread(
        defender, 20, Role.DEFENDER, rules
    )
    assert points_spread(keeper, 20, Role.GOALKEEPER, rules) > points_spread(
        keeper, 20, None, rules
    )
    assert points_spread(striker, 0, Role.FORWARD, rules) == 0.0


def test_similar_players_share_the_role_and_cost_less():
    values = valuations(MARKET.players, ScoreEngine(), SMALL)
    target = next(v for v in values if v.player.player_key == "A01")

    found = similar(target, values, limit=4)

    assert len(found) == 4
    assert all(v.player.role is Role.FORWARD and v.price < target.price for v, _ in found)
    assert found[0][0].player.player_key == "A02"
    scores = [score for _, score in found]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < score <= 1 for score in scores)


def lineup_value(team, allowed, bench_weight):
    best = None
    for formation in allowed:
        starters = []
        for role, count in formation.slots().items():
            ranked = sorted((c for c in team if c.role is role), key=lambda c: -c.exp_points)
            starters += ranked[:count]
        value = sum(c.exp_points for c in starters)
        bench = sum(c.exp_points for c in team) - value
        total = value + bench_weight * bench
        best = total if best is None or total > best else best
    return best


def exhaustive(candidates, prices, quotas, budget, owned, allowed, bench_weight):
    best = None
    for team in combinations(candidates, sum(quotas.values())):
        keys = {c.key for c in team}
        counts = {role: sum(c.role is role for c in team) for role in quotas}
        if counts != quotas or not owned <= keys or sum(prices[c.key] for c in team) > budget:
            continue
        value = lineup_value(team, allowed, bench_weight)
        best = value if best is None or value > best else best
    return best


QUOTAS = {Role.GOALKEEPER: 2, Role.DEFENDER: 5, Role.MIDFIELDER: 5, Role.FORWARD: 3}
ROSTER = [Role.GOALKEEPER] * 3 + [Role.DEFENDER] * 6 + [Role.MIDFIELDER] * 6 + [Role.FORWARD] * 4


@pytest.mark.parametrize("seed", range(3))
def test_the_solver_finds_the_best_roster_within_the_budget(seed):
    rng = random.Random(seed)
    candidates = [
        Candidate(f"c{i}", role, "T", round(rng.uniform(10, 120), 2))
        for i, role in enumerate(ROSTER)
    ]
    prices = {c.key: round(1 + c.exp_points * rng.uniform(0.1, 0.4), 1) for c in candidates}
    allowed = formations(None)
    owned = {"c0"}

    expected = exhaustive(candidates, prices, QUOTAS, 400.0, owned, allowed, 0.15)
    formation, bought, starters = PulpAuctionSolver().solve(
        candidates, prices, QUOTAS, 400.0, owned, allowed, 0.15
    )

    chosen = [c for c in candidates if c.key in bought]
    assert "c0" in bought
    assert sum(prices[c.key] for c in chosen) <= 400.0
    assert set(starters) <= set(bought)
    lineup = [c for c in candidates if c.key in starters]
    assert {role: sum(c.role is role for c in lineup) for role in Role} == formation.slots()
    assert lineup_value(chosen, allowed, 0.15) == pytest.approx(expected)


def test_the_bench_counts_little_so_one_goalkeeper_gets_the_money():
    keepers = [Candidate(f"p{i}", Role.GOALKEEPER, "T", 100.0 - i) for i in range(3)]
    spare = [Candidate(f"q{i}", Role.GOALKEEPER, "T", 10.0) for i in range(2)]
    stars = [Candidate(f"s{i}", Role.FORWARD, "T", 90.0) for i in range(3)]
    outfield = [
        Candidate(f"{role.value}{i}", role, "T", 50.0)
        for role, count in ((Role.DEFENDER, 5), (Role.MIDFIELDER, 5), (Role.FORWARD, 3))
        for i in range(count)
    ]
    candidates = [*keepers, *spare, *stars, *outfield]
    prices = {c.key: 20.0 if c.key[0] in "ps" else 1.0 for c in candidates}
    quotas = {Role.GOALKEEPER: 3, Role.DEFENDER: 5, Role.MIDFIELDER: 5, Role.FORWARD: 3}

    _, bought, starters = PulpAuctionSolver().solve(
        candidates, prices, quotas, 100.0, set(), formations(None), 0.15
    )

    assert sorted(key for key in bought if key[0] in "pq") == ["p0", "q0", "q1"]
    assert {"s0", "s1", "s2"} <= set(bought)
    assert "p0" in starters


def advise(**changes):
    query = AdviceQuery(league=SMALL, **changes)
    return AdviseAuctionService(FakeProjections(MARKET), PulpAuctionSolver()).execute(query)


def test_prices_are_listed_and_filtered():
    prices = GetAuctionPricesService(FakeProjections(MARKET)).execute(
        PlayerQuery(role=Role.FORWARD, limit=3), SMALL
    )

    assert (prices.season, prices.from_round, prices.league) == (2026, 16, SMALL)
    assert [p.player.player_key for p in prices.players] == ["A00", "A01", "A02"]
    assert all(p.low <= p.price <= p.high for p in prices.players)


def test_a_target_team_fills_the_roster_within_the_credits():
    advice = advise()

    roles = [purchase.player.player.role for purchase in advice.buy]
    assert {role: roles.count(role) for role in Role} == SMALL.quotas()
    assert roles == sorted(roles, key=list(Role).index)
    assert advice.spent <= advice.credits_left == SMALL.credits
    points = {p.player.player.player_key: p.player.exp_points for p in advice.buy}
    assert len(advice.starters) == 11
    assert advice.exp_points == pytest.approx(sum(points[key] for key in advice.starters))
    assert advice.bench_points == pytest.approx(sum(points.values()) - advice.exp_points)
    assert sum(p.starter for p in advice.buy) == 11
    starters = [p.player.player.role for p in advice.buy if p.starter]
    assert {r: starters.count(r) for r in Role} == Formation.parse(advice.formation).slots()
    bought = {purchase.player.player.player_key for purchase in advice.buy}
    for purchase in advice.buy:
        assert len(purchase.alternatives) <= 3
        for other in purchase.alternatives:
            assert other.player.role is purchase.player.player.role
            assert other.player.player_key not in bought
            assert other.price <= purchase.player.high


def test_the_january_auction_fills_only_the_open_places():
    owned = ["P00", "D00", "D01", "C00", "A00"]
    advice = advise(owned=owned, taken=["A01", "A02"], credits_left=40)

    assert [p.player.player_key for p in advice.owned] == owned
    roles = [purchase.player.player.role for purchase in advice.buy]
    assert {role: roles.count(role) for role in Role} == {
        Role.GOALKEEPER: 2,
        Role.DEFENDER: 6,
        Role.MIDFIELDER: 7,
        Role.FORWARD: 5,
    }
    bought = {purchase.player.player.player_key for purchase in advice.buy}
    assert not bought & {*owned, "A01", "A02"}
    assert advice.credits_left == 40


@pytest.mark.parametrize(
    ("changes", "players"),
    [
        ({"owned": ["nobody"]}, ["nobody"]),
        ({"owned": ["A00"], "taken": ["A00"]}, ["A00"]),
        ({"owned": ["newcomer"]}, ["newcomer"]),
        ({"owned": ["P00", "P01", "P02", "P03"]}, ["P00", "P01", "P02", "P03"]),
        ({"credits_left": 10}, []),
    ],
)
def test_advice_that_cannot_be_given(changes, players):
    with pytest.raises(InvalidAuctionError) as error:
        advise(**changes)
    assert error.value.players == players


def test_similar_players_of_one_player():
    service = FindSimilarPlayersService(FakeProjections(MARKET))

    found = service.execute("C03", SMALL, limit=3)

    assert len(found) == 3
    assert all(f.player.player.role is Role.MIDFIELDER for f in found)
    with pytest.raises(PlayerNotFoundError):
        service.execute("nobody", SMALL, limit=3)
    with pytest.raises(InvalidAuctionError):
        service.execute("newcomer", SMALL, limit=3)


def test_a_bigger_budget_for_a_role_raises_its_prices():
    cheap = valuations(MARKET.players, ScoreEngine(), SMALL)
    dear = valuations(
        MARKET.players,
        ScoreEngine(),
        League(teams=2, credits=100, budget_goalkeepers=20, budget_forwards=33),
    )

    def price(values, key):
        return next(v.price for v in values if v.player.player_key == key)

    assert price(dear, "P00") > price(cheap, "P00")
    assert price(dear, "A00") < price(cheap, "A00")
