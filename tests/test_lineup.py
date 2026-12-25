from dataclasses import replace
from itertools import combinations
import random

from fakes import SQUAD, FakeForecasts, squad_player
import pytest

from mister.adapters.outbound.pulp_solver import PulpLineupSolver
from mister.application.errors import InvalidLineupError
from mister.application.ports.inbound import LineupQuery
from mister.application.use_cases.lineup import BuildLineupService
from mister.domain.forecasts import RoundForecast
from mister.domain.lineup import DEFAULT_FORMATIONS, Candidate, Formation, by_role, formations
from mister.domain.scoring import Role

ROLES = list(Role)
KEYS = [p.player_key for p in SQUAD.players]


def test_formations_are_parsed():
    formation = Formation.parse("3-4-3")

    assert (formation.defenders, formation.midfielders, formation.forwards) == (3, 4, 3)
    assert str(formation) == "3-4-3"
    assert formation.slots() == {
        Role.GOALKEEPER: 1,
        Role.DEFENDER: 3,
        Role.MIDFIELDER: 4,
        Role.FORWARD: 3,
    }


@pytest.mark.parametrize("text", ["3-4-4", "4-4-1-1", "0-5-5", "a-b-c", "", "3-4"])
def test_invalid_formations_are_rejected(text):
    with pytest.raises(ValueError, match="Invalid formation"):
        Formation.parse(text)


def test_default_formations_and_duplicates():
    assert [str(f) for f in formations(None)] == list(DEFAULT_FORMATIONS)
    assert [str(f) for f in formations(["4-4-2", " 4-4-2", "3-5-2"])] == ["4-4-2", "3-5-2"]


def test_players_are_ordered_by_role_then_points():
    candidates = [
        Candidate("a", Role.FORWARD, "X", 5.0),
        Candidate("d", Role.DEFENDER, "X", 4.0),
        Candidate("p", Role.GOALKEEPER, "X", 3.0),
        Candidate("d2", Role.DEFENDER, "X", 6.0),
    ]

    assert [c.key for c in by_role(candidates)] == ["p", "d2", "d", "a"]


def random_roster(rng, size, teams=3):
    roles = [Role.GOALKEEPER, Role.GOALKEEPER] + [rng.choice(ROLES[1:]) for _ in range(size - 2)]
    return [
        Candidate(f"c{i}", role, f"T{rng.randrange(teams)}", round(rng.uniform(0, 8), 3))
        for i, role in enumerate(roles)
    ]


def exhaustive(candidates, allowed, locked=frozenset(), max_per_team=None):
    best = None
    for team in combinations(candidates, 11):
        keys = {c.key for c in team}
        counts = {role: sum(c.role is role for c in team) for role in Role}
        if not locked <= keys or not any(counts == f.slots() for f in allowed):
            continue
        clubs = [c.team for c in team]
        if max_per_team and max(clubs.count(club) for club in clubs) > max_per_team:
            continue
        total = sum(c.exp_points for c in team)
        if best is None or total > best:
            best = total
    return best


def total(candidates, keys):
    return sum(c.exp_points for c in candidates if c.key in keys)


@pytest.mark.parametrize("seed", range(5))
def test_the_solver_finds_the_best_lineup(seed):
    rng = random.Random(seed)
    candidates = random_roster(rng, 15)
    allowed = formations(None)
    locked = {rng.choice(candidates).key}

    for constraints in ({}, {"locked": locked}, {"max_per_team": 4}):
        expected = exhaustive(
            candidates,
            allowed,
            frozenset(constraints.get("locked", ())),
            constraints.get("max_per_team"),
        )
        solution = PulpLineupSolver().solve(
            candidates, allowed, constraints.get("locked", set()), constraints.get("max_per_team")
        )
        if expected is None:
            assert solution is None
            continue
        formation, keys = solution
        chosen = [c for c in candidates if c.key in keys]
        assert {role: sum(c.role is role for c in chosen) for role in Role} == formation.slots()
        assert total(candidates, keys) == pytest.approx(expected)


def test_the_solver_answers_none_when_no_formation_fits():
    candidates = [Candidate(f"d{i}", Role.DEFENDER, "X", 1.0) for i in range(11)]

    assert PulpLineupSolver().solve(candidates, formations(None), set(), None) is None


def service(round_forecast=SQUAD):
    return BuildLineupService(FakeForecasts(round_forecast), PulpLineupSolver())


def test_the_best_lineup_of_a_squad():
    lineup = service().execute(LineupQuery(players=KEYS))

    assert (lineup.season, lineup.round) == (2026, 16)
    assert len(lineup.starters) == 11
    assert len(lineup.bench) == len(KEYS) - 11
    roles = [p.player.role for p in lineup.starters]
    assert roles == sorted(roles, key=ROLES.index)
    assert Formation.parse(lineup.formation).slots() == {r: roles.count(r) for r in Role}
    assert lineup.exp_points == pytest.approx(sum(p.exp_points for p in lineup.starters))
    assert min(p.exp_points for p in lineup.starters if p.player.role is Role.GOALKEEPER) > max(
        p.exp_points for p in lineup.bench if p.player.role is Role.GOALKEEPER
    )


def test_constraints_reach_the_lineup():
    worst_forward = KEYS[-1]
    lineup = service().execute(
        LineupQuery(players=KEYS, formations=["4-4-2"], locked=[worst_forward], excluded=["s02"])
    )

    starters = [p.player.player_key for p in lineup.starters]
    assert lineup.formation == "4-4-2"
    assert worst_forward in starters
    assert "s02" not in starters + [p.player.player_key for p in lineup.bench]


def test_a_role_given_by_the_user_wins():
    forward = KEYS[-1]
    lineup = service().execute(
        LineupQuery(players=KEYS, roles={forward: Role.GOALKEEPER}, formations=["4-4-2"])
    )

    everyone = lineup.starters + lineup.bench
    assert (
        next(p for p in everyone if p.player.player_key == forward).player.role is Role.GOALKEEPER
    )


def test_players_without_a_role_must_be_given_one():
    unknown = replace(squad_player(99, "A"), player_key="new", role=None)
    round_forecast = RoundForecast(2026, 16, [*SQUAD.players, unknown])

    with pytest.raises(InvalidLineupError) as error:
        service(round_forecast).execute(LineupQuery(players=[*KEYS, "new"]))
    assert error.value.players == ["new"]

    lineup = service(round_forecast).execute(
        LineupQuery(players=[*KEYS, "new"], roles={"new": Role.FORWARD})
    )
    assert "new" in [p.player.player_key for p in lineup.starters + lineup.bench]


@pytest.mark.parametrize(
    ("query", "players"),
    [
        (LineupQuery(players=[*KEYS, "nobody"]), ["nobody"]),
        (LineupQuery(players=KEYS, locked=["nobody"]), ["nobody"]),
        (LineupQuery(players=KEYS, locked=["s00"], excluded=["s00"]), ["s00"]),
        (LineupQuery(players=KEYS, formations=["4-4-3"]), []),
        (LineupQuery(players=KEYS[2:]), []),
    ],
)
def test_requests_that_cannot_be_answered(query, players):
    with pytest.raises(InvalidLineupError) as error:
        service().execute(query)
    assert error.value.players == players
