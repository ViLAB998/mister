import pulp

from mister.application.ports.outbound import AuctionSolver, LineupSolver
from mister.domain.lineup import Candidate, Formation
from mister.domain.scoring import Role

CHOSEN = 0.5


class PulpLineupSolver(LineupSolver):
    def solve(
        self,
        candidates: list[Candidate],
        formations: list[Formation],
        locked: set[str],
        max_per_team: int | None,
    ) -> tuple[Formation, list[str]] | None:
        problem = pulp.LpProblem("lineup", pulp.LpMaximize)
        pick = {
            c.key: problem.add_variable(f"pick_{i}", cat="Binary")
            for i, c in enumerate(candidates)
        }
        use = [
            problem.add_variable(f"formation_{i}", cat="Binary") for i in range(len(formations))
        ]

        problem += pulp.lpSum(c.exp_points * pick[c.key] for c in candidates)
        problem += pulp.lpSum(use) == 1
        for role in Role:
            problem += pulp.lpSum(pick[c.key] for c in candidates if c.role is role) == pulp.lpSum(
                f.slots()[role] * u for f, u in zip(formations, use, strict=True)
            )
        for key in locked:
            problem += pick[key] == 1
        if max_per_team:
            for team in {c.team for c in candidates}:
                problem += pulp.lpSum(pick[c.key] for c in candidates if c.team == team) <= (
                    max_per_team
                )

        result = problem.solve(pulp.HiGHS(msg=False))
        if result.status != pulp.LpSolveStatus.Optimal:
            return None
        formation = next(f for f, u in zip(formations, use, strict=True) if u.value() > CHOSEN)
        return formation, [c.key for c in candidates if pick[c.key].value() > CHOSEN]


class PulpAuctionSolver(AuctionSolver):
    def solve(
        self,
        candidates: list[Candidate],
        prices: dict[str, float],
        quotas: dict[Role, int],
        budget: float,
        owned: set[str],
        formations: list[Formation],
        bench_weight: float,
    ) -> tuple[Formation, list[str], list[str]] | None:
        problem = pulp.LpProblem("auction", pulp.LpMaximize)
        buy = {
            c.key: problem.add_variable(f"buy_{i}", cat="Binary") for i, c in enumerate(candidates)
        }
        start = {
            c.key: problem.add_variable(f"start_{i}", cat="Binary")
            for i, c in enumerate(candidates)
        }
        use = [
            problem.add_variable(f"formation_{i}", cat="Binary") for i in range(len(formations))
        ]

        problem += pulp.lpSum(
            c.exp_points * (start[c.key] + bench_weight * (buy[c.key] - start[c.key]))
            for c in candidates
        )
        problem += pulp.lpSum(use) == 1
        for role, count in quotas.items():
            in_role = [c for c in candidates if c.role is role]
            problem += pulp.lpSum(buy[c.key] for c in in_role) == count
            problem += pulp.lpSum(start[c.key] for c in in_role) == pulp.lpSum(
                f.slots()[role] * u for f, u in zip(formations, use, strict=True)
            )
        for c in candidates:
            problem += start[c.key] <= buy[c.key]
        for key in owned:
            problem += buy[key] == 1
        problem += pulp.lpSum(prices[c.key] * buy[c.key] for c in candidates) <= budget

        result = problem.solve(pulp.HiGHS(msg=False))
        if result.status != pulp.LpSolveStatus.Optimal:
            return None
        formation = next(f for f, u in zip(formations, use, strict=True) if u.value() > CHOSEN)
        bought = [c.key for c in candidates if buy[c.key].value() > CHOSEN]
        starters = [c.key for c in candidates if start[c.key].value() > CHOSEN]
        return formation, bought, starters
