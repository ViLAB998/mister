from dataclasses import dataclass
from enum import StrEnum


class Role(StrEnum):
    GOALKEEPER = "P"
    DEFENDER = "D"
    MIDFIELDER = "C"
    FORWARD = "A"


@dataclass(frozen=True)
class ScoringRules:
    base_vote: float = 6.0
    goal: float = 3.0
    assist: float = 1.0
    yellow_card: float = -0.5
    red_card: float = -1.0
    goal_conceded: float = -1.0


@dataclass(frozen=True)
class Forecast:
    p_played: float
    exp_goals: float
    exp_assists: float
    p_yellow_card: float
    p_sent_off: float
    exp_goals_conceded: float = 0.0


class ScoreEngine:
    def __init__(self, rules: ScoringRules | None = None):
        self.rules = rules or ScoringRules()

    def expected_points(self, forecast: Forecast, role: Role | None) -> float:
        rules = self.rules
        points = (
            forecast.p_played * rules.base_vote
            + forecast.exp_goals * rules.goal
            + forecast.exp_assists * rules.assist
            + forecast.p_yellow_card * rules.yellow_card
            + forecast.p_sent_off * rules.red_card
        )
        if role is Role.GOALKEEPER:
            points += forecast.p_played * forecast.exp_goals_conceded * rules.goal_conceded
        return points

    def expected_points_if_played(self, forecast: Forecast, role: Role | None) -> float:
        if forecast.p_played <= 0:
            return 0.0
        return self.expected_points(forecast, role) / forecast.p_played
