from dataclasses import dataclass
from enum import StrEnum
import math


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
    clean_sheet: float = 1.0


@dataclass(frozen=True)
class Forecast:
    p_played: float
    exp_goals: float
    exp_assists: float
    p_yellow_card: float
    p_sent_off: float
    exp_goals_conceded: float = 0.0


@dataclass(frozen=True)
class Outcome:
    played: bool
    goals: int
    assists: int
    yellow_card: bool
    sent_off: bool
    goals_conceded: int


@dataclass(frozen=True)
class SeasonTotals:
    exp_appearances: float
    exp_goals: float
    exp_assists: float
    exp_yellow_cards: float
    exp_red_cards: float
    exp_goals_conceded: float
    exp_clean_sheets: float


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
            points += forecast.p_played * (
                forecast.exp_goals_conceded * rules.goal_conceded
                + math.exp(-forecast.exp_goals_conceded) * rules.clean_sheet
            )
        return points

    def points(self, outcome: Outcome, role: Role | None) -> float:
        if not outcome.played:
            return 0.0
        rules = self.rules
        points = (
            rules.base_vote
            + outcome.goals * rules.goal
            + outcome.assists * rules.assist
            + outcome.yellow_card * rules.yellow_card
            + outcome.sent_off * rules.red_card
        )
        if role is Role.GOALKEEPER:
            points += outcome.goals_conceded * rules.goal_conceded
            points += rules.clean_sheet if outcome.goals_conceded == 0 else 0.0
        return points

    def season_points(self, totals: SeasonTotals, role: Role | None) -> float:
        rules = self.rules
        points = (
            totals.exp_appearances * rules.base_vote
            + totals.exp_goals * rules.goal
            + totals.exp_assists * rules.assist
            + totals.exp_yellow_cards * rules.yellow_card
            + totals.exp_red_cards * rules.red_card
        )
        if role is Role.GOALKEEPER:
            points += (
                totals.exp_appearances * totals.exp_goals_conceded * rules.goal_conceded
                + totals.exp_clean_sheets * rules.clean_sheet
            )
        return points

    def expected_points_if_played(self, forecast: Forecast, role: Role | None) -> float:
        if forecast.p_played <= 0:
            return 0.0
        return self.expected_points(forecast, role) / forecast.p_played
