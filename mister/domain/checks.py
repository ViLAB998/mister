from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from mister.domain.scoring import Forecast, Outcome, Role

TOP = 10


class Source(StrEnum):
    LIVE = "live"
    WALK_FORWARD = "walk-forward"


@dataclass(frozen=True)
class CheckedPlayer:
    player_key: str
    name: str
    team: str
    opponent: str
    role: Role | None
    forecast: Forecast
    baseline_points: float
    outcome: Outcome


@dataclass(frozen=True)
class RoundCheck:
    season: int
    round: int
    source: Source
    players: list[CheckedPlayer]


@dataclass(frozen=True)
class PointsMetrics:
    error: float
    rank_correlation: float
    top_points: float


@dataclass(frozen=True)
class CheckMetrics:
    players: int
    played: int
    played_accuracy: float
    played_brier: float
    exp_goals: float
    goals: int
    average_points: float
    best_points: float
    model: PointsMetrics
    baseline: PointsMetrics


def ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            result[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return result


def correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mean_x, mean_y = sum(xs) / n, sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    spread_x = sum((x - mean_x) ** 2 for x in xs) ** 0.5
    spread_y = sum((y - mean_y) ** 2 for y in ys) ** 0.5
    if spread_x == 0 or spread_y == 0:
        return 0.0
    return covariance / (spread_x * spread_y)


def rank_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    return correlation(ranks(xs), ranks(ys))


def top_mean(scores: Sequence[float], points: Sequence[float], top: int) -> float:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top]
    return sum(points[i] for i in order) / len(order)


def points_metrics(
    predicted: Sequence[float], points: Sequence[float], top: int = TOP
) -> PointsMetrics:
    return PointsMetrics(
        error=sum(abs(p - a) for p, a in zip(predicted, points, strict=True)) / len(points),
        rank_correlation=rank_correlation(predicted, points),
        top_points=top_mean(predicted, points, top),
    )


def check_metrics(
    p_played: Sequence[float],
    played: Sequence[bool],
    exp_goals: Sequence[float],
    goals: Sequence[int],
    exp_points: Sequence[float],
    baseline_points: Sequence[float],
    points: Sequence[float],
    top: int = TOP,
) -> CheckMetrics:
    if not points:
        raise ValueError("A round check needs at least one player")
    n = len(points)
    played_points = [p for p, took_part in zip(points, played, strict=True) if took_part]
    return CheckMetrics(
        players=n,
        played=len(played_points),
        played_accuracy=sum(
            (p >= 0.5) == took_part for p, took_part in zip(p_played, played, strict=True)
        )
        / n,
        played_brier=sum(
            (p - took_part) ** 2 for p, took_part in zip(p_played, played, strict=True)
        )
        / n,
        exp_goals=sum(exp_goals),
        goals=sum(goals),
        average_points=sum(points) / n,
        best_points=top_mean(points, points, top),
        model=points_metrics(exp_points, points, top),
        baseline=points_metrics(baseline_points, points, top),
    )
