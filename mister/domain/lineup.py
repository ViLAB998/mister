from collections.abc import Iterable
from dataclasses import dataclass

from mister.domain.scoring import Role

OUTFIELD_PLAYERS = 10
LINES = 3
DEFAULT_FORMATIONS = ("3-4-3", "3-5-2", "4-3-3", "4-4-2", "4-5-1", "5-3-2", "5-4-1")
ROLE_ORDER = list(Role)


@dataclass(frozen=True)
class Formation:
    defenders: int
    midfielders: int
    forwards: int

    @classmethod
    def parse(cls, text: str) -> "Formation":
        parts = text.strip().split("-")
        if len(parts) != LINES or not all(part.isdigit() for part in parts):
            raise ValueError(f"Invalid formation {text!r}: use three lines such as 3-4-3")
        lines = tuple(int(part) for part in parts)
        if min(lines) < 1 or sum(lines) != OUTFIELD_PLAYERS:
            raise ValueError(f"Invalid formation {text!r}: the lines must add up to 10")
        return cls(*lines)

    def __str__(self) -> str:
        return f"{self.defenders}-{self.midfielders}-{self.forwards}"

    def slots(self) -> dict[Role, int]:
        return {
            Role.GOALKEEPER: 1,
            Role.DEFENDER: self.defenders,
            Role.MIDFIELDER: self.midfielders,
            Role.FORWARD: self.forwards,
        }


@dataclass(frozen=True)
class Candidate:
    key: str
    role: Role
    team: str
    exp_points: float


def formations(texts: Iterable[str] | None) -> list[Formation]:
    return list(dict.fromkeys(Formation.parse(text) for text in (texts or DEFAULT_FORMATIONS)))


def by_role(candidates: Iterable[Candidate]) -> list[Candidate]:
    return sorted(candidates, key=lambda c: (ROLE_ORDER.index(c.role), -c.exp_points))
