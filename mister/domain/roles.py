from mister.domain.scoring import Role

GOALKEEPER_SLOT = 1
OUTFIELD_PLAYERS = 10
BACK_THREE = 3
WING_BACK_LINE = 4


def lines(system: str | None) -> list[int] | None:
    try:
        counts = [int(part) for part in str(system).split("-")]
    except ValueError:
        return None
    if len(counts) < 2 or min(counts) < 1 or sum(counts) != OUTFIELD_PLAYERS:
        return None
    return counts


def role(slot: int | None, system: str | None) -> Role | None:
    if slot == GOALKEEPER_SLOT:
        return Role.GOALKEEPER
    counts = lines(system)
    if counts is None or slot is None or not 1 < slot <= OUTFIELD_PLAYERS + 1:
        return None
    position = slot - GOALKEEPER_SLOT - 1
    line = 0
    while position >= counts[line]:
        position -= counts[line]
        line += 1
    size = counts[line]
    if line == 0:
        return Role.DEFENDER
    if line == len(counts) - 1:
        return Role.FORWARD
    wing_back = (
        line == 1
        and counts[0] == BACK_THREE
        and size >= WING_BACK_LINE
        and position in (0, size - 1)
    )
    return Role.DEFENDER if wing_back else Role.MIDFIELDER
