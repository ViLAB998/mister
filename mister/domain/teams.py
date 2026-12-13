TEAM_ALIASES = {
    "AC Milan": "Milan",
    "AS Roma": "Roma",
    "Inter Milan": "Inter",
    "Juventus FC": "Juventus",
}


def canonical(name: str) -> str:
    name = name.strip()
    return TEAM_ALIASES.get(name, name)
