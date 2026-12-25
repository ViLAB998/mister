from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from mister.dataset import NEXT_ROUND_FILE, SEASON_FILE, season_dir

TEAMS = ["Aurora", "Borgo", "Castello", "Dolomiti", "Etna", "Faro"]
ROLES = {"P": 2, "D": 6, "C": 6, "A": 4}
GOAL_RATE = {"P": 0.0, "D": 0.06, "C": 0.15, "A": 0.45}
ASSIST_RATE = {"P": 0.01, "D": 0.05, "C": 0.15, "A": 0.12}
FIRST_NAMES = ["Luca", "Marco", "Paolo", "Sandro", "Dario", "Enzo", "Gino", "Rino", "Ugo", "Ivo"]
LAST_NAMES = [
    "Rossi",
    "Bianchi",
    "Verdi",
    "Neri",
    "Gialli",
    "Mori",
    "Conti",
    "Fabbri",
    "Galli",
    "Riva",
    "Sala",
    "Testa",
]
SUBSTITUTION_MINUTES = (60, 70, 80)
LINEUP_SIZE = 11
BENCH_SIZE = 7


@dataclass
class Player:
    key: str
    name: str
    team: int
    role: str
    regular: float
    goal_rate: float
    assist_rate: float
    aggression: float


@dataclass
class League:
    rng: np.random.Generator
    strength: np.ndarray
    players: list[Player] = field(default_factory=list)
    signed: int = 0

    def sign(self, team: int, role: str) -> Player:
        rng = self.rng
        self.signed += 1
        player = Player(
            key=f"p{self.signed:04d}",
            name=f"{rng.choice(FIRST_NAMES)[0]}. {rng.choice(LAST_NAMES)} {self.signed}",
            team=team,
            role=role,
            regular=float(rng.beta(4, 2)),
            goal_rate=GOAL_RATE[role] * float(rng.lognormal(0, 0.5)),
            assist_rate=ASSIST_RATE[role] * float(rng.lognormal(0, 0.5)),
            aggression=float(rng.uniform(0.03, 0.15)),
        )
        self.players.append(player)
        return player

    def squad(self, team: int) -> list[Player]:
        return [player for player in self.players if player.team == team]


def new_league(seed: int) -> League:
    rng = np.random.default_rng(seed)
    league = League(rng=rng, strength=rng.normal(0, 0.3, len(TEAMS)))
    for team, (role, count) in itertools.product(range(len(TEAMS)), ROLES.items()):
        for _ in range(count):
            league.sign(team, role)
    return league


def renew_squads(league: League) -> None:
    for team in range(len(TEAMS)):
        leaving = league.rng.choice(league.squad(team))
        leaving.team = -1
        league.sign(team, leaving.role)


def team_id(team: int) -> str:
    return f"t{team + 1}"


def schedule(teams: int) -> list[list[tuple[int, int]]]:
    order = list(range(teams))
    rounds = []
    for _ in range(teams - 1):
        rounds.append([(order[i], order[-1 - i]) for i in range(teams // 2)])
        order = [order[0], order[-1], *order[1:-1]]
    return rounds + [[(away, home) for home, away in matches] for matches in rounds]


def lineup(league: League, team: int) -> tuple[list[Player], list[Player]]:
    rng = league.rng
    squad = league.squad(team)
    available = [player for player in squad if rng.uniform() < 0.92]
    keepers = [player for player in available if player.role == "P"] or [
        player for player in squad if player.role == "P"
    ]
    outfield = [player for player in available if player.role != "P"]
    if len(outfield) < LINEUP_SIZE - 1:
        outfield = [player for player in squad if player.role != "P"]
    weights = np.array([player.regular for player in outfield])
    chosen = rng.choice(
        len(outfield), size=LINEUP_SIZE - 1, replace=False, p=weights / weights.sum()
    )
    keeper = max(keepers, key=lambda player: player.regular)
    starters = [keeper, *(outfield[i] for i in chosen)]
    chosen_keys = {player.key for player in starters}
    candidates = {player.key: player for player in [*available, *keepers, *outfield]}
    bench = [player for key, player in sorted(candidates.items()) if key not in chosen_keys]
    bench = bench[:BENCH_SIZE]
    return starters, bench


def formation(starters: list[Player]) -> tuple[str, dict[str, int]]:
    order = list(ROLES)
    ranked = sorted(starters, key=lambda player: order.index(player.role))
    slots = {player.key: slot for slot, player in enumerate(ranked, start=1)}
    counts = [sum(player.role == role for player in starters) for role in order[1:]]
    return "-".join(str(count) for count in counts if count), slots


def lineup_entries(side: str, starters: list[Player], bench: list[Player]) -> list[dict]:
    _, slots = formation(starters)
    entries = [
        {
            "playerKey": player.key,
            "team": side,
            "type": kind,
            "lineupPlayer": player.name,
            "lineupNumber": str(number),
            "lineupPosition": str(slots.get(player.key, 0)),
        }
        for kind, players in (("starting_lineups", starters), ("substitutes", bench))
        for number, player in enumerate(players, start=1 if kind == "starting_lineups" else 12)
    ]
    entries.append({"playerKey": f"coach-{side}", "team": side, "type": "coach"})
    return entries


def substitutions(
    league: League, starters: list[Player], bench: list[Player]
) -> tuple[list[dict], dict[str, tuple[int, int]]]:
    on_pitch = {player.key: (0, 90) for player in starters}
    events = []
    outfield = [player for player in starters if player.role != "P"]
    replacements = [player for player in bench if player.role != "P"]
    for at, off, on in zip(
        SUBSTITUTION_MINUTES,
        league.rng.permutation(outfield)[: len(SUBSTITUTION_MINUTES)],
        replacements,
        strict=False,
    ):
        on_pitch[off.key] = (on_pitch[off.key][0], at)
        on_pitch[on.key] = (at, 90)
        events.append({"time": str(at), "substitutionPlayerId": f"{off.key} | {on.key}"})
    return events, on_pitch


def match_events(
    league: League, side: str, goals: int, squad: dict[str, Player], on_pitch: dict
) -> list[dict]:
    rng = league.rng
    keys = list(on_pitch)
    minutes = np.array([on_pitch[key][1] - on_pitch[key][0] for key in keys], dtype=float)
    scoring = np.array([squad[key].goal_rate for key in keys]) * minutes + 1e-6
    passing = np.array([squad[key].assist_rate for key in keys]) * minutes + 1e-6
    events = []
    for _ in range(goals):
        scorer = keys[rng.choice(len(keys), p=scoring / scoring.sum())]
        start, end = on_pitch[scorer]
        event = {
            "type": "GOAL",
            "time": str(int(rng.integers(start + 1, end + 1))),
            f"{side}Scorer": squad[scorer].name,
            f"{side}ScorerId": scorer,
        }
        others = [i for i, key in enumerate(keys) if key != scorer]
        if rng.uniform() < 0.7:
            weights = passing[others]
            event[f"{side}AssistId"] = keys[
                others[rng.choice(len(others), p=weights / weights.sum())]
            ]
        events.append(event)
    return events


def cards(league: League, side: str, squad: dict[str, Player], on_pitch: dict) -> list[dict]:
    rng = league.rng
    shown = []
    for key, (start, end) in on_pitch.items():
        share = (end - start) / 90
        if rng.uniform() < 0.01 * share:
            shown.append({f"{side}PlayerId": key, "card": "red card", "time": str(end)})
        elif rng.uniform() < squad[key].aggression * share:
            minute = int(rng.integers(start + 1, end + 1))
            shown.append({f"{side}PlayerId": key, "card": "yellow card", "time": str(minute)})
    return shown


def with_scores(events: list[dict]) -> list[dict]:
    home = away = 0
    for event in sorted(events, key=lambda event: int(event["time"])):
        if "homeScorerId" in event:
            home += 1
        else:
            away += 1
        event["score"] = f"[{home} - {away}]"
    return events


def play(league: League, season: int, number: int, kickoff: datetime, home: int, away: int):
    rng = league.rng
    match = {
        "id": f"{season}-{number:02d}-{team_id(home)}-{team_id(away)}",
        "leagueYear": season_dir(season),
        "matchRound": str(number),
        "matchStatus": "FINISHED",
        "kickoffUtc": kickoff.isoformat().replace("+00:00", "Z"),
        "updatedAt": kickoff.isoformat().replace("+00:00", "Z"),
        "homeTeamId": team_id(home),
        "homeTeamName": TEAMS[home],
        "awayTeamId": team_id(away),
        "awayTeamName": TEAMS[away],
        "lineups": [],
        "substitutions": [],
        "events": [],
        "cards": [],
    }
    difference = league.strength[home] - league.strength[away]
    expected = {"home": np.exp(0.35 + difference), "away": np.exp(0.15 - difference)}
    possession = int(np.clip(50 + 30 * difference + rng.normal(0, 5), 25, 75))
    match["statistics"] = [
        {
            "half": "full",
            "type": "Ball Possession",
            "home": f"{possession}%",
            "away": f"{100 - possession}%",
        }
    ]
    for side, team in (("home", home), ("away", away)):
        starters, bench = lineup(league, team)
        squad = {player.key: player for player in starters + bench}
        changes, on_pitch = substitutions(league, starters, bench)
        goals = int(rng.poisson(expected[side]))
        match[f"{side}TeamFtScore"] = str(goals)
        match[f"{side}TeamSystem"] = formation(starters)[0]
        match["lineups"] += lineup_entries(side, starters, bench)
        match["substitutions"] += changes
        match["events"] += match_events(league, side, goals, squad, on_pitch)
        match["cards"] += cards(league, side, squad, on_pitch)
    match["events"] = with_scores(match["events"])
    return match


def fixture(season: int, number: int, kickoff: datetime, home: int, away: int) -> dict:
    return {
        "id": f"{season}-{number:02d}-{team_id(home)}-{team_id(away)}",
        "leagueYear": season_dir(season),
        "matchRound": str(number),
        "matchStatus": "SCHEDULED",
        "kickoffUtc": kickoff.isoformat().replace("+00:00", "Z"),
        "homeTeamId": team_id(home),
        "homeTeamName": TEAMS[home],
        "awayTeamId": team_id(away),
        "awayTeamName": TEAMS[away],
    }


def write_fixtures(
    output_dir: Path,
    season: int,
    calendar: list[list[tuple[int, int]]],
    start: datetime,
    next_number: int,
) -> None:
    rounds = {
        number: [
            fixture(season, number, start + timedelta(weeks=number - 1), home, away)
            for home, away in pairs
        ]
        for number, pairs in enumerate(calendar, start=1)
        if number >= next_number
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    next_round = {"season": season, "round": next_number, "fixtures": rounds[next_number]}
    remaining = {"season": season, "fixtures": [f for games in rounds.values() for f in games]}
    for name, payload in ((NEXT_ROUND_FILE, next_round), (SEASON_FILE, remaining)):
        (output_dir / name).write_text(json.dumps(payload, indent=1), encoding="utf-8")


def history_results(league: League, season: int) -> pd.DataFrame:
    rng = league.rng
    rows = []
    start = datetime(season, 9, 1, tzinfo=UTC)
    for number, matches in enumerate(schedule(len(TEAMS))):
        for home, away in matches:
            difference = league.strength[home] - league.strength[away]
            rows.append(
                {
                    "Date": (start + timedelta(weeks=number)).strftime("%d/%m/%y"),
                    "HomeTeam": TEAMS[home],
                    "AwayTeam": TEAMS[away],
                    "FTHG": int(rng.poisson(np.exp(0.35 + difference))),
                    "FTAG": int(rng.poisson(np.exp(0.15 - difference))),
                }
            )
    return pd.DataFrame(rows)


def generate(
    output_dir: Path,
    seed: int = 42,
    history_seasons: tuple[int, ...] = (2018, 2019, 2020),
    seasons: tuple[int, ...] = (2021, 2022, 2023, 2024, 2025, 2026),
    rounds_played: int = 6,
) -> dict[str, int]:
    league = new_league(seed)
    datahub = output_dir / "datahub"
    datahub.mkdir(parents=True, exist_ok=True)
    for season in history_seasons:
        code = f"{season % 100:02d}{(season + 1) % 100:02d}"
        history_results(league, season).to_csv(datahub / f"season-{code}.csv", index=False)

    played = 0
    calendar = schedule(len(TEAMS))
    for season in seasons:
        if season != seasons[0]:
            renew_squads(league)
        current = season == seasons[-1]
        season_path = output_dir / "goal_api" / season_dir(season)
        season_path.mkdir(parents=True, exist_ok=True)
        start = datetime(season, 9, 1, 16, tzinfo=UTC)
        for number, pairs in enumerate(calendar, start=1):
            kickoff = start + timedelta(weeks=number - 1)
            if current and number > rounds_played:
                write_fixtures(output_dir / "fixtures", season, calendar, start, number)
                break
            matches = [play(league, season, number, kickoff, home, away) for home, away in pairs]
            played += len(matches)
            (season_path / f"round_{number:02d}.json").write_text(
                json.dumps(matches, indent=1), encoding="utf-8"
            )
    return {"matches": played, "players": league.signed, "teams": len(TEAMS)}
