import json

from synthetic_data import TEAMS, generate, schedule

from mister.clean import Report, clean_matches, load_rounds, results_history


def test_schedule_is_a_double_round_robin():
    rounds = schedule(6)

    assert len(rounds) == 10
    assert all(len(matches) == 3 for matches in rounds)
    pairs = [pair for matches in rounds for pair in matches]
    assert len(set(pairs)) == 30
    for matches in rounds:
        teams = [team for pair in matches for team in pair]
        assert sorted(teams) == list(range(6))


def test_sample_has_the_format_of_the_real_sources(tmp_path):
    counts = generate(tmp_path, history_seasons=(2019, 2020), seasons=(2021, 2022))

    assert counts["matches"] == 30 + 18
    assert sorted(path.name for path in (tmp_path / "datahub").iterdir()) == [
        "season-1920.csv",
        "season-2021.csv",
    ]
    report = Report()
    tables = clean_matches(load_rounds(tmp_path / "goal_api"), report)
    assert len(tables["matches"]) == 48
    assert report.counts["score mismatches flagged"] == 0
    assert report.counts["goals with unknown scorer"] == 0
    assert report.counts["substitutions dropped"] == 0
    appearances = tables["appearances"]
    assert appearances.groupby(["match_id", "team_id"])["started"].sum().eq(11).all()
    assert (
        appearances["goals"].sum() == tables["matches"][["home_goals", "away_goals"]].sum().sum()
    )
    assert set(results_history(tmp_path / "datahub", 2020)["home_team"]) == set(TEAMS)


def test_sample_ends_with_the_fixtures_of_the_next_round(tmp_path):
    generate(tmp_path, history_seasons=(2020,), seasons=(2021, 2022), rounds_played=4)

    fixtures = json.loads((tmp_path / "fixtures" / "next_round.json").read_text(encoding="utf-8"))
    assert (fixtures["season"], fixtures["round"]) == (2022, 5)
    assert len(fixtures["fixtures"]) == 3
    assert {fixture["matchStatus"] for fixture in fixtures["fixtures"]} == {"SCHEDULED"}
    assert len(list((tmp_path / "goal_api" / "2022-2023").glob("round_*.json"))) == 4


def test_sample_is_deterministic(tmp_path):
    generate(tmp_path / "a", history_seasons=(2020,), seasons=(2021,))
    generate(tmp_path / "b", history_seasons=(2020,), seasons=(2021,))
    generate(tmp_path / "c", seed=7, history_seasons=(2020,), seasons=(2021,))

    def read(name):
        return (tmp_path / name / "goal_api" / "2021-2022" / "round_01.json").read_text(
            encoding="utf-8"
        )

    assert read("a") == read("b")
    assert read("a") != read("c")
