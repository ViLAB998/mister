import pytest

from mister.dataset import season_code


@pytest.mark.parametrize(
    ("start_year", "expected"),
    [(1993, "9394"), (1999, "9900"), (2000, "0001"), (2025, "2526")],
)
def test_season_code(start_year, expected):
    assert season_code(start_year) == expected
