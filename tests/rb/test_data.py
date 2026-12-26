"""Tests for src.rb.data — filter_to_position and compute_team_rb_totals."""

import pandas as pd
import pytest

from src.rb.data import compute_team_rb_totals, filter_to_position
from tests.shared.position_fixtures import check_position_filter


@pytest.mark.unit
def test_filter_to_position():
    check_position_filter(filter_to_position, "RB", "rushing_yards")


@pytest.mark.unit
def test_team_totals():
    # A multi-player team, a single-player opponent and a subsequent idle week.
    players = pd.DataFrame(
        {
            "recent_team": ["KC", "KC", "KC", "BUF", "KC", "KC"],
            "season": [2023] * 6,
            "week": [1, 1, 1, 1, 2, 2],
            "targets": [4, 6, 1, 5, 0, 0],
            "carries": [15, 8, 3, 20, 0, 0],
        }
    )
    expected = pd.DataFrame(
        {
            "recent_team": ["BUF", "KC", "KC"],
            "season": [2023] * 3,
            "week": [1, 1, 2],
            "team_rb_targets": [5, 11, 0],
            "team_rb_carries": [20, 26, 0],
        }
    )
    actual = compute_team_rb_totals(players).sort_values(["recent_team", "week"])
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected, check_like=True)
