"""Tests for src.qb.data — filter_to_position."""

import pytest

from src.qb.data import filter_to_position
from tests.shared.position_fixtures import check_position_filter


@pytest.mark.unit
def test_filter_to_position():
    check_position_filter(filter_to_position, "QB", "passing_yards")
