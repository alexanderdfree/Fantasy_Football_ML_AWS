"""Raw-stat and scoring contract for WR."""

import pytest

from src.wr.config import POSITION_CONFIG
from tests.shared.position_fixtures import check_offense_targets


@pytest.mark.unit
def test_wr_targets(capsys):
    check_offense_targets(
        POSITION_CONFIG, dict(receptions=10, receiving_yards=150, receiving_tds=2), 37.0, capsys
    )
