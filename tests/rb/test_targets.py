"""Raw-stat and scoring contract for RB."""

import pytest

from src.rb.config import POSITION_CONFIG
from tests.shared.position_fixtures import check_offense_targets


@pytest.mark.unit
def test_rb_targets(capsys):
    check_offense_targets(
        POSITION_CONFIG,
        dict(
            rushing_yards=300,
            rushing_tds=4,
            receiving_yards=200,
            receptions=10,
            receiving_tds=2,
            rushing_fumbles_lost=1,
        ),
        94.0,
        capsys,
    )
