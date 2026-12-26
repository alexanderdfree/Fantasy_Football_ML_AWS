"""Raw-stat and scoring contract for QB."""

import pytest

from src.qb.config import POSITION_CONFIG
from tests.shared.position_fixtures import check_offense_targets


@pytest.mark.unit
def test_qb_targets(capsys):
    check_offense_targets(
        POSITION_CONFIG,
        dict(passing_yards=500, passing_tds=5, interceptions=2, rushing_yards=42, rushing_tds=2),
        52.2,
        capsys,
    )
