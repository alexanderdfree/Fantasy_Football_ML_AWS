"""Raw-stat and scoring contract for TE."""

import pytest

from src.te.config import POSITION_CONFIG
from tests.shared.position_fixtures import check_offense_targets


@pytest.mark.unit
def test_te_targets(capsys):
    check_offense_targets(
        POSITION_CONFIG, dict(receptions=6, receiving_yards=60, receiving_tds=1), 18.0, capsys
    )
