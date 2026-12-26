"""Model contracts for DST raw stats."""

from src.dst.config import POSITION_CONFIG
from tests.shared.test_position_models import PositionModelChecks


class TestDSTModels(PositionModelChecks):
    position = "DST"
    config = POSITION_CONFIG
    scales = {
        "def_sacks": 5,
        "def_ints": 3,
        "def_fumble_rec": 2,
        "def_fumbles_forced": 3,
        "def_safeties": 1,
        "def_tds": 1,
        "def_blocked_kicks": 1,
        "special_teams_tds": 1,
        "points_allowed": 40,
        "yards_allowed": 500,
    }
    overrides = {"def_tds": 8, "points_allowed": 48}
    trainer_losses = {}
