"""Model contracts for QB raw stats."""

from src.qb.config import POSITION_CONFIG
from tests.shared.test_position_models import PositionModelChecks


class TestQBModels(PositionModelChecks):
    position = "QB"
    config = POSITION_CONFIG
    scales = {
        "passing_yards": 350,
        "rushing_yards": 40,
        "passing_tds": 3,
        "rushing_tds": 1,
        "interceptions": 2,
        "fumbles_lost": 1,
    }
    overrides = {"passing_tds": 32}
    trainer_losses = {
        "huber_deltas": POSITION_CONFIG.huber_deltas,
        "head_losses": POSITION_CONFIG.head_losses,
    }
