"""Model contracts for WR raw stats."""

from src.wr.config import POSITION_CONFIG
from tests.shared.test_position_models import PositionModelChecks


class TestWRModels(PositionModelChecks):
    position = "WR"
    config = POSITION_CONFIG
    scales = {"receiving_tds": 2, "receiving_yards": 120, "receptions": 10, "fumbles_lost": 0.2}
    overrides = {"receiving_tds": 32}
    trainer_losses = {"huber_deltas": POSITION_CONFIG.huber_deltas}
