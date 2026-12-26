"""Model contracts for TE raw stats."""

from src.te.config import POSITION_CONFIG
from tests.shared.test_position_models import PositionModelChecks


class TestTEModels(PositionModelChecks):
    position = "TE"
    config = POSITION_CONFIG
    scales = {"receiving_tds": 2, "receiving_yards": 80, "receptions": 8, "fumbles_lost": 1}
    overrides = {"receiving_tds": 32}
    trainer_losses = {}
