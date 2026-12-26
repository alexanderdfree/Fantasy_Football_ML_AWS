"""Model contracts for K raw stats."""

from src.k.config import POSITION_CONFIG
from tests.shared.test_position_models import PositionModelChecks


class TestKModels(PositionModelChecks):
    position = "K"
    config = POSITION_CONFIG
    scales = {"fg_yard_points": 10, "pat_points": 4, "fg_misses": 2, "xp_misses": 1}
    overrides = {"fg_yard_points": 24}
    trainer_losses = {}
