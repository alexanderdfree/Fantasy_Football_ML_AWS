"""Tests for src.shared.neural_net.MultiHeadNet (using Kicker targets).

Kickers use 4 non-negative raw-value targets: fg_yard_points, pat_points,
fg_misses, xp_misses. Signs are applied in the fantasy-total aggregation,
not on the heads themselves, so every head is clamped to >= 0.
"""

import pytest
import torch

from src.shared.neural_net import MultiHeadNet

TARGETS = ["fg_yard_points", "pat_points", "fg_misses", "xp_misses"]


@pytest.mark.unit
class TestMultiHeadNet:
    def test_config_backbone(self):
        """K config uses [64, 32] backbone with head_hidden=16."""
        model = MultiHeadNet(
            input_dim=10,
            target_names=TARGETS,
            backbone_layers=[64, 32],
            head_hidden=16,
            dropout=0.25,
        )
        model.eval()
        x = torch.randn(4, 10)
        with torch.no_grad():
            out = model(x)
        for key in TARGETS:
            assert out[key].shape == (4,)
            assert (out[key] >= 0).all()
