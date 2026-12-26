"""Tests for src.shared.neural_net.MultiHeadNet (using a DST target subset).

Uses 3 of the 10 DST raw-stat targets (def_sacks, def_tds, points_allowed)
as representative test data — exercises multi-head NN shapes, dropout,
non-negative clamping, and head-hidden overrides. All 10 real DST targets
are non-negative, so the "selectively clamped" test uses a subset to cover
the non_negative_targets kwarg path.
"""

import pytest
import torch

from src.shared.neural_net import MultiHeadNet

TARGETS = ["def_sacks", "def_tds", "points_allowed"]


@pytest.mark.unit
class TestMultiHeadNet:
    def test_config_backbone(self):
        """DST config uses [128, 64] backbone with per-target head overrides."""
        model = MultiHeadNet(
            input_dim=10,
            target_names=TARGETS,
            backbone_layers=[128, 64],
            head_hidden=32,
            dropout=0.30,
            head_hidden_overrides={"def_tds": 16, "points_allowed": 48},
        )
        model.eval()
        x = torch.randn(4, 10)
        with torch.no_grad():
            out = model(x)
        for t in TARGETS:
            assert out[t].shape == (4,)
        assert model.heads["def_tds"][0].out_features == 16
        assert model.heads["points_allowed"][0].out_features == 48

    def test_selective_non_negative_targets(self):
        """Only selected targets should be clamped to >= 0."""
        model = MultiHeadNet(
            input_dim=10,
            target_names=TARGETS,
            backbone_layers=[32, 16],
            head_hidden=8,
            dropout=0.0,
            non_negative_targets={"def_sacks", "def_tds"},  # not points_allowed
        )
        model.eval()
        torch.manual_seed(0)
        x = torch.randn(16, 10)
        with torch.no_grad():
            out = model(x)
        assert (out["def_sacks"] >= 0).all()
        assert (out["def_tds"] >= 0).all()
        # points_allowed is excluded from the clamp set — may be negative

    def test_default_clamp_all(self):
        """Default (no non_negative_targets arg) — all targets clamped to >=0."""
        model = MultiHeadNet(
            input_dim=10,
            target_names=TARGETS,
            backbone_layers=[32, 16],
            head_hidden=8,
            dropout=0.1,
        )
        model.eval()
        x = torch.randn(4, 10)
        with torch.no_grad():
            out = model(x)
        for key in TARGETS:
            assert (out[key] >= 0).all(), f"Negative value in {key} (default clamp)"
