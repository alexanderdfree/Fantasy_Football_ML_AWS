"""RB-specific gate and count-loss routing."""

import numpy as np
import pytest
import torch

from src.rb.config import POSITION_CONFIG
from src.shared.training import MultiTargetLoss

LOSS_WEIGHTS = POSITION_CONFIG.loss_weights
TARGETS = POSITION_CONFIG.targets
GATED_TARGETS = POSITION_CONFIG.gated_targets
# Mirror production's flat-NN head_losses downgrade (hurdle_* -> "huber" when the
# model has no GatedHead; poisson_nll/mse kept) — see src/shared/pipeline.py and
# tests/rb/test_regression.py. The fumbles_lost head stays poisson_nll either way.
HEAD_LOSSES = {
    name: ("huber" if lt in ("hurdle_negbin", "hurdle_poisson") else lt)
    for name, lt in POSITION_CONFIG.head_losses.items()
}


@pytest.mark.unit
class TestMultiTargetLoss:
    def test_dual_gate_losses_emitted(self):
        """RB's two gated TD targets each emit a loss component."""
        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights=LOSS_WEIGHTS,
            gated_targets=["rushing_tds", "receiving_tds"],
        )
        preds = {t: torch.randn(5, requires_grad=True) for t in TARGETS}
        preds["rushing_tds_gate_logit"] = torch.randn(5, requires_grad=True)
        preds["receiving_tds_gate_logit"] = torch.randn(5, requires_grad=True)
        targets = {k: torch.randn(5).clamp_min(0) for k in TARGETS}
        _, components = loss_fn(preds, targets)
        assert "loss_gate_rushing_tds" in components
        assert "loss_gate_receiving_tds" in components

    def test_fumbles_lost_head_loss_emitted(self):
        """RB's ``fumbles_lost`` head (Poisson NLL, ungated) emits a finite loss
        component under the production head-loss map.

        Guards the sparse fumbles head specifically: it's the one count target
        NOT in ``gated_targets``, so its loss flows only through the per-target
        ``loss_{name}`` path, not the gate path. Mirrors
        ``test_dual_gate_losses_emitted`` but for the value-loss surface."""
        assert HEAD_LOSSES["fumbles_lost"] == "poisson_nll"
        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights=LOSS_WEIGHTS,
            head_losses=HEAD_LOSSES,
            gated_targets=GATED_TARGETS,
        )
        # PoissonNLLLoss(log_input=False) needs non-negative rates + counts.
        preds = {t: torch.rand(5, requires_grad=True) for t in TARGETS}
        for gated in GATED_TARGETS:
            preds[f"{gated}_gate_logit"] = torch.randn(5, requires_grad=True)
        targets = {k: torch.randint(0, 3, (5,)).float() for k in TARGETS}
        combined, components = loss_fn(preds, targets)
        assert "loss_fumbles_lost" in components
        assert np.isfinite(components["loss_fumbles_lost"])
        assert np.isfinite(combined.item())
