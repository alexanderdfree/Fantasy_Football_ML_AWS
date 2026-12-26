"""QB production loss routing."""

import pytest
import torch

from src.qb.config import POSITION_CONFIG
from src.shared.training import MultiTargetLoss


@pytest.mark.unit
def test_ungated_production_head_losses():
    cfg = POSITION_CONFIG
    assert not cfg.gated_targets
    criterion = MultiTargetLoss(
        target_names=cfg.targets,
        loss_weights=cfg.loss_weights,
        huber_deltas=cfg.huber_deltas,
        head_losses=cfg.head_losses,
        gated_targets=cfg.gated_targets,
    )
    # Stray gate predictions must not introduce a BCE term.
    preds = {t: torch.rand(10) + 0.1 for t in cfg.targets}
    preds["passing_tds_gate_logit"] = torch.randn(10)
    targets = {t: torch.randint(0, 4, (10,)).float() for t in cfg.targets}
    combined, components = criterion(preds, targets)
    assert torch.isfinite(combined)
    assert criterion.head_losses == cfg.head_losses
    assert components.keys() == {f"loss_{t}" for t in cfg.targets} | {"loss_combined"}
