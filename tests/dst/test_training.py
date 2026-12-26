"""DST Poisson count heads."""

import pytest
import torch

from src.dst.config import POSITION_CONFIG
from src.shared.training import MultiTargetLoss

LOSS_WEIGHTS = POSITION_CONFIG.loss_weights
POISSON_TARGETS = POSITION_CONFIG.poisson_targets
TARGETS = POSITION_CONFIG.targets


@pytest.mark.unit
class TestMultiTargetLossPoisson:
    """Poisson-NLL path for the four very-rare DST targets."""

    def test_poisson_targets_use_poisson_nll(self):
        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights=LOSS_WEIGHTS,
            poisson_targets=POISSON_TARGETS,
        )
        for t in POISSON_TARGETS:
            assert isinstance(loss_fn.loss_fns[t], torch.nn.PoissonNLLLoss)
        for t in set(TARGETS) - set(POISSON_TARGETS):
            assert isinstance(loss_fn.loss_fns[t], torch.nn.HuberLoss)

    def test_poisson_component_matches_reference(self):
        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={t: 1.0 for t in TARGETS},
            poisson_targets=POISSON_TARGETS,
        )
        # Non-negative rate inputs (what the clamped head output looks like).
        preds = {t: torch.tensor([0.05, 0.12, 0.0, 0.2]) for t in TARGETS}
        targets = {t: torch.tensor([0.0, 1.0, 0.0, 2.0]) for t in TARGETS}
        _, components = loss_fn(preds, targets)
        ref = torch.nn.PoissonNLLLoss(log_input=False, full=False)
        expected = ref(preds["def_tds"], targets["def_tds"]).item()
        assert components["loss_def_tds"] == pytest.approx(expected, rel=1e-6)

    def test_poisson_nll_different_from_huber_on_same_inputs(self):
        """Same preds/targets, different loss family -> different combined loss."""
        preds = {t: torch.tensor([0.05, 0.12, 0.0, 0.2]) for t in TARGETS}
        targets = {t: torch.tensor([0.0, 1.0, 0.0, 2.0]) for t in TARGETS}
        huber_only = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights=LOSS_WEIGHTS,
        )
        mixed = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights=LOSS_WEIGHTS,
            poisson_targets=POISSON_TARGETS,
        )
        c_huber, _ = huber_only(preds, targets)
        c_mixed, _ = mixed(preds, targets)
        assert c_huber.item() != c_mixed.item()

    def test_poisson_head_backward_pass(self):
        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights=LOSS_WEIGHTS,
            poisson_targets=POISSON_TARGETS,
        )
        # Rates must be non-negative; the tensor must also be a leaf so .grad
        # populates. ``uniform_(a, b)`` fills an empty tensor in-place, keeping
        # it a leaf, and ``requires_grad_(True)`` enables autograd tracking.
        preds = {k: torch.empty(8).uniform_(0.01, 1.0).requires_grad_(True) for k in TARGETS}
        targets = {k: torch.randint(0, 3, (8,)).float() for k in TARGETS}
        combined, _ = loss_fn(preds, targets)
        combined.backward()
        for t in POISSON_TARGETS:
            assert preds[t].grad is not None
            assert torch.isfinite(preds[t].grad).all()
