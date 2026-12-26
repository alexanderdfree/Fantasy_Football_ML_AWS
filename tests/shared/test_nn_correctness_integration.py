"""Combined checkpoint policies must survive legacy warm starts together."""

import math

import numpy as np
import pytest
import torch

from src.shared.evaluation import build_gate_info, compute_target_metrics
from src.shared.neural_net import (
    GatedHead,
    MultiHeadNetWithHistory,
    PoissonLogRateHead,
    initialize_poisson_heads,
    load_warm_start_state,
)

pytestmark = pytest.mark.unit


def test_warm_start_uses_requested_mean_for_positive_only_diagnostics():
    def model(correct):
        return MultiHeadNetWithHistory(
            static_dim=2,
            game_dim=1,
            target_names=["receptions", "fumbles_lost"],
            backbone_layers=[4],
            d_model=2,
            n_attn_heads=1,
            gated=True,
            gated_targets=["receptions"],
            head_losses={"receptions": "hurdle_negbin", "fumbles_lost": "poisson_nll"},
            correct_ztnb_mean=correct,
            log_rate_targets={"fumbles_lost"} if correct else set(),
        ).eval()

    source, destination = model(False), model(True)
    head = source.heads["receptions"]
    with torch.no_grad():
        for p in head.parameters():
            p.zero_()
        head.value_mu[0].bias.fill_(math.log(math.expm1(1 - 1e-6)))
    state = source.state_dict()
    load_warm_start_state(destination, state)
    inputs = (np.zeros((2, 2)), np.zeros((2, 3, 1)), np.ones((2, 3), dtype=bool))
    truth = {"receptions": np.array([0.0, 2.0])}

    def conditional_error():
        predictions = destination.predict_numpy(*inputs, torch.device("cpu"))
        np.testing.assert_allclose(predictions["receptions_value_mu"], 1, atol=1e-6)
        metrics = compute_target_metrics(
            truth,
            predictions,
            ["receptions"],
            gate_info=build_gate_info(predictions, ["receptions"]),
        )
        return metrics["receptions"]["cond_mae"]

    # NB-2 with mu = alpha = 1 has conditional mean 2. Both its latent
    # rate and its reported marginal mean (gate 1/2) are 1 here.
    assert conditional_error() == pytest.approx(0, abs=1e-6)
    destination.load_state_dict(state)
    assert conditional_error() == pytest.approx(1, abs=1e-6)


def test_legacy_warm_start_preserves_both_requested_output_links():
    legacy = torch.nn.Module()
    legacy.heads = torch.nn.ModuleDict(
        {
            "fumbles_lost": torch.nn.Sequential(torch.nn.Linear(2, 1)),
            "receptions": GatedHead(2, correct_ztnb_mean=False),
        }
    )
    with torch.no_grad():
        legacy.heads["fumbles_lost"][-1].bias.fill_(-100)

    current = torch.nn.Module()
    current.heads = torch.nn.ModuleDict(
        {
            "fumbles_lost": PoissonLogRateHead(torch.nn.Linear(2, 1)),
            "receptions": GatedHead(2, correct_ztnb_mean=True),
        }
    )
    initialize_poisson_heads(current, {"fumbles_lost": np.array([0.0, 1.0, 0.0, 0.0])})
    load_warm_start_state(current, legacy.state_dict())

    count = current.heads["fumbles_lost"]
    assert count.uses_log_rate and count._log_rate_version.item()
    assert count[-1].bias.item() == pytest.approx(np.log(0.25))
    assert current.heads["receptions"].correct_ztnb_mean
    assert current.heads["receptions"]._ztnb_mean_version.item() == 1
    log_rate = count(torch.zeros(1, 2)).squeeze()
    loss = torch.nn.functional.poisson_nll_loss(log_rate, torch.ones(()), log_input=True)
    loss.backward()
    assert count[-1].bias.grad.item() < 0

    # Ordinary inference loading still preserves the saved legacy interpretation.
    current.load_state_dict(legacy.state_dict())
    assert not count.uses_log_rate
    assert not current.heads["receptions"].correct_ztnb_mean


def test_reverse_warm_start_keeps_legacy_links_and_reuses_compatible_weights():
    source = torch.nn.Module()
    source.heads = torch.nn.ModuleDict(
        {
            "fumbles_lost": PoissonLogRateHead(torch.nn.Linear(2, 1)),
            "receptions": GatedHead(2, correct_ztnb_mean=True),
        }
    )
    destination = torch.nn.Module()
    destination.heads = torch.nn.ModuleDict(
        {
            "fumbles_lost": torch.nn.Sequential(torch.nn.Linear(2, 1)),
            "receptions": GatedHead(2, correct_ztnb_mean=False),
        }
    )
    with torch.no_grad():
        source.heads["fumbles_lost"][-1].bias.fill_(-100)
        destination.heads["fumbles_lost"][-1].bias.fill_(0.25)
    state = source.state_dict()
    load_warm_start_state(destination, state)
    assert destination.heads["fumbles_lost"][-1].bias.item() == 0.25
    assert not destination.heads["receptions"].correct_ztnb_mean
    assert destination.heads["receptions"]._ztnb_mean_version.item() == 0
    for key, tensor in destination.heads["receptions"].named_parameters():
        torch.testing.assert_close(tensor, state[f"heads.receptions.{key}"])
    assert state["heads.receptions._ztnb_mean_version"].item() == 1
    assert state["heads.fumbles_lost._log_rate_version"].item()
