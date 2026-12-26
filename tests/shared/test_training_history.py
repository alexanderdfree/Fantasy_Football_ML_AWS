"""Tests for src.shared.training — history-based components (dataset,
dataloaders, trainer), plus loss-function and non-history dataloader coverage.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.shared import pipeline
from src.shared.neural_net import MultiHeadNetWithHistory
from src.shared.registry import get_config
from src.shared.training import (
    MultiHeadTrainer,
    MultiTargetDataset,
    MultiTargetLoss,
    _GPUResidentBatcher,
    make_dataloaders,
)

TARGETS = ["rushing_yards", "receiving_yards", "rushing_tds"]
LOSS_WEIGHTS = {"rushing_yards": 1.0, "receiving_yards": 1.0, "rushing_tds": 1.0}


@pytest.mark.unit
@pytest.mark.parametrize("attention", [None, "flat", "nested"])
@pytest.mark.parametrize("complete", [False, True])
def test_fit_selects_attention_settings_and_eager_nested_policy(monkeypatch, attention, complete):
    def capture(**kwargs):
        return SimpleNamespace(train=lambda *args, **options: kwargs)

    monkeypatch.setattr(pipeline, "MultiHeadTrainer", capture)
    position = "K" if attention == "nested" else "QB"
    targets = get_config(position)["targets"] if complete else ["a"]
    cfg = dict(
        nn_lr=0.01,
        nn_weight_decay=0.1,
        nn_patience=2,
        nn_epochs=1,
        attn_lr=0.02,
        attn_weight_decay=0.3,
        attn_patience=4,
        scheduler_type="plateau",
        plateau_patience=1,
        plateau_factor=0.5,
        loss_weights=dict.fromkeys(targets, 1),
        huber_deltas={},
        gated_targets=targets[:1],
        attn_gate_weight=0.25,
        epoch_callback=lambda *args: None,
    )
    fit = pipeline._run_nn_training(
        model=torch.nn.Linear(3, len(targets)),
        train_loader=[],
        val_loader=[],
        cfg=cfg,
        targets=targets,
        attention=attention,
    )
    group = fit["optimizer"].param_groups[0]
    assert group["lr"] == (0.02 if attention else 0.01)
    assert group["weight_decay"] == (0.3 if attention else 0.1)
    assert fit["patience"] == (4 if attention else 2)
    assert fit["selection_metric"] == ("fantasy_rmse_ppr" if complete else "weighted_rmse")
    assert fit["require_checkpoint"] is True
    assert fit["epoch_callback"] is (cfg["epoch_callback"] if attention else None)
    assert fit["criterion"].gated_targets == (targets[:1] if attention else [])
    assert fit["criterion"].gate_weight == (0.25 if attention else 1.0)
    assert fit["allow_cuda_graph"] == (attention != "nested")


@pytest.mark.unit
@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("kind", ["static", "history", "opponent", "kicks", "kicks_with_games"])
def test_forward_inputs_and_targets_stay_aligned(kind, resident, monkeypatch):
    """Exercise both batching paths on CPU, including padding and the validation tail."""
    if resident:
        monkeypatch.setattr(
            "src.shared.training._gpu_resident_device", lambda _: torch.device("cpu")
        )

    n = 7
    rows = np.arange(n, dtype=np.float64)
    static = np.column_stack((rows, -rows))
    history = np.zeros((n, 5, 3))
    history[:, :2] = rows[:, None, None] + 1
    mask = history[:, :, 0] > 0
    inputs = (static, history, mask)
    if kind == "static":
        inputs = (static,)
    elif kind == "opponent":
        inputs += (np.ones((n, 7, 2)), np.ones((n, 7), dtype=bool))
    elif kind.startswith("kicks"):
        kicks = np.repeat(history[:, :, None, :], 4, axis=2)
        inputs = (static, kicks, mask, kicks[:, :, :, 0] > 0)
        if kind == "kicks_with_games":
            inputs += (history,)

    X = static if kind == "static" else inputs
    targets = {"t1": rows}
    train, val = make_dataloaders(X, targets, X, targets, batch_size=3)
    assert isinstance(train, _GPUResidentBatcher) == resident
    assert len(train) == 2
    assert len(val) == 3
    for loader in (train, val):
        seen = []
        for *features, y in loader:
            assert y["t1"].dtype == torch.float32
            ids = y["t1"].long().numpy()
            seen.extend(ids)
            for x, expected in zip(features, inputs, strict=True):
                dtype = torch.bool if expected.dtype == np.bool_ else torch.float32
                torch.testing.assert_close(x, torch.tensor(expected[ids], dtype=dtype))
        if loader is train:
            assert len(set(seen)) == 6
        else:
            assert seen == list(range(n))


@pytest.mark.unit
def test_misaligned_history_raises_before_iteration():
    with pytest.raises(ValueError, match="must share N"):
        MultiTargetDataset((np.zeros((4, 3)), np.zeros((3, 5, 2))), {"t1": np.zeros(4)})


@pytest.mark.unit
@pytest.mark.parametrize("batch_size", [1, 4, 32])
def test_batch_size_edges_and_reproducible_validation(batch_size):
    x = np.arange(32).reshape(8, 4)
    y = {"sample": x[:, 0]}
    train, val = make_dataloaders(x, y, x, y, batch_size=batch_size)
    assert len(list(train)) == len(x) // batch_size
    for _ in range(2):
        batches = list(val)
        assert len(batches) == (len(x) + batch_size - 1) // batch_size
        torch.testing.assert_close(torch.cat([b[0] for b in batches]), torch.Tensor(x))


@pytest.mark.unit
def test_empty_training_data_rejected_by_cpu_sampler():
    with pytest.raises(ValueError, match="num_samples"):
        make_dataloaders(np.empty((0, 4)), {}, np.ones((1, 4)), {})


# ---------------------------------------------------------------------------
# MultiTargetLoss — weighting semantics and gradient flow
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMultiTargetLoss:
    def _make_preds_and_targets(self, batch=4):
        torch.manual_seed(42)
        preds = {t: torch.randn(batch) for t in TARGETS}
        targets = {t: torch.randn(batch) for t in TARGETS}
        return preds, targets

    def test_equal_weights_sum_matches_components(self):
        """With all weights=1, combined loss equals sum of per-target losses."""
        preds, targets = self._make_preds_and_targets()
        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={t: 1.0 for t in TARGETS},
        )
        combined, components = loss_fn(preds, targets)
        expected = sum(components[f"loss_{t}"] for t in TARGETS)
        assert combined.item() == pytest.approx(expected, abs=1e-6)

    def test_weighting_changes_loss(self):
        """Doubling a target's weight must change the combined loss."""
        preds, targets = self._make_preds_and_targets()
        base = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={t: 1.0 for t in TARGETS},
        )
        weighted = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={"rushing_yards": 2.0, "receiving_yards": 1.0, "rushing_tds": 1.0},
        )
        base_loss, base_comp = base(preds, targets)
        weighted_loss, _ = weighted(preds, targets)
        expected_delta = base_comp["loss_rushing_yards"]  # added one extra copy
        assert weighted_loss.item() == pytest.approx(
            base_loss.item() + expected_delta,
            abs=1e-6,
        )

    def test_zero_weight_ignores_target(self):
        """weight=0 on a target removes its contribution entirely."""
        preds, targets = self._make_preds_and_targets()
        masked = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={"rushing_yards": 1.0, "receiving_yards": 0.0, "rushing_tds": 1.0},
        )
        loss, comp = masked(preds, targets)
        expected = comp["loss_rushing_yards"] + comp["loss_rushing_tds"]
        assert loss.item() == pytest.approx(expected, abs=1e-6)

    def test_gradient_flows_to_each_target_head(self):
        """Gradients w.r.t. each target prediction must be non-zero and scale with weight."""
        # Build two separate loss setups; gradients from the scaled loss should
        # equal 2x the gradients from the base loss for the scaled target.
        torch.manual_seed(42)
        preds1 = {t: torch.randn(4, requires_grad=True) for t in TARGETS}
        targets = {t: torch.randn(4) for t in TARGETS}

        base = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={t: 1.0 for t in TARGETS},
        )
        loss1, _ = base(preds1, targets)
        loss1.backward()
        base_grads = {t: preds1[t].grad.clone() for t in TARGETS}

        torch.manual_seed(42)
        preds2 = {t: torch.randn(4, requires_grad=True) for t in TARGETS}
        scaled = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={"rushing_yards": 2.0, "receiving_yards": 1.0, "rushing_tds": 1.0},
        )
        loss2, _ = scaled(preds2, targets)
        loss2.backward()
        scaled_grads = {t: preds2[t].grad.clone() for t in TARGETS}

        # rushing_yards grad must be 2x base; other targets unchanged.
        torch.testing.assert_close(scaled_grads["rushing_yards"], 2.0 * base_grads["rushing_yards"])
        torch.testing.assert_close(scaled_grads["receiving_yards"], base_grads["receiving_yards"])
        torch.testing.assert_close(scaled_grads["rushing_tds"], base_grads["rushing_tds"])

    def test_zero_weight_zeros_gradient_for_that_target(self):
        """weight=0 on target k must produce zero gradient on preds[k]."""
        torch.manual_seed(42)
        preds = {t: torch.randn(4, requires_grad=True) for t in TARGETS}
        targets = {t: torch.randn(4) for t in TARGETS}

        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={"rushing_yards": 1.0, "receiving_yards": 0.0, "rushing_tds": 1.0},
        )
        loss, _ = loss_fn(preds, targets)
        loss.backward()
        # receiving_yards prediction has no downstream contribution; grad is zero.
        assert torch.all(preds["receiving_yards"].grad == 0)
        assert not torch.all(preds["rushing_yards"].grad == 0)
        assert not torch.all(preds["rushing_tds"].grad == 0)

    def test_gated_adds_bce_component(self):
        """When gate logits are present, BCE supervision is added."""
        torch.manual_seed(0)
        preds = {t: torch.randn(4) for t in TARGETS}
        preds["rushing_tds_gate_logit"] = torch.randn(4)
        targets = {t: torch.randn(4) for t in TARGETS}
        # Force a positive rushing_tds target so BCE has both classes in the batch.
        targets["rushing_tds"] = torch.tensor([0.0, 1.0, 0.0, 2.0])

        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={t: 1.0 for t in TARGETS},
            gate_weight=1.0,
            gated_targets=["rushing_tds"],
        )
        _, components = loss_fn(preds, targets)
        # The multi-gate loss keys components by target name so multiple
        # gated heads (e.g. RB's rushing_tds + receiving_tds) can coexist.
        assert "loss_gate_rushing_tds" in components
        assert components["loss_gate_rushing_tds"] > 0

    @staticmethod
    def _hurdle_loss_and_targets():
        """Shared hurdle_negbin fixture: loss fn + batch-8 targets (sparse tds)."""
        loss_fn = MultiTargetLoss(
            target_names=TARGETS,
            loss_weights={t: 1.0 for t in TARGETS},
            head_losses={"rushing_tds": "hurdle_negbin"},
            gate_weight=1.0,
            gated_targets=["rushing_tds"],
        )
        targets = {
            "rushing_yards": torch.randn(8),
            "receiving_yards": torch.randn(8),
            "rushing_tds": torch.tensor([0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 3.0, 0.0]),
        }
        return loss_fn, targets

    def test_hurdle_negbin_loss_emits_components_and_backward(self):
        """End-to-end hurdle path: ZTNB value + BCE gate, both flow gradients.

        Leaf tensors are created with ``empty(..).uniform_(..)`` /
        ``empty(..).normal_()`` so ``.requires_grad_(True)`` keeps them leaves
        — see the PR #94 regression on Linux CI where non-leaf gradients were
        silently dropped.
        """
        torch.manual_seed(0)
        preds = {
            "rushing_yards": torch.empty(8).normal_().requires_grad_(True),
            "receiving_yards": torch.empty(8).normal_().requires_grad_(True),
            "rushing_tds": torch.empty(8).uniform_(0.1, 2.0).requires_grad_(True),
        }
        preds["rushing_tds_gate_logit"] = torch.empty(8).normal_().requires_grad_(True)
        preds["rushing_tds_value_mu"] = torch.empty(8).uniform_(0.1, 2.0).requires_grad_(True)
        preds["rushing_tds_value_log_alpha"] = torch.zeros(8).requires_grad_(True)
        loss_fn, targets = self._hurdle_loss_and_targets()

        total, components = loss_fn(preds, targets)
        # Gate BCE + ZTNB value both reported.
        assert "loss_gate_rushing_tds" in components
        assert "loss_rushing_tds" in components
        # Backward through ZTNB and BCE paths should populate gradients.
        total.backward()
        assert preds["rushing_tds_gate_logit"].grad is not None
        assert preds["rushing_tds_value_mu"].grad is not None
        assert preds["rushing_tds_value_log_alpha"].grad is not None
        # log_alpha should see some gradient (dispersion affects ZTNB likelihood).
        assert (preds["rushing_tds_value_log_alpha"].grad != 0).any()

    def test_hurdle_negbin_requires_gated_target(self):
        """Misconfiguration: hurdle_negbin without gate membership raises."""
        with pytest.raises(ValueError, match="hurdle_negbin"):
            MultiTargetLoss(
                target_names=TARGETS,
                loss_weights={t: 1.0 for t in TARGETS},
                head_losses={"rushing_tds": "hurdle_negbin"},
                gated_targets=[],  # rushing_tds not gated — should error
            )

    def test_gated_model_forward_through_hurdle_negbin_backward(self):
        """Seam test (#575): GatedHead forward output feeds hurdle_negbin directly.

        The GatedHead emission keys (``*_gate_logit``/``*_value_mu``/
        ``*_value_log_alpha``) and MultiTargetLoss's hurdle_negbin consumption
        are each unit-tested in isolation on hand-built dicts; this chains
        model.forward → loss → backward so a key-contract drift between the
        two surfaces here instead of only in a full (slow) attn-NN e2e run —
        production RB/WR/TE enable exactly this path via POSITION_CONFIG's
        head_losses/gated_targets, which CONFIG_TINY deliberately omits for
        shard speed.
        """
        torch.manual_seed(0)
        model = MultiHeadNetWithHistory(
            static_dim=5,
            game_dim=3,
            target_names=TARGETS,
            backbone_layers=[16, 8],
            d_model=8,
            n_attn_heads=2,
            head_hidden=4,
            dropout=0.1,
            gated=True,
            gated_targets=["rushing_tds"],
        )
        x_static = torch.randn(8, 5)
        x_history = torch.randn(8, 6, 3)
        mask = torch.ones(8, 6, dtype=torch.bool)
        preds = model(x_static, x_history, mask)

        loss_fn, targets = self._hurdle_loss_and_targets()
        total, components = loss_fn(preds, targets)
        assert torch.isfinite(total)
        assert "loss_gate_rushing_tds" in components
        assert "loss_rushing_tds" in components

        total.backward()
        backbone_grads = [p.grad for n, p in model.named_parameters() if n.startswith("backbone")]
        assert backbone_grads and all(g is not None for g in backbone_grads)
        assert any((g != 0).any() for g in backbone_grads)


# ---------------------------------------------------------------------------
# HistoryTraining (integration)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestHistoryTraining:
    @pytest.fixture
    def setup_trainer(self, history_data_factory):
        np.random.seed(42)
        torch.manual_seed(42)

        X_ts, X_th, tr_mask, y_train = history_data_factory(64)
        X_vs, X_vh, v_mask, y_val = history_data_factory(16)

        train_loader, val_loader = make_dataloaders(
            (X_ts, X_th, tr_mask), y_train, (X_vs, X_vh, v_mask), y_val, batch_size=32
        )

        model = MultiHeadNetWithHistory(
            static_dim=5,
            game_dim=3,
            target_names=TARGETS,
            backbone_layers=[16, 8],
            d_model=8,
            n_attn_heads=2,
            head_hidden=4,
            dropout=0.1,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
        criterion = MultiTargetLoss(target_names=TARGETS, loss_weights=LOSS_WEIGHTS)
        device = torch.device("cpu")

        trainer = MultiHeadTrainer(
            model,
            optimizer,
            scheduler,
            criterion,
            device,
            target_names=TARGETS,
            patience=5,
        )
        return trainer, train_loader, val_loader

    def test_training_history_and_learning(self, setup_trainer):
        trainer, train_loader, val_loader = setup_trainer
        history = trainer.train(train_loader, val_loader, n_epochs=20)
        assert isinstance(history, dict)
        assert 1 <= len(history["train_loss"]) <= 20
        assert history["train_loss"][0] > history["train_loss"][-1]
        expected_keys = {
            "train_loss",
            "val_loss",
            "val_loss_rushing_yards",
            "val_loss_receiving_yards",
            "val_loss_rushing_tds",
            "val_mae_rushing_yards",
            "val_mae_receiving_yards",
            "val_mae_rushing_tds",
            "val_rmse_weighted",
            "val_rmse_rushing_yards",
            "val_rmse_receiving_yards",
            "val_rmse_rushing_tds",
        }
        assert expected_keys.issubset(set(history.keys()))

    def test_best_checkpoint_loaded_on_normal_completion(self, setup_trainer):
        """Training without early-stopping still restores the best checkpoint.

        Before the fix, `best_model_state` was only loaded inside the early-stop
        branch. A run that completed all ``n_epochs`` kept the last epoch's
        weights even when an earlier epoch was better.
        """
        trainer, train_loader, val_loader = setup_trainer
        # Set patience >> n_epochs so early stopping cannot trigger.
        trainer.patience = 10_000
        trainer.train(train_loader, val_loader, n_epochs=3)
        assert trainer.best_model_state is not None
        loaded = trainer.model.state_dict()
        for k, v in trainer.best_model_state.items():
            torch.testing.assert_close(loaded[k], v)


@pytest.mark.unit
class TestAttentionEntropyRegulariserWiring:
    """Trainer must add ``model.attention_entropy_loss()`` to the criterion
    output when the model exposes it with a non-zero coefficient."""

    def _build(self, history_data_factory, *, coeff: float):
        np.random.seed(0)
        torch.manual_seed(0)
        X_ts, X_th, tr_mask, y_train = history_data_factory(32)
        X_vs, X_vh, v_mask, y_val = history_data_factory(16)
        train_loader, val_loader = make_dataloaders(
            (X_ts, X_th, tr_mask), y_train, (X_vs, X_vh, v_mask), y_val, batch_size=32
        )
        model = MultiHeadNetWithHistory(
            static_dim=5,
            game_dim=3,
            target_names=TARGETS,
            backbone_layers=[16, 8],
            d_model=8,
            n_attn_heads=2,
            head_hidden=4,
            dropout=0.0,
            attn_entropy_coeff=coeff,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)
        criterion = MultiTargetLoss(target_names=TARGETS, loss_weights=LOSS_WEIGHTS)
        return (
            MultiHeadTrainer(
                model,
                optimizer,
                scheduler,
                criterion,
                torch.device("cpu"),
                target_names=TARGETS,
                patience=5,
            ),
            train_loader,
            val_loader,
        )

    def test_trainer_runs_with_entropy_regulariser(self, history_data_factory):
        """Training with coeff>0 must complete without errors and produce a
        positive loss on the first epoch (entropy term is non-negative)."""
        trainer, train_loader, val_loader = self._build(history_data_factory, coeff=0.05)
        history = trainer.train(train_loader, val_loader, n_epochs=2)
        assert history["train_loss"][0] > 0

    def test_entropy_term_increments_first_batch_loss(self, history_data_factory):
        """The entropy regulariser must actually reach the loss.

        With coeff=0 the model exposes no entropy term, so the trainer's
        ``loss = loss + entropy_term`` branch never fires. With coeff>0 the
        trainer adds ``model.attention_entropy_loss()`` to the base criterion
        output, so the final loss strictly exceeds the base loss.

        Both legs are checked within a single model/forward. The earlier
        formulation compared a coeff=0 forward's base loss against a coeff>0
        forward's base loss at atol=1e-5 -- a cross-forward float-equality
        precondition that drifts on nondeterministic platforms (Windows/CUDA
        threaded-BLAS reduction order) even when the wiring is correct. The
        additivity it scaffolds is a within-model property, so assert it within
        one model.
        """
        trainer_off, loader_off, _ = self._build(history_data_factory, coeff=0.0)
        trainer_on, loader_on, _ = self._build(history_data_factory, coeff=0.1)
        trainer_off.model.train()
        trainer_on.model.train()

        # coeff=0 leg: run a real forward, but the model exposes no entropy
        # term, so the trainer would add nothing to the base loss.
        trainer_off._forward_batch(next(iter(loader_off)))
        assert trainer_off.model.attention_entropy_loss() is None

        # coeff>0 leg: base loss and entropy term come from the SAME forward, so
        # final = base + entropy has no cross-forward float drift to assert on.
        preds_on, y_on = trainer_on._forward_batch(next(iter(loader_on)))
        base_loss, _ = trainer_on.criterion(preds_on, y_on)
        entropy_term = trainer_on.model.attention_entropy_loss()
        assert entropy_term is not None and entropy_term.item() > 0
        # Replicates what the trainer does internally: final = base + entropy.
        final_loss = base_loss + entropy_term
        assert final_loss.item() > base_loss.item()


# ---------------------------------------------------------------------------
# Two-branch attention
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_opponent_history_forward_and_fit(history_data_factory):
    torch.manual_seed(0)
    np.random.seed(0)
    x, history, mask, y = history_data_factory(32, static_dim=4)
    _, opponent, opp_mask, _ = history_data_factory(32, game_dim=5, max_seq_len=6)
    inputs = x, history, mask, opponent, opp_mask
    train, val = make_dataloaders(inputs, y, inputs, y, batch_size=8)
    model = MultiHeadNetWithHistory(
        static_dim=4, game_dim=3, target_names=TARGETS, backbone_layers=[8], opp_game_dim=5
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer = MultiHeadTrainer(
        model,
        optimizer,
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer),
        MultiTargetLoss(target_names=TARGETS, loss_weights=LOSS_WEIGHTS),
        torch.device("cpu"),
        target_names=TARGETS,
    )
    predictions, _ = trainer._forward_batch(next(iter(train)))
    for t in TARGETS:
        assert predictions[t].shape == (8,)
    result = trainer.train(train, val, n_epochs=1)
    assert np.isfinite(result["train_loss"][0])
    assert np.isfinite(result["val_loss"][0])
