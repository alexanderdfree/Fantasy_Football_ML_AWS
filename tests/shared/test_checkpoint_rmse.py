"""Behavioral checks for validation PPR RMSE and explicit raw-stat selectors."""

import numpy as np
import pytest
import torch
from torch import nn

from src.dst.config import POSITION_CONFIG as DST_CONFIG
from src.rb.config import POSITION_CONFIG as RB_CONFIG
from src.shared.training import MultiHeadTrainer, MultiTargetLoss, _GPUResidentBatcher

pytestmark = pytest.mark.unit


class ScriptedPredictions(nn.Module):
    """Expose known validation predictions and save the selected epoch in state."""

    def __init__(self, predictions):
        super().__init__()
        self.predictions = {name: torch.tensor(values) for name, values in predictions.items()}
        self.anchor = nn.Parameter(torch.zeros(()))
        self.register_buffer("epoch", torch.tensor(-1))

    def train(self, mode=True):
        super().train(mode)
        if mode:
            self.epoch.add_(1)
        return self

    def forward(self, x):
        if self.training:
            return {name: self.anchor.expand(len(x)) for name in self.predictions}
        rows = x[:, 0].long()
        return {name: values[self.epoch, rows] for name, values in self.predictions.items()}


class RecordingPlateau(torch.optim.lr_scheduler.ReduceLROnPlateau):
    """Plateau scheduler that records every metric value the trainer feeds it."""

    def __init__(self, optimizer):
        super().__init__(optimizer)
        self.seen = []

    def step(self, metrics, epoch=None):
        self.seen.append(float(metrics))
        super().step(metrics, epoch)


def run_trajectory(
    predictions,
    *,
    weights=None,
    patience=20,
    batch_size=2,
    empty_val=False,
    selection_metric=None,
    epoch_callback=None,
    plateau=False,
    require_checkpoint=False,
):
    model = ScriptedPredictions(predictions)
    epochs, rows = next(iter(model.predictions.values())).shape
    targets = list(predictions)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    scheduler = (
        RecordingPlateau(optimizer)
        if plateau
        else torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    )
    trainer = MultiHeadTrainer(
        model,
        optimizer,
        scheduler,
        MultiTargetLoss(target_names=targets, loss_weights=weights or {}),
        torch.device("cpu"),
        targets,
        patience=patience,
        log_every=1,
        epoch_callback=epoch_callback,
        require_checkpoint=require_checkpoint,
        # ``None`` exercises the default for the supplied target set.
        **({} if selection_metric is None else {"selection_metric": selection_metric}),
    )
    # Exercise the production resident batcher's full batches plus ragged tail.
    x = torch.arange(rows, dtype=torch.float32).reshape(-1, 1)
    y = {name: torch.zeros(rows) for name in targets}
    loader = _GPUResidentBatcher((x,), y, batch_size=batch_size, shuffle=False, drop_last=False)
    history = trainer.train(loader, [] if empty_val else loader, epochs)
    return trainer, history


@pytest.mark.parametrize("patience", [1, 20], ids=["early-stop", "epoch-limit"])
def test_restores_rmse_winner_when_mae_prefers_another_epoch(patience, monkeypatch, capsys):
    monkeypatch.delenv("FF_NN_FIXED_EPOCHS", raising=False)
    trainer, history = run_trajectory(
        {"yards": [[0.0, 0.0, 6.0], [2.5, 2.5, 2.5], [4.0, 4.0, 4.0]]},
        patience=patience,
        selection_metric="weighted_rmse",
    )
    assert np.argmin(history["val_mae_yards"]) == 0
    assert np.argmin(history["val_rmse_weighted"]) == 1
    assert history["val_rmse_yards"] == pytest.approx([np.sqrt(12), 2.5, 4.0])
    assert trainer.best_val_metric == pytest.approx(2.5)
    assert trainer.model.epoch.item() == 1
    assert trainer.epochs_without_improvement == 1
    assert "weighted_rmse:" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("weights", "expected_epoch", "expected_scores"),
    [(None, 0, [3.0, 4.5]), ({"yards": 0.1, "tds": 1.0}, 1, [4.2 / 1.1, 1.8 / 1.1])],
)
def test_checkpoint_metric_preserves_per_target_loss_weights(
    weights, expected_epoch, expected_scores
):
    trainer, history = run_trajectory(
        {"yards": [[2.0] * 3, [8.0] * 3], "tds": [[4.0] * 3, [1.0] * 3]},
        weights=weights,
        selection_metric="weighted_rmse",
    )
    assert history["val_rmse_weighted"] == pytest.approx(expected_scores)
    assert trainer.model.epoch.item() == expected_epoch


@pytest.mark.parametrize("batch_size", [2, 3])
def test_rmse_pools_validation_rows_before_taking_root(batch_size):
    _, history = run_trajectory({"yards": [[0.0, 0.0, 6.0]]}, batch_size=batch_size)
    assert history["val_rmse_yards"] == pytest.approx([np.sqrt(12)])
    assert history["val_mae_yards"] == pytest.approx([2.0])


def test_fixed_epoch_diagnostic_keeps_last_weights(monkeypatch):
    monkeypatch.setenv("FF_NN_FIXED_EPOCHS", "3")
    trainer, history = run_trajectory({"yards": [[1.0] * 3, [2.0] * 3, [3.0] * 3]}, patience=1)
    assert len(history["val_rmse_weighted"]) == 3
    assert trainer.best_val_metric == pytest.approx(1.0)
    assert trainer.model.epoch.item() == 2


@pytest.mark.parametrize("empty_val", [False, True], ids=["non-finite", "empty"])
def test_invalid_validation_never_saves_a_checkpoint(empty_val):
    trainer, history = run_trajectory({"yards": [[float("nan")] * 3]}, empty_val=empty_val)
    assert not np.isfinite(history["val_rmse_weighted"][0])
    assert trainer.best_model_state is None
    assert trainer.best_val_metric == float("inf")


@pytest.mark.parametrize("head", ["points_allowed", "yards_allowed"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_invalid_dst_head_cannot_win_checkpoint_selection(head, invalid, monkeypatch):
    monkeypatch.delenv("FF_NN_FIXED_EPOCHS", raising=False)
    predictions = {t: [[0.0] * 3 for _ in range(3)] for t in DST_CONFIG.targets}
    # Even the worst digitized tier would beat the finite first epoch.
    # The invalid value appears only in the validation loader's ragged tail.
    predictions["def_sacks"][0] = [20.0] * 3
    predictions[head][1][-1] = invalid
    reports = []
    trainer, history = run_trajectory(
        predictions, patience=1, epoch_callback=lambda epoch, score: reports.append(score)
    )
    assert reports == [20.0, np.inf]
    assert trainer.model.epoch.item() == 0
    selected = history["checkpoint_selection"]
    assert selected["epoch"] == 1
    assert selected["score"] == 20.0
    assert selected["validation_curve"] == [20.0, None]
    for fmt in ("ppr", "half_ppr", "standard"):
        for metric in ("rmse", "mae"):
            assert history[f"val_fantasy_{metric}_{fmt}"] == [20.0, np.inf]


def test_invalid_dst_head_without_a_finite_epoch_has_no_checkpoint():
    predictions = {t: [[0.0] * 3] for t in DST_CONFIG.targets}
    predictions["points_allowed"][0][0] = np.nan
    trainer, history = run_trajectory(predictions)
    assert trainer.best_model_state is None
    selected = history["checkpoint_selection"]
    assert selected["epoch"] is None
    assert selected["score"] is None
    assert selected["validation_metrics"] == {}
    assert selected["validation_curve"] == [None]


def test_scored_fit_cannot_return_unselected_weights(monkeypatch):
    monkeypatch.delenv("FF_NN_FIXED_EPOCHS", raising=False)
    with pytest.raises(RuntimeError, match="No finite validation checkpoint"):
        run_trajectory({"yards": [[float("nan")] * 3]}, require_checkpoint=True)


def test_perfect_validation_has_zero_rmse():
    trainer, history = run_trajectory({"yards": [[0.0] * 3]})
    assert history["val_rmse_weighted"] == [0.0]
    assert trainer.best_model_state is not None


@pytest.mark.parametrize("patience", [1, 20], ids=["early-stop", "epoch-limit"])
def test_fantasy_selector_restores_ppr_winner_but_keeps_loss_driven_hooks(patience):
    # The per-stat score favors one TD error over two reception errors;
    # PPR correctly prefers the two-point miss over the six-point miss.
    predictions = {t: [[0.0] * 3 for _ in range(3)] for t in RB_CONFIG.targets}
    predictions["rushing_tds"][0] = [1.0] * 3
    predictions["receptions"][1:] = [[2.0] * 3, [3.0] * 3]
    reports = []
    trainer, history = run_trajectory(
        predictions,
        weights=RB_CONFIG.loss_weights,
        patience=patience,
        plateau=True,
        epoch_callback=lambda epoch, value: reports.append((epoch, value)),
    )
    assert np.argmin(history["val_rmse_weighted"]) == 0
    assert history["val_selection_metric"] == [6.0, 2.0, 3.0]
    assert trainer.best_val_metric == 2.0
    assert trainer.model.epoch.item() == 1
    selection = history["checkpoint_selection"]
    assert selection["metric"] == "fantasy_rmse_ppr"
    assert selection["scoring_format"] == "ppr"
    assert selection["epoch"] == 2
    assert selection["score"] == 2.0
    assert selection["validation_metrics"]["val_fantasy_rmse_standard"] == 0.0
    assert selection["validation_metrics"]["val_fantasy_rmse_half_ppr"] == 1.0
    # The pruning callback receives the selection score (a tuner prunes on
    # the quantity it selects on); the plateau scheduler keeps consuming the
    # mixed validation loss exactly as before.
    assert reports == list(enumerate(history["val_selection_metric"]))
    assert trainer.scheduler.seen == history["val_loss"]
    assert history["val_loss"] != history["val_selection_metric"]


@pytest.mark.parametrize("patience", [1, 20], ids=["early-stop", "epoch-limit"])
def test_default_ppr_rmse_restores_a_different_checkpoint_from_ppr_mae(patience):
    predictions = {t: [[0.0] * 3 for _ in range(4)] for t in RB_CONFIG.targets}
    predictions["receptions"] = [[0.0, 0.0, 6.0], [2.5] * 3, [4.0] * 3, [5.0] * 3]
    trainer, history = run_trajectory(predictions, patience=patience)
    selection = history["checkpoint_selection"]
    assert np.argmin(history["val_fantasy_mae_ppr"]) == 0
    assert selection["metric"] == "fantasy_rmse_ppr"
    assert selection["epoch"] == 2
    assert selection["score"] == 2.5
    assert selection["score"] == min(selection["validation_curve"])
    assert len(selection["validation_curve"]) == (3 if patience == 1 else 4)
    # Run inference again with the returned weights. The script stores the
    # active epoch in a mutable buffer, so a shallow state snapshot fails here.
    with torch.no_grad():
        restored = trainer.model(torch.arange(3).reshape(-1, 1))["receptions"]
    assert restored.square().mean().sqrt().item() == selection["score"]


def test_fantasy_rmse_aggregates_errors_before_reduction():
    predictions = {t: [[0.0] * 3] for t in RB_CONFIG.targets}
    predictions["rushing_yards"] = [[60.0] * 3]
    predictions["fumbles_lost"] = [[3.0] * 3]
    _, history = run_trajectory(predictions, selection_metric="fantasy_rmse_ppr")
    assert history["val_rmse_weighted"][0] > 0.0
    assert history["val_fantasy_rmse_ppr"] == [0.0]


def test_fantasy_selector_rejects_incomplete_targets():
    with pytest.raises(ValueError, match="complete known position"):
        run_trajectory({"yards": [[0.0] * 3]}, selection_metric="fantasy_rmse_ppr")


def test_legacy_mae_selector_is_available_for_comparison():
    trainer, history = run_trajectory(
        {"yards": [[0.0, 0.0, 6.0], [2.5] * 3]}, selection_metric="weighted_mae"
    )
    assert trainer.model.epoch.item() == 0
    assert history["checkpoint_selection"]["metric"] == "weighted_mae"


def test_standalone_head_defaults_to_loss_weighted_rmse():
    trainer, history = run_trajectory({"yards": [[0.0, 0.0, 6.0], [2.5] * 3]})
    assert trainer.selection_metric == "weighted_rmse"
    assert history["checkpoint_selection"]["metric"] == "weighted_rmse"
    assert history["checkpoint_selection"]["scoring_format"] is None
    assert history["val_selection_metric"] == history["val_rmse_weighted"]
    assert trainer.model.epoch.item() == 1


@pytest.mark.parametrize("patience", [1, 20], ids=["early-stop", "epoch-limit"])
def test_weighted_mae_restores_legacy_winner_when_rmse_prefers_another(patience, monkeypatch):
    """The legacy selector remains reproducible when MAE and RMSE disagree."""
    monkeypatch.delenv("FF_NN_FIXED_EPOCHS", raising=False)
    trainer, history = run_trajectory(
        {"yards": [[0.0, 0.0, 6.0], [2.5, 2.5, 2.5], [4.0, 4.0, 4.0]]},
        patience=patience,
        selection_metric="weighted_mae",
    )
    # Epoch 1 has the lower MAE (2.0 vs 2.5) but the higher RMSE (sqrt(12) vs 2.5).
    assert history["val_mae_weighted"][:2] == pytest.approx([2.0, 2.5])
    assert np.argmin(history["val_rmse_weighted"]) == 1
    assert trainer.best_val_metric == pytest.approx(2.0)
    assert trainer.model.epoch.item() == 0
    assert history["val_selection_metric"] == history["val_mae_weighted"]
    selection = history["checkpoint_selection"]
    assert selection["metric"] == "weighted_mae"
    assert selection["scoring_format"] is None
    assert selection["epoch"] == 1
    assert selection["score"] == pytest.approx(2.0)
