"""Chronology, fixed budgets and output isolation for the optional final fit."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.shared import pipeline
from src.shared.models import LightGBMMultiTarget, RidgeMultiTarget
from src.shared.registry import get_config
from src.shared.training import MultiHeadTrainer, MultiTargetLoss
from src.training.context import RunContext
from src.training.contracts import PreparedDataset, training_result
from src.training.refit import _budget, run_refit

pytestmark = pytest.mark.unit


def _frame(*years):
    return pd.DataFrame({"season": years, "player_id": "A", "week": 1, "season_type": "REG"})


def _full_seasons(*years):
    rows = [(year, week) for year in years for week in range(1, 19 if year >= 2021 else 18)]
    return pd.DataFrame(rows, columns=["season", "week"]).assign(
        player_id="A", position="QB", season_type="REG"
    )


def _history(epoch):
    return {"checkpoint_selection": {"epoch": epoch, "fixed_epochs": False, "score": 3.0}}


@pytest.mark.parametrize("position", ("QB", "RB", "WR", "TE", "K", "DST"))
@pytest.mark.parametrize("window", [None, 6])
def test_isolated_two_pass_fit(monkeypatch, tmp_path, position, window):
    calls = []
    context = RunContext(tmp_path, tmp_path, reuse_results=True)
    test = _frame(2025)
    first = 2015 if position == "K" else 2013

    def capture(pos, cfg, train, val, score, seed, *, context):
        calls.append((context, train, val, score))
        assert context.seed == seed == 7
        assert not context.reuse_results
        controls = cfg["experimental_options"]
        if len(calls) == 1:
            assert controls == {"fit_without_score": True}
            assert score is None and context.artifact_sink is None
        else:
            assert not controls["fit_without_score"] and score is not test
            pd.testing.assert_frame_equal(score, test)
            assert val.empty and context.artifact_sink is not None
            assert controls["refit_budget"] == {
                "ridge": {"a": 3.0},
                "lgbm": {"a": 5},
                "nn": 2,
                "attn_nn": 7,
            }
        return training_result(
            {"history": _history(2), "attn_history": _history(7)},
            cfg,
            SimpleNamespace(data_id="input"),
            {
                "ridge": SimpleNamespace(selected_alphas=lambda: {"a": 3.0}),
                "lgbm": SimpleNamespace(tree_budget=lambda: {"a": 5}),
                "nn": object(),
                "attn_nn": object(),
            },
            context,
        )

    monkeypatch.setattr(pipeline, "run_pipeline", capture)
    cfg = get_config(position)
    result = run_refit(
        position,
        cfg,
        _frame(*range(first, 2024)),
        _frame(2024),
        test,
        7,
        context=context,
        window=window,
    )
    selection, final = calls
    assert list(selection[1].season) == list(range(2018 if window else first, 2024))
    assert list(final[1].season) == list(range(2019 if window else first, 2025))
    assert list(selection[2].season) == [2024]
    assert result["refit"]["role"] == "retrospective"
    assert result["refit"]["score_year"] == 2025
    assert result["refit"]["fit_through"] == 2024
    assert result["refit"]["output_dir"] == str(final[0].output_dir(position))
    assert final[0].output_root.is_relative_to(tmp_path / "retrospective" / "2025")
    assert "refit_budget" not in cfg


def test_forward_fit_never_reads_a_test_frame_or_selects_twice(monkeypatch, tmp_path):
    """Exercise both real branch dispatches. No fitting or file I/O."""
    prepared_calls, grid, fitted, written = [], [], [], []
    cfg = dict(
        get_config("QB"), train_base_nn=False, train_lightgbm=False, train_attention_nn=False
    )

    def prepare(position, recipe, train, val, test):
        assert test is None
        prepared_calls.append((train.copy(), val.copy()))
        x = np.ones((len(train), 1))
        return PreparedDataset(
            x, x[: len(val)], None, {}, {}, None, train, val, None, ("x",), "identity"
        )

    def tune(*args, **kwargs):
        grid.append(True)
        return {name: 23.0 for name in cfg["targets"]}

    def fake_fit(model, x, truth):
        fitted.append((model, len(x)))

    def write(directory, *args):
        written.append(directory)
        return {"ridge": "forward-id"}

    monkeypatch.setattr(pipeline, "_prepare_position_data", prepare)
    monkeypatch.setattr(pipeline, "_tune_ridge_alphas_cv", tune)
    monkeypatch.setattr(RidgeMultiTarget, "fit", fake_fit)
    monkeypatch.setattr(pipeline, "save_artifacts", write)
    result = run_refit(
        "QB",
        cfg,
        _full_seasons(*range(2013, 2025)),
        _full_seasons(2025),
        context=RunContext(tmp_path, tmp_path),
    )
    assert len(grid) == 1
    assert [n for _, n in fitted] == [8 * 17 + 4 * 18, 8 * 17 + 5 * 18]
    assert fitted[0][0] is not fitted[1][0]
    assert fitted[1][0].selected_alphas() == fitted[0][0].selected_alphas()
    assert [list(val.season.unique()) for _, val in prepared_calls] == [[2025], []]
    assert result["refit"]["score_year"] is None
    assert result["refit"]["role"] == "forward"
    assert written == [result["refit"]["output_dir"]]
    assert str(tmp_path / "forward" / "2026") in written[0]
    assert result.recipe["train_refit_policy"]["validation_through"] == 2025
    assert result["model_bundle_ids"] == {"ridge": "forward-id"}
    assert result.predictions == result.metrics == {}
    assert "test_df" not in result


@pytest.mark.parametrize("incomplete", [2020, 2025])
def test_forward_rejects_incomplete_position_weeks(incomplete):
    frame = _full_seasons(*range(2013, 2026))
    last = 17 if incomplete < 2021 else 18
    frame.loc[frame.season.eq(incomplete) & frame.week.eq(last), "position"] = "WR"
    with pytest.raises(ValueError, match=f"QB {incomplete} forward training"):
        run_refit("QB", get_config("QB"), frame[frame.season < 2025], frame[frame.season == 2025])


def test_refit_rejects_overlap_and_missing_years():
    with pytest.raises(ValueError, match="chronological"):
        run_refit("QB", {}, _frame(*range(2013, 2024)), _frame(2024), _frame(2024))
    with pytest.raises(ValueError, match="chronological"):
        run_refit("QB", {}, _frame(2020, 2023), _frame(2024), window=6)


def test_refit_records_only_selected_regularization_for_hybrid_ridge():
    cfg = get_config("RB")
    special = cfg["classification_targets"]
    assert special
    alpha = {target: 2.5 for target in cfg["targets"] if target not in special}
    model = RidgeMultiTarget(cfg["targets"], alpha=alpha, classification_targets=special)
    assert model.selected_alphas() == alpha


@pytest.mark.parametrize(
    "epoch, score, fixed", [(None, None, False), (2, np.inf, False), (2, 0.5, True)]
)
def test_refit_needs_a_finite_winning_epoch(epoch, score, fixed):
    class Result(dict):
        models = {"ridge": None, "lgbm": None, "nn": object(), "attn_nn": None}

    result = Result(
        history={"checkpoint_selection": {"score": score, "epoch": epoch, "fixed_epochs": fixed}}
    )
    with pytest.raises(ValueError, match="finite validation winner"):
        _budget(result)


@pytest.mark.parametrize("metric", ["per_target", "fantasy_rmse_ppr"])
def test_lgbm_fixed_refit_uses_each_selected_prefix_without_validation(metric):
    seen = {}

    class FakeTree:
        def __init__(self, name, best):
            self.name, self.best_iteration_ = name, best

        def set_params(self, *, n_estimators):
            self.trees = n_estimators

        def fit(self, features, target):
            seen[self.name] = self.trees
            self.best_iteration_ = 0
            self.booster_ = SimpleNamespace(current_iteration=lambda: self.trees)

    model = LightGBMMultiTarget(["a", "b"], selection_metric=metric)
    model._models = {"a": FakeTree("a", 3), "b": FakeTree("b", 7)}
    if metric != "per_target":
        model.selected_iterations = {"a": 2, "b": 5}
    budget = model.tree_budget()
    assert budget == ({"a": 3, "b": 7} if metric == "per_target" else {"a": 2, "b": 5})
    model.fit([[0]], {"a": [1], "b": [0]}, fixed_iterations=budget)
    assert model.selected_iterations == seen == budget
    with pytest.raises(ValueError, match="cannot consume"):
        model.fit([[0]], {}, X_val=[[0]], y_val_dict={}, fixed_iterations=budget)
    with pytest.raises(ValueError, match="tree budget"):
        model.fit([[0]], {}, fixed_iterations={"a": 2})


def test_nn_refit_runs_frozen_budget_without_validation(monkeypatch):
    from tests.shared.test_checkpoint_rmse import ScriptedPredictions

    model = ScriptedPredictions({"yards": [[42.0]]})
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    trainer = MultiHeadTrainer(
        model,
        optimizer,
        scheduler,
        MultiTargetLoss(["yards"], {}),
        torch.device("cpu"),
        ["yards"],
        patience=1,
        refit=True,
    )
    loader = [(torch.zeros((3, 1)), {"yards": torch.ones(3)})]
    monkeypatch.setenv("FF_NN_FIXED_EPOCHS", "20")
    history = trainer.train(loader, None, 3)
    assert len(history["train_loss"]) == 3
    assert history["val_selection_metric"] == []
    assert history["checkpoint_selection"]["epoch"] == 3
    assert trainer.best_model_state is None and model.epoch.item() == 2
    assert scheduler.last_epoch == 3
    with pytest.raises(ValueError, match="cannot use validation"):
        trainer.train(loader, loader, 3)


@pytest.mark.parametrize(("attention", "selected"), [(None, 2), ("flat", 4), ("nested", 4)])
def test_refit_keeps_onecycle_horizon_and_uses_family_epoch(monkeypatch, attention, selected):
    cfg = dict(get_config("K"), refit_budget={"nn": 2, "attn_nn": 4})
    loader = [None] * 7

    class Capture:
        def __init__(self, *, refit, scheduler, allow_cuda_graph, **kwargs):
            assert refit
            assert allow_cuda_graph == (attention != "nested")
            assert scheduler.total_steps == cfg["nn_epochs"] * len(loader)

        def train(self, train_loader, val_loader, n_epochs):
            assert train_loader is loader and val_loader is None
            assert n_epochs == selected
            return {"reached": True}

    monkeypatch.setattr(pipeline, "MultiHeadTrainer", Capture)
    history = pipeline._run_nn_training(
        model=torch.nn.Linear(1, 1),
        train_loader=loader,
        val_loader=[],
        cfg=cfg,
        targets=cfg["targets"],
        attention=attention,
    )
    assert history["reached"]
