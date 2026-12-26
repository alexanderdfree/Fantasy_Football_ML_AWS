"""Shared model behavior. Each position collects the same checks in its own CI shard.

The concrete classes in tests/{position}/test_models.py supply the position's
config and independent raw-stat examples. Dataset and persistence checks that
do not depend on position run once here.
"""

from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from src.shared.aggregate_targets import predictions_to_fantasy_points
from src.shared.evaluation import compute_metrics, compute_target_metrics
from src.shared.models import RidgeModel, RidgeMultiTarget
from src.shared.neural_net import MultiHeadNet
from src.shared.training import (
    MultiHeadTrainer,
    MultiTargetDataset,
    MultiTargetLoss,
    make_dataloaders,
)


@pytest.mark.unit
def test_ridge_artifact_layout_and_reload(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(128, 6))
    model = RidgeModel(alpha=1.0)
    model.fit(X, X[:, 0] - 0.5 * X[:, 1])
    model.save(str(tmp_path))
    assert (tmp_path / "ridge_model.pkl").is_file()
    scaler = joblib.load(tmp_path / "scaler.pkl")
    assert scaler.mean_.shape == scaler.scale_.shape == (6,)
    restored = RidgeModel(alpha=1.0)
    restored.load(str(tmp_path))
    test = rng.normal(size=(10, 6))
    preds = restored.predict(test)
    assert preds.shape == (10,)
    assert np.isfinite(preds).all()
    np.testing.assert_allclose(preds, model.predict(test))


@pytest.mark.unit
def test_dataset_single_row():
    dataset = MultiTargetDataset(
        np.array([[1.0, 2.0]], dtype=np.float32), {"passing_tds": np.array([6.0])}
    )
    assert len(dataset) == 1
    features, targets = dataset[0]
    assert isinstance(features, torch.Tensor)
    assert isinstance(targets, dict)
    torch.testing.assert_close(features, torch.tensor([1.0, 2.0]))
    assert targets["passing_tds"].item() == 6.0


@pytest.mark.unit
def test_loaders_batch_all_rows_with_aligned_targets():
    X = np.arange(128 * 3, dtype=np.float32).reshape(128, 3)
    y = {"passing_yards": X[:, 0], "rushing_yards": X[:, 1]}
    dataset = MultiTargetDataset(X, y)
    assert len(dataset) == 128
    features, targets = dataset[1]
    assert features.shape == (3,)
    assert set(targets) == set(y)
    train, val = make_dataloaders(
        X, y, X[:10], {name: values[:10] for name, values in y.items()}, batch_size=32
    )
    seen = []
    for features, targets in train:
        assert features.shape == (32, 3)
        torch.testing.assert_close(targets["passing_yards"], features[:, 0])
        torch.testing.assert_close(targets["rushing_yards"], features[:, 1])
        seen.extend(features[:, 0].tolist())
    assert sorted(seen) == X[:, 0].tolist()
    assert sum(len(features) for features, _ in val) == 10


class PositionModelChecks:
    """Inherited by each position. Keep numerical expectations outside production config."""

    @pytest.fixture
    def raw_examples(self):
        # Explicit stat names and typical magnitudes catch changes to the target schema.
        assert set(self.scales) == set(self.config.targets)
        rng = np.random.default_rng(42)
        X = rng.standard_normal((20, 5)).astype(np.float32)
        y = {name: rng.random(20).astype(np.float32) * scale for name, scale in self.scales.items()}
        return X, y

    @pytest.mark.unit
    def test_per_target_and_total_metrics(self, raw_examples):
        _, y = raw_examples
        with patch("src.shared.evaluation.compute_metrics", wraps=compute_metrics) as metrics:
            result = compute_target_metrics(y, y, self.config.targets)
        assert metrics.call_count == len(y) + 1
        assert result.keys() == {*y, "total"}
        for values in result.values():
            assert {"mae", "rmse", "r2", "unit"} <= values.keys()
            assert values["mae"] == values["rmse"] == 0.0

    @pytest.mark.unit
    @pytest.mark.parametrize("per_target", [False, True], ids=["uniform", "per-target"])
    def test_ridge_predictions_and_round_trip(self, raw_examples, tmp_path, per_target):
        X, y = raw_examples
        names = self.config.targets
        alpha = (
            dict(zip(names, np.geomspace(0.01, 500, len(names)), strict=True))
            if per_target
            else 1.0
        )
        model = RidgeMultiTarget(target_names=names, alpha=alpha)
        model.fit(X, y)
        predictions = model.predict(X)
        assert predictions.keys() == y.keys()
        assert all(values.shape == (len(X),) for values in predictions.values())
        single = model.predict(X[:1])
        assert single.keys() == y.keys()
        assert all(values.shape == (1,) for values in single.values())

        # Compare raw heads independently. Adding yards and counts cannot score a player.
        other = RidgeMultiTarget(target_names=names, alpha=1.0 if per_target else 100.0)
        other.fit(X, y)
        other_preds = other.predict(X)
        assert any(not np.allclose(predictions[t], other_preds[t]) for t in names)

        model.save(str(tmp_path))
        restored = RidgeMultiTarget(target_names=names)
        restored.load(str(tmp_path))
        actual = restored.predict(X)
        for name in names:
            np.testing.assert_allclose(actual[name], predictions[name], atol=1e-6)

    @pytest.mark.unit
    def test_ridge_importance(self, raw_examples):
        X, y = raw_examples
        model = RidgeMultiTarget(target_names=self.config.targets, alpha=1.0)
        model.fit(X, y)
        features = [f"feature_{i}" for i in range(X.shape[1])]
        importance = model.get_feature_importance(features)
        assert importance.keys() == y.keys()
        for series in importance.values():
            assert isinstance(series, pd.Series)
            assert set(series.index) == set(features)

    @pytest.mark.unit
    def test_constant_target(self, raw_examples):
        X, _ = raw_examples
        y = {name: np.full(len(X), i) for i, name in enumerate(self.scales)}
        model = RidgeMultiTarget(target_names=self.config.targets, alpha=1.0)
        model.fit(X, y)
        for name, values in model.predict(X).items():
            np.testing.assert_allclose(values, y[name], atol=1e-6)

    @pytest.mark.unit
    def test_missing_target_alpha_rejected(self):
        names = self.config.targets
        with pytest.raises(ValueError, match="missing keys"):
            RidgeMultiTarget(target_names=names, alpha={names[0]: 1.0})

    def _net(self, width, layers, **kwargs):
        return MultiHeadNet(
            input_dim=width,
            target_names=self.config.targets,
            backbone_layers=layers,
            non_negative_targets=self.config.nn_non_negative_targets,
            **kwargs,
        )

    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("training", "size", "scale"), [(True, 8, 1), (False, 1, 1), (False, 4, 1000)]
    )
    def test_forward_heads(self, training, size, scale):
        model = self._net(10, [32, 16], head_hidden=8, dropout=0.1)
        model.train(training)
        with torch.no_grad():
            out = model(torch.randn(size, 10) * scale)
        assert out.keys() == self.scales.keys()
        for name, values in out.items():
            assert values.shape == (size,)
            assert torch.isfinite(values).all(), name
            assert (values >= 0).all(), name

    @pytest.mark.unit
    @pytest.mark.parametrize("layers", [[128], [64, 32, 16]])
    def test_backbone_and_head_overrides(self, layers):
        model = self._net(10, layers, head_hidden=8, head_hidden_overrides=self.overrides)
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(4, 10))
        for name in self.scales:
            assert out[name].shape == (4,)
            assert (out[name] >= 0).all()
            assert model.heads[name][0].out_features == self.overrides.get(name, 8)

    @pytest.mark.unit
    @pytest.mark.parametrize("size", [1, 5])
    def test_predict_numpy(self, size):
        model = self._net(10, [16, 8])
        X = np.random.default_rng(42).standard_normal((size, 10)).astype(np.float32)
        preds = model.predict_numpy(X, torch.device("cpu"))
        assert preds.keys() == self.scales.keys()
        for values in preds.values():
            assert isinstance(values, np.ndarray)
            assert values.shape == (size,)

    @pytest.mark.unit
    @pytest.mark.parametrize("scale", [1, 0.01])
    def test_gradients_reach_input(self, scale):
        # Seed before layer initialization so the near-zero check is order independent.
        torch.manual_seed(0)
        model = self._net(5, [16], head_hidden=4, dropout=0.0)
        x = (torch.randn(4, 5) * scale).requires_grad_()
        out = model(x)
        sum(out[t].sum() for t in self.scales).backward()
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.isfinite(x.grad).all()
        assert (x.grad != 0).any()

    @pytest.mark.unit
    def test_dropout_effect(self):
        torch.manual_seed(0)
        model = self._net(10, [32, 16], dropout=0.5)
        x = torch.randn(8, 10)
        with torch.no_grad():
            train = model.train()(x)
            evaluate = model.eval()(x)
        assert any(not torch.allclose(train[t], evaluate[t]) for t in self.scales)

    @pytest.mark.unit
    def test_loss_components_and_gradients(self):
        torch.manual_seed(42)
        names = self.config.targets
        loss_fn = MultiTargetLoss(
            names, loss_weights=self.config.loss_weights, huber_deltas=self.config.huber_deltas
        )
        preds = {t: torch.randn(10, requires_grad=True) for t in names}
        targets = {t: torch.randn(10) for t in names}
        combined, components = loss_fn(preds, targets)
        assert isinstance(combined, torch.Tensor)
        assert combined.item() >= 0
        assert isinstance(components, dict)
        assert components.keys() == {f"loss_{t}" for t in names} | {"loss_combined"}
        assert all(isinstance(value, float) for value in components.values())
        combined.backward()
        for tensor in preds.values():
            assert tensor.grad is not None
            assert torch.isfinite(tensor.grad).all()
        perfect, _ = loss_fn(targets, targets)
        assert perfect.item() == pytest.approx(0, abs=1e-6)

    @pytest.mark.unit
    def test_each_weight_changes_its_own_loss_contribution(self):
        names = self.config.targets
        preds = {t: torch.ones(5) for t in names}
        targets = {t: torch.zeros(5) for t in names}
        weights = dict.fromkeys(names, 1.0)
        base, components = MultiTargetLoss(names, loss_weights=weights)(preds, targets)
        for name in names:
            heavy = MultiTargetLoss(names, loss_weights={**weights, name: 10.0})
            weighted, _ = heavy(preds, targets)
            assert weighted.item() == pytest.approx(base.item() + 9 * components[f"loss_{name}"])

    @pytest.mark.integration
    @pytest.mark.parametrize("shifted", [False, True], ids=["learning", "early-stop"])
    def test_cpu_trainer(self, shifted):
        # A small ordinary run should learn. A shifted validation set with a large
        # model should exhaust patience well before the 500-epoch budget.
        seed = 0 if shifted else 42
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        n, m, d = (32, 32, 3) if shifted else (64, 16, 5)
        X_train = rng.randn(n, d).astype(np.float32)
        X_val = rng.randn(m, d).astype(np.float32)
        names = self.config.targets
        y_train = {t: rng.randn(n).astype(np.float32) for t in names}
        y_val = {t: rng.randn(m).astype(np.float32) for t in names}
        if shifted:
            X_val = X_val * 5 + 10
            y_val = {t: values * 10 for t, values in y_val.items()}
        for values in (y_train, y_val):
            values["total"] = predictions_to_fantasy_points(self.position, values)
        train, val = make_dataloaders(X_train, y_train, X_val, y_val, batch_size=32)
        model = self._net(
            d,
            [256, 128] if shifted else [16, 8],
            head_hidden=64 if shifted else 4,
            dropout=0.0 if shifted else 0.1,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2 if shifted else 1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=2 if shifted else 3, factor=0.5
        )
        trainer = MultiHeadTrainer(
            model,
            optimizer,
            scheduler,
            MultiTargetLoss(names, loss_weights=self.config.loss_weights, **self.trainer_losses),
            torch.device("cpu"),
            target_names=names,
            patience=3 if shifted else 5,
        )
        budget = 500 if shifted else 20
        history = trainer.train(train, val, n_epochs=budget)
        assert isinstance(history, dict)
        assert {"train_loss", "val_loss"} <= history.keys()
        for name in names:
            assert {f"val_loss_{name}", f"val_mae_{name}"} <= history.keys()
        loss = history["train_loss"]
        assert 0 < len(loss) <= budget
        if shifted:
            assert len(loss) < budget
        else:
            assert loss[0] > loss[-1]
