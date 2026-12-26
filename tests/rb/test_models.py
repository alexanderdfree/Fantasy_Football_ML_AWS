"""Model contracts for RB raw stats."""

import numpy as np
import pytest

from src.rb.config import POSITION_CONFIG
from src.shared.models import GatedOrdinalTDClassifier, OrdinalTDClassifier, RidgeMultiTarget
from tests.shared.test_position_models import PositionModelChecks


class TestRBModels(PositionModelChecks):
    position = "RB"
    config = POSITION_CONFIG
    scales = {
        "rushing_tds": 2,
        "receiving_tds": 1,
        "rushing_yards": 100,
        "receiving_yards": 60,
        "receptions": 6,
        "fumbles_lost": 1,
    }
    overrides = {"rushing_tds": 32, "receiving_tds": 32}
    trainer_losses = {}


GATED_ORDINAL_TARGETS = POSITION_CONFIG.gated_ordinal_targets
ORDINAL_TARGETS = POSITION_CONFIG.ordinal_targets
TARGETS = POSITION_CONFIG.targets


def _make_td_data(n=200, mean_tds=0.6, seed=0):
    """Synthetic regression data where target is a Poisson-ish TD count."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 5)).astype(np.float32)
    lam = np.clip(mean_tds + 0.3 * X[:, 0], 0.05, 3.0)
    y = rng.poisson(lam).astype(np.float32)
    return X, y


@pytest.mark.unit
class TestOrdinalTDClassifierRawCounts:
    def test_fit_predict_with_count_class_values(self):
        """class_values=[0,1,2,3] (raw TD counts) — predictions bounded."""
        X, y = _make_td_data()
        clf = OrdinalTDClassifier(class_values=[0, 1, 2, 3], n_classes=4, alpha=1.0)
        clf.fit(X, y)
        preds = clf.predict(X)
        assert preds.shape == (len(X),)
        assert preds.min() >= 0
        # Empirical cap: expected TD value across the dataset should stay
        # well below the upper class_value even with noisy fits.
        assert preds.max() <= 5.0

    def test_labels_match_count_step_1(self):
        """With step=1 class_values, y=2.1 rounds to label 2."""
        clf = OrdinalTDClassifier(class_values=[0, 1, 2, 3], n_classes=4)
        labels = clf._points_to_labels(np.array([0.0, 0.4, 1.0, 2.1, 3.8]))
        np.testing.assert_array_equal(labels, [0, 0, 1, 2, 3])

    def test_labels_backward_compatible_step_6(self):
        """Legacy config (step=6 points) still maps correctly for old models."""
        clf = OrdinalTDClassifier(class_values=[0, 6, 12, 18], n_classes=4)
        labels = clf._points_to_labels(np.array([0.0, 5.9, 6.0, 11.9, 18.0]))
        np.testing.assert_array_equal(labels, [0, 1, 1, 2, 3])

    def test_uses_config_from_rb_ordinal_targets(self):
        """Both rushing_tds and receiving_tds entries have class_values=[0,1,2,3]."""
        for target, cfg in ORDINAL_TARGETS.items():
            assert cfg["class_values"] == [0, 1, 2, 3], (
                f"{target} ordinal class_values must be raw counts"
            )


@pytest.mark.unit
class TestGatedOrdinalRawCounts:
    def test_fit_predict_raw_counts(self):
        X, y = _make_td_data(n=300, seed=1)
        clf = GatedOrdinalTDClassifier(
            class_values=[0, 1, 2, 3], n_classes=4, alpha=1.0, clf_C=0.001
        )
        clf.fit(X, y)
        preds = clf.predict(X)
        assert preds.shape == (len(X),)
        assert preds.min() >= 0

    def test_gated_ordinal_targets_shape(self):
        """Both TD targets retargeted with class_values=[0,1,2,3]."""
        assert set(GATED_ORDINAL_TARGETS) == {"rushing_tds", "receiving_tds"}
        for cfg in GATED_ORDINAL_TARGETS.values():
            assert cfg["type"] == "gated_ordinal"
            assert cfg["class_values"] == [0, 1, 2, 3]


@pytest.mark.unit
class TestRidgeMultiTargetWithGatedOrdinal:
    """RidgeMultiTarget dispatches rushing_tds and receiving_tds to the gated
    ordinal classifier per ``GATED_ORDINAL_TARGETS``."""

    def test_construction_with_two_gated_td_targets(self):
        model = RidgeMultiTarget(
            target_names=TARGETS,
            alpha={t: 1.0 for t in TARGETS},
            classification_targets=GATED_ORDINAL_TARGETS,
        )
        # Both TD targets wrapped in GatedOrdinalTDClassifier.
        from src.shared.models import GatedOrdinalTDClassifier as _Gated

        assert isinstance(model._models["rushing_tds"], _Gated)
        assert isinstance(model._models["receiving_tds"], _Gated)
