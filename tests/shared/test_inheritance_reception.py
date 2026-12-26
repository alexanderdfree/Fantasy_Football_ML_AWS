"""Sparse feature scaling. See test_ztnb_reception_expectation for the paired count head."""

import joblib
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from src.shared.feature_build import MagnitudePreservingScaler, make_nn_scaler, scale_and_clip
from src.shared.pipeline import _scale_xs
from src.shared.registry import ALL_POSITIONS, get_config

pytestmark = pytest.mark.unit


def _sparse_training():
    # Both positive observations collapse to +4 under the old all-row z-score.
    x = np.zeros((100, 2), dtype=np.float64)
    x[:, 0] = np.arange(100)
    x[-2:, 1] = [5, 10]
    return x


def test_array_column_names_do_not_need_a_truth_value():
    cols = np.array(["ordinary", "inherited_opportunity"])
    assert type(make_nn_scaler(cols)) is StandardScaler
    assert make_nn_scaler(cols, ("inherited_opportunity",)).magnitude_indices == (1,)


def test_rejects_overlapping_scaler_policies_before_fit(monkeypatch):
    def unexpected_fit(*args, **kwargs):
        pytest.fail("overlapping scaler policies must be rejected before fitting")

    monkeypatch.setattr(StandardScaler, "fit", unexpected_fit)
    with pytest.raises(ValueError, match="game_status"):
        _scale_xs(
            np.ones((3, 2)),
            cfg={"nn_bounded_flag_range": 1.0},
            feature_cols=["practice_status", "game_status"],
            magnitude_features=("game_status",),
        )


def test_positive_magnitudes_survive_clipping_and_zero_stays_zero():
    train = _sparse_training()
    future = np.array([[1, 0], [1, 5.833333], [1, 20.297619], [1, 10000]])
    old = StandardScaler().fit(train)
    assert np.array_equal(scale_and_clip(old, future)[1:, 1], [4, 4, 4])
    scaler, (scaled_train, scaled_future) = _scale_xs(
        train,
        future,
        feature_cols=["ordinary", "inherited_opportunity"],
        magnitude_features=["inherited_opportunity"],
    )
    assert isinstance(scaler, MagnitudePreservingScaler)
    assert scaler.magnitude_scales_.tolist() == [7.5]
    assert scaled_future[0, 1] == 0
    assert np.all(np.diff(scaled_future[:, 1]) > 0)
    assert np.all(scaled_future[:, 1] < 4)
    np.testing.assert_array_equal(scaled_train[:, 0], scale_and_clip(old, train)[:, 0])
    np.testing.assert_array_equal(scaled_future[:, 0], scale_and_clip(old, future)[:, 0])


def test_scaler_roundtrip_train_only_and_in_place(tmp_path):
    train = _sparse_training()
    original = train.copy()
    scaler = MagnitudePreservingScaler((1,)).fit(train)
    future = np.array([[30.0, 6.0], [50.0, 20.0]])
    expected = scaler.transform(future)
    np.testing.assert_array_equal(train, original)
    np.testing.assert_allclose(scaler.inverse_transform(expected), future)
    in_place = future.copy()
    np.testing.assert_array_equal(scaler.transform(in_place, copy=False), expected)
    np.testing.assert_allclose(scaler.inverse_transform(expected.copy(), copy=False), future)
    # Inference data never enters the fitted magnitude scale.
    scaler.transform(np.array([[0.0, 1e9]]))
    assert scaler.magnitude_scales_.tolist() == [7.5]
    path = tmp_path / "scaler.pkl"
    joblib.dump(scaler, path)
    np.testing.assert_array_equal(scale_and_clip(joblib.load(path), future), expected)
    # Historical artifacts remain ordinary StandardScalers.
    old = StandardScaler().fit(train)
    joblib.dump(old, path)
    np.testing.assert_array_equal(
        scale_and_clip(joblib.load(path), future), np.clip(old.transform(future), -4, 4)
    )


def test_absent_features_and_zero_only_training():
    assert type(make_nn_scaler(["ordinary"], ["inherited_opportunity"])) is StandardScaler
    assert type(make_nn_scaler(["inherited_opportunity"], [])) is StandardScaler
    scaler = MagnitudePreservingScaler((0,)).fit(np.zeros((4, 1)))
    values = scaler.transform(np.array([[0], [1], [2]], dtype=float))[:, 0]
    assert values[0] == 0 and np.all(np.diff(values) > 0)
    with pytest.raises(ValueError, match="exact input columns"):
        _scale_xs(
            np.zeros((3, 2)),
            feature_cols=["inherited_opportunity"],
            magnitude_features=["inherited_opportunity"],
        )


@pytest.mark.parametrize("position", ALL_POSITIONS)
def test_magnitude_scaling_only_applies_to_wr(position):
    cfg = get_config(position)
    cols = cfg["get_feature_columns_fn"]()
    scaler = make_nn_scaler(cols, cfg["nn_magnitude_features"])
    assert isinstance(scaler, MagnitudePreservingScaler) == (position == "WR")
