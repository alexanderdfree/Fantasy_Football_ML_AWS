"""Host reductions must retain finite marginal forecasts and ordinary FP32 arithmetic."""

import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.shared.evaluation import compute_target_metrics
from tests.shared.test_checkpoint_rmse import run_trajectory

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("label_dtype", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("value,rows", [(1.2203462e37, 2), (1e19, 4), (1.2203462e37, 64)])
def test_marginal_forecasts_remain_finite_after_reporting(value, rows, label_dtype):
    # At mu=1, log_alpha=100 and gate logit -10, the marginal fits FP32
    # even though its square does not. Sums can overflow independently.
    observed = np.arange(1, rows + 1, dtype=label_dtype)
    forecast = np.full(rows, value, dtype=np.float32)
    with np.errstate(over="raise"):
        results = compute_target_metrics(
            {"receptions": observed}, {"receptions": forecast}, ["receptions"]
        )
    expected_error = forecast.astype(np.float64) - observed
    for key in ("receptions", "total"):
        assert results[key]["mae"] == pytest.approx(np.abs(expected_error).mean())
        assert results[key]["rmse"] == pytest.approx(np.sqrt(np.mean(expected_error**2)))
        assert results[key]["r2"] == pytest.approx(
            1 - np.sum(expected_error**2) / np.sum((observed - observed.mean()) ** 2)
        )
    assert forecast.dtype == np.float32


def test_weighted_rmse_can_select_finite_marginal_on_ragged_batches(monkeypatch):
    monkeypatch.delenv("FF_NN_FIXED_EPOCHS", raising=False)
    with np.errstate(over="raise"):
        trainer, history = run_trajectory(
            {"receptions": [[1.2203462e37, 0.0, 0.0], [1.0e37] * 3]},
            selection_metric="weighted_rmse",
        )
    assert history["val_rmse_receptions"][0] == pytest.approx(1.2203462e37 / np.sqrt(3))
    assert history["val_rmse_weighted"] == pytest.approx(history["val_rmse_receptions"])
    assert trainer.best_epoch == 1


def test_ordinary_marginal_metrics_preserve_fp32():
    values = [1.12, 2.2, 5.54]
    forecast = np.array(values, dtype=np.float32)
    observed = np.array([1, 2, 3], dtype=np.float32)
    metrics = compute_target_metrics(
        {"receptions": observed}, {"receptions": forecast}, ["receptions"]
    )["receptions"]
    assert metrics["mae"] == mean_absolute_error(observed, forecast)
    assert metrics["rmse"] == root_mean_squared_error(observed, forecast)
    assert metrics["r2"] == r2_score(observed, forecast)
    _, history = run_trajectory({"receptions": [values]}, selection_metric="weighted_rmse")
    rmse = history["val_rmse_receptions"][0]
    assert isinstance(rmse, np.float32)
    assert rmse == np.sqrt(np.mean(forecast**2))
