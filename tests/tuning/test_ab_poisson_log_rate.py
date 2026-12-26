"""The sparse-head comparison must retain the diagnostics it is testing."""

import pandas as pd
import pytest

from src.shared.comparison_scoring import scoring_components
from src.shared.comparison_truth import attach_comparison_actuals
from src.tuning import ab_poisson_log_rate as spec

pytestmark = pytest.mark.unit


def test_cli_defaults_to_eager_for_head_diagnostics(monkeypatch):
    calls = []
    monkeypatch.setattr(spec, "ab_main", lambda name, argv: calls.append((name, argv)))
    spec.main(["--positions", "RB", "--seeds", "42"])
    assert calls == [
        (
            "src.tuning.ab_poisson_log_rate",
            ["--no-stacked-seeds", "--positions", "RB", "--seeds", "42"],
        )
    ]


def _frame(position):
    raw = pd.DataFrame({name: [0.0, 0.0, 7.0] for name in scoring_components(position)})
    frame = pd.concat([raw, raw.add_prefix("pred_nn_"), raw.add_prefix("pred_attn_nn_")], axis=1)
    return frame.assign(
        season_type=["REG", "REG", "POST"],
        fantasy_points=999.0,
        pred_nn_total=111.0,
        pred_attn_nn_total=222.0,
    )


def test_missing_attention_head_diagnostics_fail_instead_of_succeeding():
    frame = _frame("RB").drop(columns="pred_attn_nn_fumbles_lost")
    with pytest.raises(ValueError, match="pred_attn_nn_fumbles_lost.*eager"):
        spec.metric_fn({"test_df": frame}, "RB")


@pytest.mark.parametrize(
    "cfg", [{"head_losses": {"fumbles_lost": "poisson_nll"}}, {"poisson_targets": ["fumbles_lost"]}]
)
def test_both_models_report_zero_fraction_and_calibration(monkeypatch, cfg):
    monkeypatch.setattr(spec, "get_config", lambda pos: cfg)
    frame = _frame("RB").assign(fumbles_lost=[0, 1, 7], pred_attn_nn_fumbles_lost=0.5)
    metrics = spec.metric_fn({"test_df": frame}, "RB")
    assert metrics["NN:fumbles_lost"]["zero_fraction"] == 1
    assert metrics["NN:fumbles_lost"]["bias"] == -0.5
    assert metrics["Attention NN:fumbles_lost"]["zero_fraction"] == 0
    assert metrics["Attention NN:fumbles_lost"]["bias"] == 0
    assert metrics["NN"]["n"] == 2
    assert metrics["NN"]["bias"] == 1.0
    assert metrics["Attention NN"]["bias"] == 0


def test_dst_ignores_unshared_points_allowed_on_both_sides():
    frame = _frame("DST").assign(points_allowed=42.0, pred_nn_points_allowed=0.0)
    metrics = spec.metric_fn({"test_df": frame}, "DST")
    assert metrics["NN"]["mae"] == metrics["Attention NN"]["mae"] == 0
    assert metrics["NN:def_safeties"]["n"] == 2
    assert frame["fantasy_points"].eq(999.0).all()
    with pytest.raises(ValueError, match="Shared forecast components unavailable"):
        spec.metric_fn({"test_df": frame.drop(columns="pred_nn_yards_allowed")}, "DST")


def test_missing_observation_before_fills_cannot_fall_back_to_full_points():
    frame = attach_comparison_actuals(_frame("RB"), "RB", pd.Series([True, False, True]))
    with pytest.raises(ValueError, match="Shared actual components unavailable"):
        spec.metric_fn({"test_df": frame}, "RB")
