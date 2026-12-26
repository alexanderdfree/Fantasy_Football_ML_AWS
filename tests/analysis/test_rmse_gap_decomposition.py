"""Offline MSE attribution, cohort and signal tests."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis import rmse_gap_decomposition as mod

pytestmark = pytest.mark.unit


def test_weights_are_ppr_scoring():
    """Per-target weights equal the PPR scoring dict (6/TD, 1/rec, 0.1/yd, -2/fum)."""
    w = mod._weights("RB")
    assert w["rushing_tds"] == 6.0
    assert w["receiving_tds"] == 6.0
    assert w["rushing_yards"] == pytest.approx(0.1)
    assert w["receiving_yards"] == pytest.approx(0.1)
    assert w["receptions"] == 1.0
    assert w["fumbles_lost"] == -2.0
    # WR has no rushing heads.
    assert set(mod._weights("WR")) == {
        "receiving_tds",
        "receiving_yards",
        "receptions",
        "fumbles_lost",
    }


@pytest.mark.parametrize("factor", [1, 0.5])
def test_perfect_linear_relation_recovers_affine_floor(factor):
    y = np.arange(1, 6)
    stats = mod._signal_stats(y, factor * y)
    assert stats["corr"] == pytest.approx(1)
    assert stats["slope"] == pytest.approx(1 / factor)
    assert stats["rmse"] == pytest.approx((1 - factor) * np.sqrt(11))
    assert stats["recal_rmse"] == pytest.approx(0, abs=1e-4)


def test_signal_stats_constant_prediction_degrades_gracefully():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    pred = np.full_like(y, 3.0)  # zero variance → corr undefined
    s = mod._signal_stats(y, pred)
    assert math.isnan(s["corr"])
    assert s["recal_rmse"] == pytest.approx(s["rmse"])  # no rescale can help


@pytest.mark.parametrize("model", ["nn", "lgbm", "ridge"])
def test_exact_decomposition_uses_each_models_training_objective(model):
    rng = np.random.default_rng(0)
    weights = mod._weights("RB")
    data = {}
    for target in weights:
        data[target] = rng.uniform(0, 5, 40)
        data[f"pred_{model}_{target}"] = rng.uniform(0, 5, 40)
    df = pd.DataFrame(data)
    df["fantasy_points"] = sum(weights[t] * df[t] for t in weights)
    df[f"pred_{model}_total"] = sum(weights[t] * df[f"pred_{model}_{t}"] for t in weights)
    heads, contributions = mod._decompose(df, "RB", model)
    residual = df[f"pred_{model}_total"] - df["fantasy_points"]
    np.testing.assert_allclose(contributions.sum(axis=1), residual)
    assert heads.contrib_mse.sum() == pytest.approx((residual**2).mean())
    assert heads.share_pct.sum() == pytest.approx(100)
    assert set(heads.index) == set(weights)
    assert heads.nn_loss["rushing_tds"] == "Poisson-NLL"
    assert heads.nn_loss["rushing_yards"] == "MSE"
    assert heads.nn_loss["receptions"] == "hurdle-NegBin"
    if model == "nn":
        assert heads.loss.equals(heads.nn_loss)
    else:
        assert set(heads.loss) == {"L2 (regression)" if model == "lgbm" else "L2"}


def test_cli_selects_top30_before_coverage_and_uses_one_matched_slate(monkeypatch, capsys):
    frame = pd.DataFrame(
        {
            "position": "WR",
            "season": 2025,
            "week": 1,
            "player_id": list(range(31)),
            "fantasy_points": 1000,
            "receiving_yards": np.arange(31) * 10,
            "receiving_tds": 0,
            "receptions": 0,
            "fumbles_lost": 0,
            "rushing_yards": 1000,
        }
    )
    for target in mod._weights("WR"):
        frame[f"pred_lgbm_{target}"] = frame[target]
    frame["pred_lgbm_total"] = np.arange(31, dtype=float)
    frame.loc[30, "pred_lgbm_total"] = np.nan
    extra = frame.iloc[[0]].assign(week=19, receiving_yards=9999)
    calls = []

    def load(*args):
        calls.append(args[0])
        return pd.concat([frame, extra])

    monkeypatch.setattr(mod, "read_splits", lambda: (None, None, None))
    monkeypatch.setattr(mod, "build_test_df_from_artifacts", load)

    monkeypatch.setattr(
        mod.comparison_frames, "load_sleeper_with_gsis_id", lambda seasons: frame.drop(1)
    )
    monkeypatch.setattr(
        mod.comparison_frames, "load_espn_with_gsis_id", lambda seasons: frame.drop(29)
    )
    mod._main(["--positions", "WR", "--with-experts"])
    text = capsys.readouterr().out
    assert calls == ["WR"]
    assert "29 shared model player-weeks" in text
    assert [
        line.split()[:3] for line in text.splitlines() if line.strip().startswith("overall ")
    ] == [["overall", name, "27"] for name in ("lgbm", "rotowire", "espn")]
