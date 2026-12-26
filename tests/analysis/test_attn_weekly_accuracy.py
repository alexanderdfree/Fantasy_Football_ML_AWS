"""Unit tests for the ATTN week-by-week / subgroup accuracy helpers.

Import-smoke (so signature drift fails the unit shard, not PR review) plus pure
aggregation tests on a synthetic test_df — no pipeline run, no torch import.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis import attn_weekly_accuracy as awa

pytestmark = pytest.mark.unit


def _synthetic() -> pd.DataFrame:
    """Two positions, two seeds, four weeks; ATTN deliberately best on QB."""
    rng = np.random.default_rng(0)
    rows = []
    for pos in ["QB", "RB"]:
        for seed in [42, 123]:
            for wk in [1, 5, 14, 17]:
                for _ in range(8):
                    actual = float(rng.uniform(0, 30))
                    rows.append(
                        {
                            "position": pos,
                            "seed": seed,
                            "player_id": f"{pos}{rng.integers(1000)}",
                            "season": 2024,
                            "week": wk,
                            "fantasy_points": actual,
                            # ATTN closest to actual on QB, Ridge worst.
                            "pred_attn_nn_total": actual + (0.5 if pos == "QB" else 3.0),
                            "pred_ridge_total": actual + 4.0,
                            "pred_nn_total": actual + 2.0,
                            "pred_lgbm_total": actual + 1.5,
                        }
                    )
    return pd.DataFrame(rows)


def test_import_smoke_exposes_cli_and_constants():
    assert hasattr(awa, "main")
    assert awa.ATTN == "Attention NN"
    assert awa.ATTN in awa.MODELS
    assert set(awa.PEERS) == {"Ridge", "NN", "LightGBM"}


def test_models_in_only_returns_present_columns():
    df = _synthetic().drop(columns=["pred_lgbm_total"])
    models = awa._models_in(df)
    assert "LightGBM" not in models
    assert "Attention NN" in models


def test_metric_by_averages_over_seeds():
    df = _synthetic()
    agg = awa._metric_by(df, ["position"], "mae")
    # One row per (position, model).
    assert len(agg) == df["position"].nunique() * len(awa._models_in(df))
    qb_attn = agg[(agg["position"] == "QB") & (agg["model"] == awa.ATTN)]
    # ATTN is a constant +0.5 from actual on QB -> MAE ~= 0.5, std ~= 0 over seeds.
    assert qb_attn["mean"].iloc[0] == pytest.approx(0.5, abs=1e-9)
    assert qb_attn["std"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_attn_vs_best_peer_reports_point_differences():
    df = _synthetic()
    agg = awa._metric_by(df, ["position"])
    cmp = awa._attn_vs_best_peer(agg, "position")
    assert cmp.loc["QB", "attn_minus_peer"] == pytest.approx(-1.0)
    assert cmp.loc["RB", "attn_minus_peer"] == pytest.approx(1.5)
    assert cmp.loc["RB", "best_peer"] == "LightGBM"


def test_weekly_position_and_phase_use_same_rmse_peer_for_mae():
    df = _synthetic().query('position == "QB"').copy()
    # LightGBM's MAE is lower than NN's, but its RMSE is higher.
    df["pred_lgbm_total"] = df["fantasy_points"] + np.tile([0, 0, 0, 6], len(df) // 4)
    out = []
    awa._section_overall(df, out)
    awa._section_attn_position(df, out)
    awa._section_weekly(df, out, figdir=None)
    awa._section_week_phase(df, out)
    text = "\n".join(out)
    assert "| ALL | RMSE | 4.000 | 2.000 | 0.500 | 3.000 |" in text
    assert "| ALL | MAE | 4.000 | 2.000 | 0.500 | 1.500 |" in text
    for label in ["QB", "1", "QB | early (W1-4)"]:
        assert f"| {label} | 0.500 | NN | 2.000 | -1.500 | 0.500 | 2.000 |" in text
    assert "ATTN wins" not in text and "beats" not in text


def test_default_rmse_takes_root_within_each_seed():
    df = _synthetic().query('position == "QB"').copy()
    df["pred_nn_total"] = df["fantasy_points"] + np.where(df.seed.eq(42), 1.0, 3.0)
    agg = awa._metric_by(df, [])
    assert agg.set_index("model").loc["NN", "mean"] == pytest.approx(2.0)


def test_fmt_handles_nan():
    assert awa._fmt(float("nan")) == "nan"
    assert awa._fmt(1.23456) == "1.235"


# --------------------------------------------------------------------------- #
# Expert-overlay path (ESPN + RotoWire) — pure helpers, no network
# --------------------------------------------------------------------------- #
def test_overlay_scores_identical_components_across_seeds(monkeypatch):
    from src.analysis import comparison_frames, reused_run

    raw = pd.DataFrame(
        {
            "position": "WR",
            "player_id": ["a", "b", "c"],
            "season": 2025,
            "week": [1, 2, 19],
            "receptions": [2.0, 0.0, 1.0],
            "receiving_yards": 0.0,
            "receiving_tds": 0.0,
            "fumbles_lost": 0.0,
            "rushing_yards": [130, 0, 0],
            "fantasy_points": [15, 0, 1],
            "pred_nn_total": [15.0, 0.0, 1.0],
        }
    )
    for col in ("receptions", "receiving_yards", "receiving_tds", "fumbles_lost"):
        raw[f"pred_nn_{col}"] = raw[col]
    monkeypatch.setattr(reused_run, "run_position", lambda *a, **kw: {"test_df": raw})
    monkeypatch.setattr(comparison_frames, "load_espn_with_gsis_id", lambda _: raw)
    monkeypatch.setattr(comparison_frames, "load_sleeper_with_gsis_id", lambda _: raw)
    parts = [awa._run_position("WR", seed, "half_ppr") for seed in [7, 42]]
    matched = comparison_frames.attach_offense_experts(pd.concat(parts), "half_ppr")
    assert matched.fantasy_points.tolist() == [15, 0, 1] * 2
    assert matched.shared_fantasy_points.dropna().tolist() == [1, 0] * 2
    assert matched.shared_pred_nn_total.dropna().tolist() == [1, 0] * 2
    for col in awa.EXPERTS.values():
        assert matched.loc[matched.week.eq(1), col].tolist() == [1, 1]
        assert matched.loc[matched.week.eq(2), col].isna().all()


def _synthetic_with_experts() -> pd.DataFrame:
    df = _synthetic()
    # RotoWire closest, ESPN worst — and only on offense (QB/RB here).
    df["pred_rotowire_total"] = df["fantasy_points"] + 0.2
    df["pred_espn_total"] = df["fantasy_points"] + 5.0
    return df


def test_metric_by_accepts_explicit_expert_models():
    df = _synthetic_with_experts()
    agg = awa._metric_by(df, ["position"], "mae", awa.MODELS_AND_EXPERTS)
    sleeper = agg[agg["model"] == "RotoWire"]
    assert not sleeper.empty
    assert sleeper["mean"].iloc[0] == pytest.approx(0.2, abs=1e-9)


def test_experts_section_ranks_matched_sources_by_rmse(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    df = _synthetic_with_experts()
    # ESPN has higher MAE (5 vs 3), but lower RMSE (5 vs 6).
    df["pred_rotowire_total"] = df["fantasy_points"] + np.tile([0, 0, 0, 12], len(df) // 4)
    missing = df.iloc[[0]].assign(pred_espn_total=np.nan, pred_rotowire_total=1000.0)
    df = pd.concat([df, missing], ignore_index=True)
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **kw: figures.append(fig))
    out: list[str] = []
    awa._section_experts_weekly(df, out, figdir=tmp_path)
    text = "\n".join(out)
    assert text.index("### Per-week RMSE") < text.index("### Per-week MAE")
    assert text.index("| ESPN *(expert)* | 5.000 | 5.000 |") < text.index(
        "| RotoWire *(expert)* | 6.000 | 3.000 |"
    )
    assert "| best |" not in text
    assert "without paired confidence intervals" in text
    chart = figures[0].axes[0]
    assert "RMSE" in chart.get_title() and "RMSE" in chart.get_ylabel()
    rotowire = next(line for line in chart.lines if line.get_label() == "RotoWire")
    np.testing.assert_allclose(rotowire.get_ydata(), 6.0)


def test_experts_section_handles_missing_columns():
    out: list[str] = []
    awa._section_experts_weekly(_synthetic(), out, figdir=None)
    assert "run with `--experts`" in "\n".join(out)


def test_missing_model_does_not_create_a_comparison():
    df = _synthetic_with_experts().drop(columns=[awa.MODELS[awa.ATTN]])
    out = []
    awa._section_attn_position(df, out)
    awa._section_experts_weekly(df, out, figdir=None)
    text = "\n".join(out)
    assert "No comparison available" in text
    assert "No player-weeks with all model" in text
