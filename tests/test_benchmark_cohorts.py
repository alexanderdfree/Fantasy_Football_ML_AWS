"""Unit tests for ``build_cohorts`` (tracked cohort metrics, #1102/#1106).

The block computes per-cohort, per-model fantasy-point bias/MAE from
``result["test_df"]`` at benchmark time. These tests pin the mask semantics,
the column-presence guards (RB lacks ``is_returning_from_absence`` by design;
K/DST frames lack skill contextual columns), and the empty/degenerate shapes —
no model is trained.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.shared.evaluation_cohorts import build_cohorts

pytestmark = pytest.mark.unit

_N = 8


def _frame(**overrides) -> pd.DataFrame:
    actual = np.linspace(5.0, 19.0, _N)
    df = pd.DataFrame(
        {
            "player_id": [f"p{i}" for i in range(_N)],
            "season": [2025] * _N,
            "week": [1, 1, 2, 3, 4, 5, 6, 7],
            "fantasy_points": actual,
            "passing_yards": 0.0,
            "passing_tds": 0.0,
            "interceptions": 0.0,
            "rushing_yards": actual * 10,
            "rushing_tds": 0.0,
            "receiving_yards": 0.0,
            "receiving_tds": 0.0,
            "receptions": 0.0,
            "fumbles_lost": 0.0,
            # Ridge predicts exactly +1 over actual on every row -> bias +1.0.
            "pred_ridge_total": actual + 1.0,
            "pred_nn_total": actual - 0.5,
            "pred_attn_nn_total": actual,
            "pred_lgbm_total": actual + 2.0,
            "is_returning_from_absence": [0, 1, 0, 1, 0, 0, 0, 0],
            "game_status": [1.0, 0.5, 1.0, 1.0, 0.1, 1.0, 1.0, 1.0],
            "inherited_opportunity": [0.0, 3.2, 0.0, 0.0, 0.0, 1.1, 0.0, 0.0],
            "prior_season_mean_shared_component_points": np.linspace(2.0, 16.0, _N),
        }
    )
    for col, val in overrides.items():
        df[col] = val
    return df


def test_block_masks_and_bias():
    block = build_cohorts("QB", _frame())
    assert set(block) == {
        "all",
        "week1",
        "weeks_1_4",
        "weeks_5_14",
        "weeks_15_18",
        "rookie",
        "changing_teams",
        "newly_promoted",
        "unseen_in_fit",
        "weekly_depth_starters",
        "returning",
        "questionable",
        "inheritor",
        "elite_top24",
        "weekly_reference_top24",
        "seasonal_actual_top24",
        "weekly_actual_top24",
    }
    assert block["week1"]["n"] == 2
    assert block["returning"]["n"] == 2
    assert block["questionable"]["n"] == 2
    assert block["inheritor"]["n"] == 2
    # 8 distinct players < 24 -> everyone is "elite".
    assert block["elite_top24"]["n"] == _N
    ridge = block["week1"]["models"]["Ridge"]
    assert ridge["bias"] == pytest.approx(1.0)
    assert ridge["mae"] == pytest.approx(1.0)
    assert set(block["week1"]["models"]) == {"Ridge", "NN", "Attention NN", "LightGBM"}


def test_missing_column_reports_an_unavailable_cohort_only():
    df = _frame().drop(columns=["inherited_opportunity", "is_returning_from_absence"])
    block = build_cohorts("RB", df)
    assert block["inheritor"]["status"] == "unavailable"
    assert block["returning"]["status"] == "unavailable"
    assert block["returning"]["n"] is None
    assert block["week1"]["n"] == 2


def test_empty_cohort_reports_n_zero():
    block = build_cohorts("QB", _frame(game_status=1.0))
    assert block["questionable"]["n"] == 0
    assert block["questionable"]["models"] == {}
    assert block["questionable"]["actual_basis"] == "shared_projected_components_v2"


def test_elite_top24_caps_at_24_players():
    n = 30
    actual = np.linspace(5.0, 25.0, n)
    df = pd.DataFrame(
        {
            "player_id": [f"p{i}" for i in range(n)],
            "season": [2025] * n,
            "week": [w % 17 + 2 for w in range(n)],  # no week-1 rows needed here
            "fantasy_points": actual,
            "receiving_yards": actual * 10,
            "receiving_tds": 0.0,
            "receptions": 0.0,
            "fumbles_lost": 0.0,
            "pred_ridge_total": actual + 1.0,
            "prior_season_mean_shared_component_points": np.arange(n, dtype=float),
        }
    )
    block = build_cohorts("WR", df)
    assert block["elite_top24"]["n"] == 24


def test_degenerate_results_report_unavailable_instead_of_disappearing():
    for result in (None, _frame().drop(columns="fantasy_points")):
        block = build_cohorts("QB", result)
        assert block["elite_top24"]["status"] == "unavailable"
        assert block["elite_top24"]["n"] is None
        assert block["elite_top24"]["reason"] == "held_out_rows_missing"
