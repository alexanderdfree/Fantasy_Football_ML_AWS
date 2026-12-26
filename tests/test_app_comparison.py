"""Shared-cohort accuracy, quartile bias and expert metadata contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.prediction.comparison as comparison
from src.artifacts.snapshot_state import current_cache
from src.serving.state import core

_POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]
_MODEL_KEYS = {"ridge", "nn", "attn_nn", "lgbm"}


@pytest.mark.integration
@pytest.mark.parametrize("has_forecast", [False, True])
@pytest.mark.parametrize("has_components", [False, True])
def test_api_comparison_requires_actuals_and_a_forecast(
    client, app_module, monkeypatch, has_forecast, has_components
):
    frame = pd.DataFrame(
        {
            "position": ["WR"] * 2,
            "player_id": ["a", "b"],
            "season": [2025] * 2,
            "week": [1] * 2,
            "fantasy_points": [10.0, 20.0],
            "actual_receiving_yards": [50.0, 100.0],
            "actual_receiving_tds": [0.0, 0.0],
            "actual_receptions": [5.0, 10.0],
            "actual_fumbles_lost": [0.0, 0.0],
        }
    )
    if has_forecast:
        frame["ridge_pred_ppr"] = [10.0, 20.0]
    if not has_components:
        frame = frame.drop(columns="actual_receptions")
    monkeypatch.setitem(current_cache(), "results", frame)
    monkeypatch.setattr(core, "_ensure_metrics", lambda: None)
    monkeypatch.setattr(comparison, "load_reference", lambda: pd.DataFrame())
    response = client.get("/api/comparison")
    assert response.status_code == 200
    payload = response.get_json()
    coverage = payload["coverage"]["all"]["WR"]
    available = has_forecast and has_components
    assert coverage["status"] == ("available" if available else "unavailable")
    assert coverage["n"] == (2 if available else 0)
    if available:
        assert payload["subsets"]["all"]["WR"]["ridge"]["mae"] == 0.0
    else:
        assert all(value is None for value in payload["subsets"]["all"]["WR"].values())
        assert coverage["reason"] == (
            "predictions_missing" if has_components else "shared_actual_components_missing"
        )


# --------------------------------------------------------------------------- #
# _quartile_bias_from_results — signed bias by actual-FP quartile (pure helper)
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_quartile_bias_from_results():
    """Bins by actual FP into Q1–Q4 and reports mean(pred − actual) per source/bin."""
    actuals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]  # 8 rows → 2 per quartile
    rows = [
        {
            "player_id": f"QB{i:03d}",
            "position": "QB",
            "fantasy_points": a,
            "ridge_pred_ppr": a + 1.0,  # constant +1 residual → bias +1 every bin
            "nflcom_pred_ppr": a - 2.0,  # constant −2 residual → bias −2 every bin
            "espn_pred_ppr": a + 6.0 * (i % 2),
            "nn_pred_ppr": np.nan,  # column present but all-NaN → None cells
        }
        for i, a in enumerate(actuals)
    ]
    qb = comparison._quartile_bias_from_results(pd.DataFrame(rows), "ppr")
    assert set(qb) == {"Q1", "Q2", "Q3", "Q4"}
    for q in ("Q1", "Q2", "Q3", "Q4"):
        assert qb[q]["ridge"] == {"n": 2, "rmse": 1.0, "mae": 1.0, "bias": 1.0}
        assert qb[q]["espn"] == {"n": 2, "rmse": 4.2426, "mae": 3.0, "bias": 3.0}
        assert qb[q]["nflcom"] == {"n": 2, "rmse": 2.0, "mae": 2.0, "bias": -2.0}
        assert qb[q]["nn"] is None  # all-NaN preds
        assert qb[q]["lgbm"] is None  # column absent entirely
    assert comparison._quartile_bias_from_results(pd.DataFrame(rows[:3]), "ppr") is None


# --------------------------------------------------------------------------- #
# /api/comparison — route (Flask boundary)
# --------------------------------------------------------------------------- #


@pytest.mark.integration
def test_comparison_scores_cached_sources_on_shared_component_actuals(app_module, synthetic_cache):
    current_cache().update(synthetic_cache)
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        body = c.get("/api/comparison").get_json()

    assert body["model_source"] == "live"
    assert set(body["subsets"]) == {
        "weekly_depth_starters",
        "all",
        "elite_top24",
        "weekly_reference_top24",
        "top30",
        "top12",
    }

    qb = body["subsets"]["all"]["QB"]
    # Each architecture is its own block now (no single "Our Model" / best_arch).
    assert "model" not in qb
    assert set(qb) >= _MODEL_KEYS
    for key in _MODEL_KEYS:  # QB has all four models in the synthetic cache
        assert qb[key] is not None, key
        assert {"mae", "rmse", "r2", "n"} <= set(qb[key])
    # NFL.com offense is displayed but never graded.
    assert qb["nflcom"] is None
    assert qb["rotowire"]["n"] == qb["ridge"]["n"]
    assert body["coverage"]["all"]["QB"]["uncertainty"]["status"] == "available"
    # The verdict grades the served model (ADR-0003 head selection), and the
    # backtest information set is disclosed; hindsight cohorts carry no verdict.
    assert body["served_model"]["QB"] == "attn_nn" and body["served_model"]["K"] == "ridge"
    assert body["coverage"]["all"]["QB"]["uncertainty"]["served_model"]["model"] == "attn_nn"
    assert body["coverage"]["top12"]["QB"]["uncertainty"]["status"] == "not_applicable"
    assert "closing betting lines" in body["information_set_note"]
    assert body["uncertainty_meta"]["headline_gap"] == "served_model_minus_best_expert"
    assert len({cell["n"] for cell in qb.values() if cell is not None}) == 1
    assert body["coverage"]["all"]["QB"]["n"] == qb["ridge"]["n"]

    # attn_nn / lgbm aren't in the synthetic K/DST rows → those cells null out.
    assert body["subsets"]["all"]["K"]["attn_nn"] is None
    assert body["subsets"]["all"]["K"]["lgbm"] is None
    assert body["subsets"]["all"]["K"]["ridge"] is not None

    # Coverage holes survive the merge.
    assert body["subsets"]["all"]["DST"]["nflcom"] is None
    assert body["subsets"]["all"]["K"]["rotowire"] is None

    # The fixture has fewer than 12 players; both true season-leader cohorts
    # contain all of them, rather than obeying the stale static ID lists.
    top_qb = body["subsets"]["top30"]["QB"]
    assert top_qb == qb

    top12_qb = body["subsets"]["top12"]["QB"]
    assert top12_qb == qb

    assert body["generated_at"]
    for source in ("nflcom", "rotowire", "espn"):
        assert body["experts_meta"][source]["label"]
        assert body["experts_meta"][source]["note"]


@pytest.mark.integration
def test_comparison_includes_quartile_bias(app_module, synthetic_cache):
    """The live per-source quartile-bias block replaces the former reliability /
    interval blocks: six positions, each Q1–Q4 × the model + expert sources with
    {n, rmse, mae, bias}, computed from the cached test rows. The removed payload keys
    are gone."""
    current_cache().update(synthetic_cache)
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        body = c.get("/api/comparison").get_json()

    assert "expert_reliability" not in body
    assert "model_reliability" not in body
    assert "intervals" not in body
    assert "points_allowed" in body["excluded_components"]["DST"]
    assert "points_allowed" not in body["scoring_components"]["DST"]

    meta = body["quartile_bias_meta"]
    assert meta["quartiles"] == ["Q1", "Q2", "Q3", "Q4"]
    assert meta["binned_by"] == "actual_shared_component_points"
    assert meta["bias_convention"] == "pred_minus_actual"

    qb = body["quartile_bias"]
    assert set(qb) == set(_POSITIONS)
    qbq = qb["QB"]  # QB has enough synthetic rows + all sources to fill four quartiles
    assert qbq is not None and set(qbq) == {"Q1", "Q2", "Q3", "Q4"}
    for q in ("Q1", "Q2", "Q3", "Q4"):
        for key in _MODEL_KEYS:  # QB has all four live model columns
            assert qbq[q][key] is not None, (q, key)
            assert {"n", "rmse", "mae", "bias"} == set(qbq[q][key])
        assert qbq[q]["nflcom"] is None  # NFL.com offense is not graded
        assert qbq[q]["rotowire"] is not None
    # Coverage holes survive: NFL.com has no DST, RotoWire has no K (every quartile).
    assert all(qb["DST"][q]["nflcom"] is None for q in qb["DST"])
    assert all(qb["K"][q]["rotowire"] is None for q in qb["K"])


@pytest.mark.integration
def test_comparison_scoring_pinned_to_ppr(app_module, synthetic_cache):
    # The comparison snapshot is always a PPR report, regardless of UI scoring.
    current_cache().update(synthetic_cache)
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        assert c.get("/api/comparison").get_json()["scoring"] == "ppr"
        # A non-ppr request arg is ignored — the response stays ppr so the model
        # block and the PPR-only experts compare apples-to-apples.
        assert c.get("/api/comparison?scoring=half_ppr").get_json()["scoring"] == "ppr"
        assert c.get("/api/comparison?scoring=bogus").get_json()["scoring"] == "ppr"


@pytest.mark.integration
def test_comparison_model_unavailable_when_no_results(app_module, monkeypatch):
    """An empty cache reports unavailable scores for every source."""
    # Don't let _ensure_metrics try to load real models off disk/S3.
    monkeypatch.setattr(core, "_ensure_metrics", lambda: None)
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        body = c.get("/api/comparison").get_json()

    assert body["model_source"] == "unavailable"
    qb = body["subsets"]["all"]["QB"]
    assert all(value is None for value in qb.values())
    # The live quartile-bias block is also unavailable, per position.
    assert body["quartile_bias"]["QB"] is None
