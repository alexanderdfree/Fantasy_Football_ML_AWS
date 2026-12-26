"""Unit tests for serving expert-projection enrichment."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import TEST_SEASONS
from src.serving.state import core
from src.shared.aggregate_targets import DST_TARGETS, predictions_to_fantasy_points

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _offline_espn(monkeypatch):
    monkeypatch.setattr(core, "load_espn_with_gsis_id", lambda seasons: pd.DataFrame())


def test_espn_joins_all_formats_and_leaves_missing_players_null():
    results = _results_frame()
    raw = _rotowire_raw().assign(fg_yard_points=0.0, pat_points=0.0, fg_misses=0.0, xp_misses=0.0)
    core._apply_expert_predictions(
        results,
        nflcom_loader=lambda **kw: pd.DataFrame(),
        rotowire_loader=lambda seasons: pd.DataFrame(),
        espn_loader=lambda seasons: raw,
    )
    rb = results.iloc[0]
    assert rb.espn_pred_ppr == 16
    assert rb.espn_pred_half_ppr == 15
    assert rb.espn_pred_standard == 14
    assert pd.isna(results.iloc[1].espn_pred)
    assert pd.notna(results.iloc[2].espn_pred)
    assert results.attrs["espn_complete"] is True


def test_all_zero_provider_rows_are_missing_comparison_forecasts_not_zeros():
    results = _results_frame()
    raw = _rotowire_raw()
    stats = [c for c in raw.columns if c not in ("player_id", "season", "week", "position")]
    raw[stats] = 0.0
    core._apply_expert_predictions(
        results,
        nflcom_loader=lambda **kw: pd.DataFrame(),
        rotowire_loader=lambda seasons: raw,
    )
    rb, dst = results.iloc[0], results.iloc[2]
    assert rb.rotowire_pred_ppr == 0.0  # the published display total is still shown
    assert pd.isna(rb.rotowire_comparison_pred_ppr)  # but it is not a graded forecast
    assert pd.isna(dst.rotowire_pred_comparison)
    assert results.attrs["rotowire_complete"] is True


def test_serving_core_does_not_import_analysis_package():
    """Production Docker excludes src/analysis, so serving imports must not rely on it."""
    tree = ast.parse(Path(core.__file__).read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(name == "src.analysis" or name.startswith("src.analysis.") for name in imported)


def _results_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": ["RB1", "K1", "DST1"],
            "player_display_name": ["RB One", "K One", "DST One"],
            "position": ["RB", "K", "DST"],
            "recent_team": ["KC", "KC", "KC"],
            "season": [2025, 2025, 2025],
            "week": [1, 1, 1],
            "fantasy_points": [10.0, 7.0, 4.0],
        }
    )


def _rb_projection(receptions: float) -> dict[str, np.ndarray]:
    return {
        "rushing_tds": np.array([1.0]),
        "receiving_tds": np.array([0.0]),
        "rushing_yards": np.array([50.0]),
        "receiving_yards": np.array([30.0]),
        "receptions": np.array([receptions]),
        "fumbles_lost": np.array([0.0]),
    }


def _nflcom_raw() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "player_id": "RB1",
                "season": 2025,
                "week": 1,
                "position": "RB",
                "nflcom_projected_pts": 99.0,
                "rushing_tds": 1.0,
                "receiving_tds": 0.0,
                "rushing_yards": 50.0,
                "receiving_yards": 30.0,
                "receptions": 4.0,
                "fumbles_lost": 0.0,
            },
            {
                "player_id": "K1",
                "season": 2025,
                "week": 1,
                "position": "K",
                "nflcom_projected_pts": 8.5,
            },
        ]
    )


def _rotowire_raw() -> pd.DataFrame:
    dst_row = {
        "player_id": "DST1",
        "season": 2025,
        "week": 1,
        "position": "DST",
    }
    for target in DST_TARGETS:
        dst_row[target] = 0.0
    dst_row["def_sacks"] = 2.0
    dst_row["def_ints"] = 1.0
    dst_row["points_allowed"] = 10.0
    dst_row["yards_allowed"] = 250.0

    return pd.DataFrame(
        [
            {
                "player_id": "RB1",
                "season": 2025,
                "week": 1,
                "position": "RB",
                "rushing_tds": 1.0,
                "receiving_tds": 0.0,
                "rushing_yards": 50.0,
                "receiving_yards": 30.0,
                "receptions": 2.0,
                "fumbles_lost": 0.0,
            },
            dst_row,
        ]
    )


def test_historical_expert_seasons_returns_native_python_ints():
    """Seasons handed to the expert loaders must be native ``int``, not numpy.int64.

    Regression for the all-null NFL.com Season Leaders column: nflreadpy's
    ``load_rosters`` (reached via load_nflcom_with_gsis_id -> nfl_source.rosters)
    validates with a strict ``not isinstance(season, int)`` that rejects
    numpy.int64, raising a misleading "Season must be between 1920 and <year>".
    That exception was swallowed by _apply_expert_predictions, leaving every
    nflcom_pred* value null. ``sorted(arr.astype(int).unique())`` yields
    numpy.int64, so the contract is asserted here.
    """
    yr = int(TEST_SEASONS[0])
    results = pd.DataFrame(
        {
            "player_id": ["RB1", "RB1"],
            "season": [yr, yr],
            "week": [1, 2],
            "fantasy_points": [10.0, 12.0],
        }
    )
    seasons = core._historical_expert_seasons(results)
    assert seasons == [yr]
    # The crux: every element passes nflreadpy's ``isinstance(season, int)`` gate.
    assert all(type(s) is int for s in seasons)
    assert all(isinstance(s, int) and not isinstance(s, np.integer) for s in seasons)


def test_apply_expert_predictions_joins_sources_and_formats():
    results = _results_frame()

    core._apply_expert_predictions(
        results,
        nflcom_loader=lambda seasons: _nflcom_raw(),
        rotowire_loader=lambda seasons: _rotowire_raw(),
    )

    for source in ("nflcom", "rotowire"):
        for scoring in ("ppr", "half_ppr", "standard"):
            assert f"{source}_pred_{scoring}" in results.columns
        assert f"{source}_pred" in results.columns

    rb = results.set_index("player_id").loc["RB1"]
    nfl_ppr = predictions_to_fantasy_points("RB", _rb_projection(4.0), "ppr")[0]
    nfl_standard = predictions_to_fantasy_points("RB", _rb_projection(4.0), "standard")[0]
    rw_ppr = predictions_to_fantasy_points("RB", _rb_projection(2.0), "ppr")[0]
    rw_standard = predictions_to_fantasy_points("RB", _rb_projection(2.0), "standard")[0]
    assert rb["nflcom_pred_ppr"] == pytest.approx(round(nfl_ppr, 2))
    assert rb["nflcom_pred_standard"] == pytest.approx(round(nfl_standard, 2))
    assert rb["rotowire_pred_ppr"] == pytest.approx(round(rw_ppr, 2))
    assert rb["rotowire_pred_standard"] == pytest.approx(round(rw_standard, 2))
    assert rb["nflcom_pred"] == pytest.approx(rb["nflcom_pred_ppr"])
    assert rb["rotowire_pred"] == pytest.approx(rb["rotowire_pred_ppr"])

    k = results.set_index("player_id").loc["K1"]
    assert k["nflcom_pred_ppr"] == pytest.approx(8.5)
    assert k["nflcom_pred_half_ppr"] == pytest.approx(8.5)
    assert np.isnan(k["rotowire_pred_ppr"])

    dst = results.set_index("player_id").loc["DST1"]
    assert np.isnan(dst["nflcom_pred_ppr"])
    assert dst["rotowire_pred_ppr"] == pytest.approx(dst["rotowire_pred_standard"])
    assert np.isfinite(dst["rotowire_pred_ppr"])


def test_apply_expert_predictions_ignores_future_rows_for_loader_seasons():
    results = pd.concat(
        [
            _results_frame(),
            pd.DataFrame(
                {
                    "player_id": ["RB_FUTURE"],
                    "player_display_name": ["Future RB"],
                    "position": ["RB"],
                    "recent_team": ["KC"],
                    "season": [2027],
                    "week": [1],
                    "fantasy_points": [0.0],
                }
            ),
        ],
        ignore_index=True,
    )
    seen: dict[str, list[int]] = {}

    def _nflcom_loader(*, seasons):
        seen["nflcom"] = seasons
        return _nflcom_raw()

    def _rotowire_loader(seasons):
        seen["rotowire"] = seasons
        return _rotowire_raw()

    core._apply_expert_predictions(
        results,
        nflcom_loader=_nflcom_loader,
        rotowire_loader=_rotowire_loader,
    )

    assert seen == {"nflcom": [2025], "rotowire": [2025]}
    future = results.set_index("player_id").loc["RB_FUTURE"]
    assert np.isnan(future["nflcom_pred_ppr"])
    assert np.isnan(future["rotowire_pred_ppr"])


def test_apply_expert_predictions_loader_failure_leaves_stable_null_columns():
    results = _results_frame()

    def _boom(*args, **kwargs):
        raise RuntimeError("source down")

    core._apply_expert_predictions(
        results, nflcom_loader=_boom, rotowire_loader=_boom, espn_loader=_boom
    )
    assert results.espn_pred.isna().all()
    assert results.attrs["espn_complete"] is False

    for source in ("nflcom", "rotowire"):
        for scoring in ("ppr", "half_ppr", "standard"):
            col = f"{source}_pred_{scoring}"
            assert col in results.columns
            assert results[col].isna().all()
        alias = f"{source}_pred"
        assert alias in results.columns
        assert results[alias].isna().all()
