"""Both screens use the same launcher, cache, static injection and metrics."""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.tuning import ab_harness, ab_oline_confirm, ab_oline_continuity, ab_proe_pace, team_week

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("module", [team_week, ab_proe_pace, ab_oline_continuity, ab_oline_confirm])
def test_launcher_can_size_grid_without_data_libraries(module):
    for node in ast.parse(Path(module.__file__).read_text()).body:
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        for name in names:
            assert not name.startswith(("src.data", "nflreadpy"))
    for variant in getattr(module, "VARIANTS", []):
        assert re.fullmatch(r"[A-Za-z0-9_]+", variant.name)


@pytest.mark.parametrize(
    "spec,name", [(ab_proe_pace, "proe_pace"), (ab_oline_continuity, "oline_continuity")]
)
def test_team_week_experiment(spec, name, tmp_path, monkeypatch):
    resolved = ab_harness.resolve_spec(spec.__name__)
    assert resolved.positions == ["QB", "RB", "WR", "TE"]
    assert resolved.baseline == "baseline"
    assert set(resolved.variants) == {"baseline", name}
    assert resolved.variants["baseline"].is_baseline_shape
    assert spec.metric_fn is team_week.metric_fn
    arm = resolved.variants[name]
    assert arm.expect_ridge_identical is False
    cols = list(spec.FEATURE_COLS)
    assert all(not re.search("_L[358]|rolling|ewma|trend", c) for c in cols)
    cfg = arm.cfg_mutator(
        {"get_feature_columns_fn": lambda: ["base"], "attn_static_features": ["base", cols[0]]}
    )
    assert cfg["get_feature_columns_fn"]() == cfg["attn_static_features"] == ["base", *cols]
    assert "attn_static_features" not in arm.cfg_mutator({"get_feature_columns_fn": lambda: []})

    monkeypatch.setattr("src.config.CACHE_DIR", str(tmp_path))
    calls = []
    frames = [
        pd.DataFrame({"recent_team": "KC", "season": 2024, "week": weeks})
        for weeks in ([2, 1], [3], [4])
    ]

    def build(seasons):
        calls.append(seasons)
        return pd.DataFrame(
            {"recent_team": "KC", "season": 2024, "week": [2, 3], **{c: [10.0, 15.0] for c in cols}}
        )

    monkeypatch.setattr(spec, "_build_team_week_table", build)
    for _ in range(2):
        train, val, test = arm.frame_injector(*frames)
        assert list(train.week) == [2, 1]
        np.testing.assert_allclose(train[cols[0]], [10.0, np.nan])
        assert val.loc[0, cols[0]] == 15.0
        assert test[cols].isna().all().all()
    assert calls == [[2024]]


def test_duplicate_team_week_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.CACHE_DIR", str(tmp_path))
    frame = pd.DataFrame({"recent_team": ["KC"], "season": [2024], "week": [2]})
    with pytest.raises(pd.errors.MergeError):
        team_week.inject_team_weeks(
            [frame], "duplicate", ["col"], lambda _: pd.concat([frame, frame]).assign(col=1)
        )


def _synthetic_result(with_elite_col=True):
    rng = np.random.default_rng(0)
    n_players, weeks = 14, [1, 2]
    rows = []
    for w in weeks:
        for i in range(n_players):
            actual = float(5 + i + rng.normal(0, 0.1))
            rows.append(
                {
                    "player_id": f"p{i}",
                    "season": 2025,
                    "week": w,
                    "fantasy_points": actual,
                    "pred_ridge_total": actual + 1.0,
                    "pred_nn_total": actual - 1.0,
                    "pred_attn_nn_total": actual + 0.5,
                    "pred_lgbm_total": actual - 0.5,
                }
            )
    df = pd.DataFrame(rows)
    df["prior_season_mean_fantasy_points"] = df["player_id"].str[1:].astype(float)
    elite = (
        {
            "status": "available",
            "models": {"Ridge": {"n": 12, "rmse": 3.0, "mae": 2.5, "bias": 1.25}},
        }
        if with_elite_col
        else {"status": "unavailable", "models": {}}
    )
    return {"test_df": df, "cohorts": {"elite_top24": elite}}


def test_metric_fn_emits_ridge_mae_and_rank_metrics():
    out = team_week.metric_fn(_synthetic_result(), "RB")
    assert out["Ridge"]["mae"] == pytest.approx(1.0, abs=1e-6)  # sentinel feed
    for model_row in out.values():
        assert {"rmse", "mae", "hit12", "spearman", "regret12", "regret_lineup"} <= set(model_row)
    # Perfectly rank-preserving offsets -> perfect ordering metrics, zero regret.
    assert out["Ridge"]["hit12"] == pytest.approx(1.0)
    assert out["Ridge"]["spearman"] == pytest.approx(1.0, abs=1e-3)
    assert out["Ridge"]["regret12"] == pytest.approx(0.0, abs=1e-9)


def test_metric_fn_uses_canonical_cohort_without_legacy_column_fallback():
    with_elite = team_week.metric_fn(_synthetic_result(True), "RB")
    assert "elite24_mae" in with_elite["Ridge"] and "elite24_bias" in with_elite["Ridge"]
    assert with_elite["Ridge"]["elite24_bias"] == 1.25
    assert with_elite["Ridge"]["elite24_rmse"] == 3.0
    assert with_elite["Ridge"]["elite24_mae"] == 2.5
    assert with_elite["Ridge"]["elite24_n"] == 12
    without = team_week.metric_fn(_synthetic_result(False), "RB")
    assert "elite24_rmse" not in without["Ridge"]
    assert "elite24_mae" not in without["Ridge"]
    assert without["Ridge"]["elite24_available"] == 0


def test_regret_lineup_uses_position_size():
    result = _synthetic_result()
    out_rb = team_week.metric_fn(result, "RB")  # lineup 24 > 14 players/week -> NaN
    assert np.isnan(out_rb["Ridge"]["regret_lineup"])
    out_qb = team_week.metric_fn(result, "QB")  # lineup 12 <= 14 -> computed
    assert out_qb["Ridge"]["regret_lineup"] == pytest.approx(0.0, abs=1e-9)
