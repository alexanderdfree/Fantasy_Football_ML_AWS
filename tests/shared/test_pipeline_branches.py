"""Coverage tests for ``src/shared/pipeline.py`` branches that ``run_pipeline``
doesn't reach with the default tiny config.

These functions are imported but never exercised end-to-end:

- ``_tune_ridge_alphas_cv`` fine-refinement branch — fires only when
  ``refine_points > 0``. ``tests/shared/test_pipeline_helpers.py`` already
  hits the ``refine_points=0`` shortcut and the ``_eval_alpha_cv``-without-
  refinement coarse path.
- ``build_train_matrix`` — diagnostic entry point for SHAP / ablation
  scripts; tested here against synthetic parquets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.shared.pipeline import _tune_ridge_alphas_cv, build_train_matrix

# --------------------------------------------------------------------------
# _tune_ridge_alphas_cv — fine refinement pass
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_tune_ridge_alphas_cv_fine_refinement_runs():
    """``refine_points > 0`` triggers a logspace fine-grid search around the
    coarse winner. The returned alpha may be a fine-grid value, not just one
    of the coarse-grid entries."""
    rng = np.random.default_rng(0)
    n = 100
    X = rng.normal(size=(n, 4)).astype(np.float64)
    y_dict = {
        "yards": np.maximum(0, X[:, 0] + 0.3 * rng.normal(size=n)),
    }
    split_values = np.concatenate(
        [np.full(25, 2020), np.full(25, 2021), np.full(25, 2022), np.full(25, 2023)]
    )
    alpha_grids = {"yards": [0.1, 1.0, 10.0]}

    best = _tune_ridge_alphas_cv(
        X_train=X,
        y_train_dict=y_dict,
        split_values=split_values,
        targets=["yards"],
        alpha_grids=alpha_grids,
        n_cv_folds=2,
        refine_points=5,
    )
    # Output is a flat {target: alpha} dict with a numeric alpha.
    assert "yards" in best
    assert isinstance(best["yards"], float)
    # The result must be > 0 (Ridge alpha is non-negative).
    assert best["yards"] > 0


@pytest.mark.unit
def test_tune_ridge_alphas_cv_with_pca_components():
    """``pca_n_components`` plumbing flows through to ``_eval_alpha_cv``
    without raising on tiny data — covers the PCA branch."""
    rng = np.random.default_rng(2)
    n = 60
    X = rng.normal(size=(n, 5)).astype(np.float64)
    y_dict = {"yards": np.maximum(0, X[:, 0] + 0.5 * rng.normal(size=n))}
    split_values = np.concatenate([np.full(20, 2020), np.full(20, 2021), np.full(20, 2022)])
    alpha_grids = {"yards": [0.1, 1.0, 10.0]}

    best = _tune_ridge_alphas_cv(
        X_train=X,
        y_train_dict=y_dict,
        split_values=split_values,
        targets=["yards"],
        alpha_grids=alpha_grids,
        n_cv_folds=2,
        refine_points=3,
        pca_n_components=3,
    )
    assert "yards" in best
    assert best["yards"] > 0


# --------------------------------------------------------------------------
# build_train_matrix — reads SPLITS_DIR parquets via read_split
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_build_train_matrix_loads_synthetic_splits(tmp_path, monkeypatch, fake_schedules):
    """``build_train_matrix`` reads ``data/splits/{train,val}.parquet`` and
    delegates to ``_prepare_position_data``. We monkeypatch ``SPLITS_DIR`` to a
    tmp dir + write minimal parquets that survive the QB feature build."""
    import src.shared.pipeline as p

    # Synthetic frames that filter_to_position + the QB feature builder accept.
    rng = np.random.default_rng(0)
    rows = []
    for season in (2022, 2023):
        # Need ≥ MIN_GAMES_PER_SEASON (6) per player to survive the filter
        # in _prepare_position_data; 8 weeks gives a comfortable margin.
        for week in range(1, 9):
            # One QB per side of the KC–SF game in fake_schedules.
            for pid, (team, opponent) in enumerate((("KC", "SF"), ("SF", "KC"))):
                rows.append(
                    {
                        "player_id": f"QB{pid:02d}",
                        "player_name": f"QB {pid}",
                        "position": "QB",
                        "recent_team": team,
                        "opponent_team": opponent,
                        "season": season,
                        "week": week,
                        "passing_yards": float(rng.uniform(150, 350)),
                        "passing_tds": int(rng.integers(0, 4)),
                        "interceptions": int(rng.integers(0, 3)),
                        "sacks": int(rng.integers(0, 4)),
                        "sack_yards": 0.0,
                        "sack_fumbles_lost": 0,
                        "rushing_yards": float(rng.integers(0, 60)),
                        "rushing_tds": int(rng.integers(0, 2)),
                        "rushing_fumbles_lost": 0,
                        "rushing_first_downs": 0,
                        "rushing_epa": 0.0,
                        "carries": int(rng.integers(0, 8)),
                        "completions": int(rng.integers(10, 30)),
                        "attempts": int(rng.integers(20, 40)),
                        "passing_air_yards": float(rng.integers(100, 300)),
                        "passing_yards_after_catch": float(rng.integers(50, 200)),
                        "passing_first_downs": int(rng.integers(5, 18)),
                        "passing_epa": float(rng.uniform(-5, 15)),
                        "receptions": 0,
                        "targets": 0,
                        "receiving_yards": 0.0,
                        "receiving_tds": 0,
                        "receiving_fumbles_lost": 0,
                        "snap_pct": 0.95,
                        "fantasy_points": float(rng.uniform(10, 25)),
                    }
                )
    df = pd.DataFrame(rows)
    # Run both production merges with local inputs on every split. The feature
    # cache keys describe on-disk inputs, so don't cache these injected values.
    team_stats = df.rename(
        columns={"recent_team": "team", "interceptions": "passing_interceptions"}
    )
    monkeypatch.setattr("src.shared.weather_features._load_schedules", lambda: fake_schedules)
    monkeypatch.setattr(
        "src.shared.team_box_score.load_team_week_stats", lambda seasons, cache_dir: team_stats
    )
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "1")

    # External-source columns (ff_opportunity / QBR / contracts) the loader
    # merges in production — add them so build_features' prior-season aggregates
    # land and QB's include_features whitelist resolves (loader isn't run here).
    from tests._pipeline_e2e_utils import attach_external_source_columns

    attach_external_source_columns(df, rng)
    # Run the same build_features step that refresh-splits.yml runs in
    # production so the parquet has every engineered col QB's
    # include_features whitelist references. Without this, the new
    # fail-loud contract in build_position_features raises KeyError on
    # the missing engineered cols (which is the right behaviour — the
    # 8c46b59 regression went undetected precisely because the prior
    # silent-zero-fill made this kind of synthetic-without-engineering
    # data path "work" by accident).
    from src.features.engineer import build_features

    df = build_features(df)

    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    df.to_parquet(splits_dir / "train.parquet")
    df.to_parquet(splits_dir / "val.parquet")

    monkeypatch.setattr(p, "SPLITS_DIR", str(splits_dir))

    from src.qb.run_pipeline import CONFIG

    X_train, y_train_dict, feature_cols = build_train_matrix("QB", CONFIG)

    assert X_train.ndim == 2
    assert X_train.shape[0] > 0
    assert X_train.shape[1] == len(feature_cols)
    # At least one of QB's targets should be present.
    assert any(t in y_train_dict for t in CONFIG["targets"])
