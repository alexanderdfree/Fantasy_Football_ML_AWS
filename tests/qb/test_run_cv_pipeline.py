"""Cross-validation with synthetic QB history and optional LightGBM."""

import pandas as pd
import pytest

from tests.qb.test_pipeline_e2e import _generate_season, _tiny_config
from tests.shared.position_fixtures import check_cross_validation


@pytest.fixture(scope="module")
def synthetic_cv_splits():
    """Synthetic full_df + test_df for CV.

    ``expanding_window_folds`` defaults to ``CV_VAL_SEASONS = [2021, 2022,
    2023, 2024]`` so each fold trains on the prior seasons (≥ 2012) and
    validates on a single later season. We supply seasons 2012-2024 in
    full_df and 2025 as the holdout test.

    ``build_features`` is applied on the full concatenated frame before
    splitting — same rationale as in ``test_pipeline_e2e.synthetic_splits``:
    ``build_position_features`` now raises ``KeyError`` on missing
    rolling/ewma/trend/prior_season/opp cols rather than zero-filling.
    """
    from src.features.engineer import build_features

    all_df = pd.concat(
        [
            *(_generate_season(s, seed=300 + (s - 2012)) for s in range(2012, 2025)),
            _generate_season(2025, seed=400),
        ],
        ignore_index=True,
    )
    all_df = build_features(all_df)
    # Synthetic rows are all regular-season; expanding_window_folds (like its
    # peer splitters) now asserts season_type is present and filters to REG.
    all_df["season_type"] = "REG"
    full_df = all_df[all_df["season"] <= 2024].copy()
    test_df = all_df[all_df["season"] == 2025].copy()
    return full_df, test_df


@pytest.mark.e2e
@pytest.mark.timeout(180)
@pytest.mark.parametrize("lightgbm", [False, True])
def test_qb_cross_validation(synthetic_cv_splits, tmp_path, lightgbm):
    cfg = _tiny_config()
    if lightgbm:
        cfg.update(
            train_lightgbm=True,
            lgbm_n_estimators=5,
            lgbm_num_leaves=7,
            lgbm_learning_rate=0.1,
            lgbm_subsample=0.8,
            lgbm_colsample_bytree=0.8,
            lgbm_reg_lambda=1.0,
            lgbm_reg_alpha=0.0,
            lgbm_min_child_samples=5,
            lgbm_min_split_gain=0.0,
            lgbm_objective="regression",
        )
    check_cross_validation("QB", cfg, synthetic_cv_splits, tmp_path)
