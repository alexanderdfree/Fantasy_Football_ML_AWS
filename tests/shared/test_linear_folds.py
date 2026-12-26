"""Exercise the unfiltered inner-fit boundary without fitting any estimators."""

import numpy as np
import pandas as pd
import pytest

from src.shared import pipeline
from src.shared.registry import get_config
from src.training.ridge_folds import LinearFold, LinearFoldSource

pytestmark = pytest.mark.unit


def _observations(position, *, future=5.0):
    # The one-game backup belongs in the score population, never the fit
    # population for these positions. Week one has no known depth.
    cfg = dict(get_config(position))
    cfg.update(
        targets=["value"],
        filter_fn=lambda frame: frame.copy(),
        compute_targets_fn=lambda frame: frame,
        get_feature_columns_fn=lambda: ["depth_chart_rank"],
        add_features_fn=lambda tr, va, te, **kw: (tr, va, te),
        fill_nans_fn=lambda tr, va, te, cols: (tr, va, te),
        specific_features=[],
        ridge_cv_folds=2,
    )
    rows = [
        (player, year, week, -1.0 if week == 1 else rank, float(year))
        for year, rank in [(2020, 2.0), (2021, 3.0), (2022, future)]
        for player, weeks in [("starter", 6), ("backup", 1)]
        for week in range(1, weeks + 1)
    ]
    frame = pd.DataFrame(
        rows, columns=["player_id", "season", "week", "depth_chart_rank", "value"]
    ).assign(_schedule_merged=True, _team_box_score_merged=True)
    return LinearFoldSource(position, cfg, frame, pipeline._prepare_position_data)


@pytest.mark.parametrize("position", ["QB", "K"])
def test_min_games_and_fills_apply_after_inner_split(position, monkeypatch):
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "1")
    source = _observations(position)
    first, second = source.folds
    assert source.folds is source.folds
    assert [len(first.X_train), len(second.X_train)] == [6, 12]
    for fold in source.folds:
        assert len(fold.X_val) == 7
        assert max(fold.y_train["value"]) < min(fold.y_val["value"])
    assert first.X_train[0, 0] == first.X_val[0, 0] == 2
    assert second.X_train[0, 0] == second.X_val[0, 0] == 2.5
    changed = _observations(position, future=99.0).folds
    np.testing.assert_array_equal(first.X_train, changed[0].X_train)
    np.testing.assert_array_equal(first.X_val, changed[0].X_val)
    np.testing.assert_array_equal(second.X_train, changed[1].X_train)
    assert not np.array_equal(second.X_val, changed[1].X_val)


def test_week_override_orders_by_both_season_and_week():
    source = _observations("QB")
    source.cfg["cv_split_column"] = "week"
    source.cfg["ridge_cv_folds"] = 1
    source.frame = source.frame.loc[source.frame.season.lt(2022) | source.frame.week.eq(1)]
    (fold,) = source.folds
    np.testing.assert_array_equal(fold.y_val["value"], [2022, 2022])
    assert max(fold.y_train["value"]) == 2021


def test_linear_folds_fail_closed_on_missing_fit():
    source = _observations("K")
    source.frame = source.frame.loc[source.frame.season.eq(2022)]
    with pytest.raises(ValueError, match="earlier period"):
        _ = source.folds


def test_pipeline_supplies_only_each_outer_training_partition(monkeypatch, tmp_path):
    from tests.shared.test_pipeline_reporting_truth import _fake_training

    case = _fake_training(monkeypatch, tmp_path, "QB")
    early = case.train.assign(season=2022)
    training = pd.concat([early, case.train])
    observed = []

    def tune(*args, fold_source, **kwargs):
        observed.append(set(fold_source.frame.season))
        return {}

    monkeypatch.setattr(pipeline, "_tune_ridge_alphas_cv", tune)
    pipeline.run_pipeline("QB", case.cfg, training, case.val, case.frame, context=case.context)
    assert observed == [{2022, 2023}]
    observed.clear()
    monkeypatch.setattr(
        pipeline,
        "expanding_window_folds",
        lambda full: [(0, early, case.train), (1, training, case.val)],
    )
    pipeline.run_cv_pipeline(
        "QB", case.cfg, pd.concat([training, case.val]), case.frame, context=case.context
    )
    assert observed == [{2022}, {2022, 2023}, {2022, 2023}]


@pytest.mark.parametrize("metric", ["raw_mae", "fantasy_rmse_ppr"])
def test_fold_basis_reused_across_grid_and_heads(monkeypatch, metric):
    # An outer training array is intentionally unusable for either target
    # extraction or period selection. Both search objectives must use folds.
    cfg = dict(get_config("K"))
    cfg.update(ridge_cv_folds=2, ridge_selection_metric=metric)
    prepared, projections = [], []

    def prepare(pos, config, tr, va):
        prepared.append((tr.season.max(), va.season.min()))
        return LinearFold(
            tr[["season"]].values,
            va[["season"]].values,
            {t: np.zeros(len(tr)) for t in cfg["targets"]},
            {t: np.zeros(len(va)) for t in cfg["targets"]},
        )

    def basis(fold, components):
        projections.append((len(fold.X_train), components))
        return fold

    def predict(fold, target, alpha, **kwargs):
        return np.full(len(fold.X_val), alpha)

    monkeypatch.setattr(LinearFold, "ridge_basis", basis)
    monkeypatch.setattr(LinearFold, "predict_ridge", predict)
    frame = pd.DataFrame({"season": [2020, 2021, 2022]})
    source = LinearFoldSource("K", cfg, frame, prepare)
    chosen = pipeline._tune_ridge_alphas_cv(
        None,
        None,
        None,
        cfg["targets"],
        {t: [1, 2] for t in cfg["targets"]},
        n_jobs=1,
        cfg=cfg,
        fold_source=source,
        pca_n_components=1,
    )
    assert set(chosen) == set(cfg["targets"])
    assert prepared == [(2020, 2021), (2021, 2022)]
    assert projections == [(1, 1), (2, 1)]
