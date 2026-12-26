"""Coverage tests for ``src/data/split.py``.

Exercises ``temporal_split`` (REG-only filter + assertion on absent
``season_type`` column, custom bucket overrides, parquet write) and
``expanding_window_folds`` (default val-season list + custom override).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.data import split
from src.data.split import (
    expanding_window_folds,
    origin_seasons,
    read_splits,
    rolling_origin_folds,
    temporal_split,
)

pytestmark = pytest.mark.unit


def test_read_splits_keeps_order_and_excludes_playoffs(tmp_path):
    pd.DataFrame({"week": [1, 2]}).to_parquet(tmp_path / "train.parquet")
    pd.DataFrame({"week": [3, 4], "season_type": ["REG", "POST"]}).to_parquet(
        tmp_path / "val.parquet"
    )
    pd.DataFrame({"week": [5]}).to_parquet(tmp_path / "test.parquet")
    assert [frame.week.tolist() for frame in read_splits(tmp_path)] == [[1, 2], [3], [5]]


@pytest.fixture
def _sample_df():
    return pd.DataFrame(
        [
            {"season": season, "week": wk, "player_id": f"P{wk}", "season_type": "REG"}
            for season in range(2020, 2026)
            for wk in range(1, 4)
        ]
    )


def test_temporal_split_uses_defaults(tmp_path, monkeypatch, _sample_df):
    """No season overrides → uses TRAIN/VAL/TEST_SEASONS defaults."""
    monkeypatch.setattr(split, "SPLITS_DIR", str(tmp_path))
    train, val, test = temporal_split(_sample_df)
    assert set(train["season"].unique()) <= set(TRAIN_SEASONS)
    assert set(val["season"].unique()) == {2024}
    assert set(test["season"].unique()) == {2025}
    # Parquets land on disk.
    assert (tmp_path / "train.parquet").exists()
    assert (tmp_path / "val.parquet").exists()
    assert (tmp_path / "test.parquet").exists()


def test_temporal_split_custom_overrides(tmp_path, monkeypatch, _sample_df):
    """Explicit season-list overrides propagate to the returned frames."""
    monkeypatch.setattr(split, "SPLITS_DIR", str(tmp_path))
    train, val, test = temporal_split(
        _sample_df,
        train_seasons=[2020, 2021],
        val_seasons=[2022],
        test_seasons=[2023],
    )
    assert set(train["season"].unique()) == {2020, 2021}
    assert set(val["season"].unique()) == {2022}
    assert set(test["season"].unique()) == {2023}


@pytest.mark.parametrize("splitter", [temporal_split, expanding_window_folds, rolling_origin_folds])
def test_all_splits_require_and_filter_season_type(tmp_path, monkeypatch, _sample_df, splitter):
    monkeypatch.setattr(split, "SPLITS_DIR", str(tmp_path))
    with pytest.raises(AssertionError, match="season_type"):
        splitter(_sample_df.drop(columns="season_type"))
    playoff = _sample_df.assign(week=19, season_type="POST")
    result = splitter(pd.concat([_sample_df, playoff], ignore_index=True))
    frames = result if splitter is temporal_split else result[-1][1:]
    for frame in frames:
        assert frame["week"].max() == 3
        assert frame["season_type"].eq("REG").all()


def test_temporal_split_raises_on_season_overlap(tmp_path, monkeypatch, _sample_df):
    """Overlapping splits trip the assert."""
    monkeypatch.setattr(split, "SPLITS_DIR", str(tmp_path))
    with pytest.raises(AssertionError, match="Season overlap"):
        temporal_split(
            _sample_df, train_seasons=[2020, 2021], val_seasons=[2021], test_seasons=[2022]
        )


def test_expanding_window_folds_default_val_seasons(_sample_df):
    """Default CV_VAL_SEASONS = [2021, 2022, 2023, 2024]; each fold trains on
    all prior training seasons (default start 2013)."""
    folds = expanding_window_folds(_sample_df)
    assert len(folds) == 4
    # First fold: train covers 2020, val=2021
    _, train0, val0 = folds[0]
    assert set(val0["season"].unique()) == {2021}
    # Last fold: val=2024
    _, _, val_last = folds[-1]
    assert set(val_last["season"].unique()) == {2024}


def test_expanding_window_folds_custom_seasons(_sample_df):
    """Custom val-season list works, and min_train_season is honored."""
    folds = expanding_window_folds(_sample_df, val_seasons=[2022, 2023], min_train_season=2021)
    assert len(folds) == 2
    # Fold 1: train seasons 2021, val = 2022
    _, train0, val0 = folds[0]
    assert set(train0["season"].unique()) == {2021}
    assert set(val0["season"].unique()) == {2022}
    # Fold 2: train seasons 2021-2022, val = 2023
    _, train1, val1 = folds[1]
    assert set(train1["season"].unique()) == {2021, 2022}
    assert set(val1["season"].unique()) == {2023}


@pytest.mark.parametrize("splitter", [temporal_split, expanding_window_folds, rolling_origin_folds])
def test_snap_imputation_fits_train_only(tmp_path, monkeypatch, splitter):
    monkeypatch.setattr(split, "SPLITS_DIR", str(tmp_path))
    df = pd.DataFrame(
        {
            "season": [2021, 2021, 2021, 2022, 2022, 2023, 2023],
            "week": [1, 1, 1, 1, 1, 1, 2],
            "position": "QB",
            "season_type": "REG",
            "snap_pct": [0.20, 0.30, np.nan, 0.90, np.nan, np.nan, np.nan],
        }
    )
    if splitter is temporal_split:
        frames = splitter(df, [2021], [2022], [2023])
    elif splitter is expanding_window_folds:
        frames = splitter(df, val_seasons=[2022], min_train_season=2021)[0][1:]
    else:
        frames = splitter(df, test_seasons=[2023], min_train_season=2021)[0][1:]
    # The held-out 0.90 would shift the full-frame median to 0.30.
    assert frames[0]["snap_pct"].tolist() == pytest.approx([0.2, 0.3, 0.25])
    assert frames[1]["snap_pct"].tolist() == pytest.approx([0.9, 0.25])
    if splitter is not expanding_window_folds:
        assert frames[2]["snap_pct"].tolist() == pytest.approx([0.25, 0])
    assert df["snap_pct"].isna().sum() == 4


def test_rolling_origin_folds_default_boundaries(_sample_df):
    """Default ROLLING_ORIGIN_TEST_SEASONS = [2022, 2023, 2024, 2025]; each origin has
    train [..T-2], val T-1, test T, with disjoint season sets."""
    folds = rolling_origin_folds(_sample_df)
    assert len(folds) == 4
    expected_test = [2022, 2023, 2024, 2025]
    for (_i, train, val, test), t in zip(folds, expected_test, strict=True):
        assert set(test["season"].unique()) == {t}
        assert set(val["season"].unique()) == {t - 1}
        assert train["season"].max() == t - 2
        # No season appears in more than one split.
        tr, va, te = set(train["season"]), set(val["season"]), set(test["season"])
        assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)


def test_rolling_origin_final_origin_matches_production_split(_sample_df):
    """The last origin (test=2025) reproduces temporal_split's season slices, so a
    rolling-origin run is directly comparable to the production single split."""
    folds = rolling_origin_folds(_sample_df)
    _, train, val, test = folds[-1]
    present = set(_sample_df["season"].unique())
    assert set(train["season"].unique()) == (set(TRAIN_SEASONS) & present)
    assert set(val["season"].unique()) == (set(VAL_SEASONS) & present)
    assert set(test["season"].unique()) == (set(TEST_SEASONS) & present)


def test_rolling_origin_folds_custom_test_seasons(_sample_df):
    folds = rolling_origin_folds(_sample_df, test_seasons=[2024], min_train_season=2021)
    assert len(folds) == 1
    _, train, val, test = folds[0]
    assert set(train["season"].unique()) == {2021, 2022}
    assert set(val["season"].unique()) == {2023}
    assert set(test["season"].unique()) == {2024}


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_selection_and_refit_respect_position_calendar(position):
    from src import config

    assert config.DEVELOPMENT_SEASONS == [2022, 2023]
    assert config.CONFIRMATION_SEASONS == [2024, 2025]
    assert max(config.SEASONS) < config.PROSPECTIVE_START_SEASON == 2026
    assert config.PROSPECTIVE_FULL_SEASON == 2027
    for year in config.ROLLING_ORIGIN_TEST_SEASONS:
        first = 2015 if position == "K" else 2013
        assert origin_seasons(year, position=position) == (
            list(range(first, year - 1)),
            [year - 1],
            [year],
        )
        assert origin_seasons(year, position=position, window=6, refit=True) == (
            list(range(year - 6, year)),
            [],
            [year],
        )
    assert origin_seasons(2025, position=position, window=6)[0] == list(range(2018, 2024))


def test_folds_do_not_fit_on_context_even_when_loaded(_sample_df):
    frame = pd.concat([_sample_df, _sample_df.loc[_sample_df.season.eq(2020)].assign(season=2012)])
    assert all(2012 not in set(train.season) for _, train, _ in expanding_window_folds(frame))
    assert all(2012 not in set(train.season) for _, train, _, _ in rolling_origin_folds(frame))
    _, train, val, test = rolling_origin_folds(frame, [2025], window=2)[0]
    assert set(train.season) == {2022, 2023}
    assert set(val.season) == {2024}
    assert set(test.season) == {2025}


@pytest.mark.parametrize("window", [0, -1, 2.5, True])
def test_invalid_window_rejected(window):
    with pytest.raises(ValueError, match="window"):
        origin_seasons(2025, window=window)


def test_bad_partitions_rejected_before_publication(tmp_path, monkeypatch, _sample_df):
    monkeypatch.setattr(split, "SPLITS_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="ordered"):
        temporal_split(_sample_df, [2021], [2020], [2022])
    with pytest.raises(ValueError, match="context-only"):
        temporal_split(_sample_df, [2012, 2020], [2021], [2022])
    with pytest.raises(ValueError, match="missing regular-season"):
        temporal_split(_sample_df, [2021], [2022], [2026])
    with pytest.raises(ValueError, match="Missing train"):
        rolling_origin_folds(_sample_df, [2026])
    with pytest.raises(ValueError, match="Missing train"):
        expanding_window_folds(_sample_df, [2020])
    duplicated = pd.concat([_sample_df, _sample_df.iloc[:1]])
    for fn in (temporal_split, rolling_origin_folds, expanding_window_folds):
        with pytest.raises(ValueError, match="Duplicate game keys"):
            fn(duplicated)
    assert not list(tmp_path.glob("*.parquet"))


def test_rolling_origin_folds_raises_when_no_train_seasons(_sample_df):
    """A test season leaving no train seasons above min_train_season is a config
    error, not a silent empty-train run."""
    with pytest.raises(ValueError, match="no train seasons"):
        rolling_origin_folds(_sample_df, test_seasons=[2013], min_train_season=2012)
