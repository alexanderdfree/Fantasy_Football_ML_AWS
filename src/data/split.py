from pathlib import Path

import pandas as pd

from src.config import (
    CV_VAL_SEASONS,
    ROLLING_ORIGIN_TEST_SEASONS,
    SPLITS_DIR,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from src.data.cache_io import atomic_write_parquet
from src.data.preprocessing import regular_season


def read_split(path: str | Path) -> pd.DataFrame:
    """Read one prepared split on the regular-season schedule used for features."""
    frame = pd.read_parquet(path)
    if "season_type" in frame.columns:
        return regular_season(frame).copy()
    return frame


def read_splits(splits_dir: str | Path = SPLITS_DIR) -> list[pd.DataFrame]:
    """Load train, validation and test frames in pipeline order."""
    return [read_split(Path(splits_dir) / f"{name}.parquet") for name in ("train", "val", "test")]


def read_featured_frame() -> pd.DataFrame:
    """Reassemble the split-independent featured rows for rolling-origin folds."""
    return pd.concat(read_splits(), ignore_index=True)


def _split_seasons(df: pd.DataFrame, train_seasons, *holdout_seasons) -> tuple:
    """Slice one fold and fit the snap imputation once, on training rows alone."""
    frames = tuple(
        df.loc[df["season"].isin(years)].copy() for years in (train_seasons, *holdout_seasons)
    )
    # Featured frames already carry lagged, zero-filled snaps. Raw frames may
    # still need a per-position/week median. Unobserved groups default to zero.
    if "snap_pct" in df and any(frame["snap_pct"].isna().any() for frame in frames):
        medians = frames[0].groupby(["position", "week"])["snap_pct"].median()
        for frame in frames:
            keys = pd.MultiIndex.from_arrays([frame["position"], frame["week"]])
            fill = pd.Series(medians.reindex(keys).values, index=frame.index)
            frame["snap_pct"] = frame["snap_pct"].fillna(fill).fillna(0)
    return frames


def temporal_split(
    df: pd.DataFrame,
    train_seasons: list[int] | None = None,
    val_seasons: list[int] | None = None,
    test_seasons: list[int] | None = None,
) -> tuple:
    """Split data by season into train/val/test sets.

    ``snap_pct`` (if present) is imputed POST-SPLIT using train-only
    medians per ``(position, week)`` — val/test rows are filled with the
    train-only statistic to avoid leaking holdout distribution back into
    the model's imputation. Empty ``(position, week)`` groups fall back
    to 0, matching the pre-split behaviour.
    """
    if train_seasons is None:
        train_seasons = TRAIN_SEASONS
    if val_seasons is None:
        val_seasons = VAL_SEASONS
    if test_seasons is None:
        test_seasons = TEST_SEASONS

    # Keep season partitions disjoint even when some years have no weekly rows.
    seasons = train_seasons, val_seasons, test_seasons
    assert len(set().union(*seasons)) == sum(map(len, seasons)), (
        "Season overlap detected between splits"
    )
    frames = _split_seasons(regular_season(df), *seasons)
    names = ("train", "val", "test")
    print(
        "Split sizes:",
        ", ".join(f"{name}={len(frame)}" for name, frame in zip(names, frames, strict=True)),
    )
    for name, frame in zip(names, frames, strict=True):
        atomic_write_parquet(frame, f"{SPLITS_DIR}/{name}.parquet", index=False)
    return frames


def expanding_window_folds(
    df: pd.DataFrame,
    val_seasons: list[int] | None = None,
    min_train_season: int = 2012,
) -> list[tuple]:
    """Generate expanding-window CV folds.

    For each val season, training data includes all seasons from
    min_train_season up to (but not including) the val season.

    Returns:
        List of (fold_idx, train_df, val_df) tuples.
    """
    df = regular_season(df)
    if val_seasons is None:
        val_seasons = CV_VAL_SEASONS

    folds = []
    for i, val_season in enumerate(val_seasons):
        train_seasons = range(min_train_season, val_season)
        train_df, val_df = _split_seasons(df, train_seasons, [val_season])
        print(
            f"  Fold {i + 1}: train seasons {train_seasons[0]}-{train_seasons[-1]} "
            f"({len(train_df)} rows), val season {val_season} ({len(val_df)} rows)"
        )
        folds.append((i, train_df, val_df))

    return folds


def rolling_origin_folds(
    df: pd.DataFrame,
    test_seasons: list[int] | None = None,
    min_train_season: int = 2012,
) -> list[tuple]:
    """Generate rolling-origin (walk-forward) train/val/test folds.

    For each test season ``T``: train = ``[min_train_season .. T-2]``, val =
    ``T-1``, test = ``T``. Unlike ``expanding_window_folds`` (where val == eval,
    a mildly optimistic in-the-loop estimate), each origin's *test* season is a
    clean forward holdout never used for tuning or early stopping — so
    aggregating per-origin test metrics mean±std turns the single-season point
    estimate into a distribution. The final origin (``test == TEST_SEASONS[0]``)
    reproduces the production ``temporal_split`` season-for-season, so a
    rolling-origin run is directly comparable to the headline single split.

    Distinct from the K-fold-over-seasons rejected in D1: every origin trains
    strictly on the past, preserving the deployment-mirror (no leakage).

    Re-slicing prepared rows is valid only while persisted features are
    split-independent. Depth-rank imputation and scaling fit inside each
    pipeline run, and snap percentages are already lagged and zero-filled.

    Returns:
        List of ``(origin_idx, train_df, val_df, test_df)`` tuples.
    """
    if test_seasons is None:
        test_seasons = ROLLING_ORIGIN_TEST_SEASONS

    df = regular_season(df)

    folds = []
    for i, test_season in enumerate(test_seasons):
        val_season = test_season - 1
        train_seasons = range(min_train_season, val_season)
        if not train_seasons:
            raise ValueError(
                f"rolling_origin_folds: test_season={test_season} leaves no train "
                f"seasons above min_train_season={min_train_season}."
            )
        train_df, val_df, test_df = _split_seasons(df, train_seasons, [val_season], [test_season])
        print(
            f"  Origin {chr(65 + i)}: train {train_seasons[0]}-{train_seasons[-1]} "
            f"({len(train_df)} rows), val {val_season} ({len(val_df)} rows), "
            f"test {test_season} ({len(test_df)} rows)"
        )
        folds.append((i, train_df, val_df, test_df))

    return folds
