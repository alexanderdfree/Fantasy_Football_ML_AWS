from numbers import Integral
from pathlib import Path

import pandas as pd

from src.config import (
    CV_VAL_SEASONS,
    K_FIRST_SEASON,
    POSITIONS,
    ROLLING_ORIGIN_TEST_SEASONS,
    SPLITS_DIR,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from src.data.cache_io import atomic_write_parquet
from src.data.identity import require_unique_games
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


def origin_seasons(
    test_season: int,
    *,
    position: str | None = None,
    window: int | None = None,
    refit: bool = False,
    min_train_season: int | None = None,
) -> tuple[list[int], list[int], list[int]]:
    """Resolve fit, validation and scoring years without truncating feature history.

    Selection trains through T−2. Once budgets are frozen, refitting includes
    T−1 and has no validation rows. A bounded window ends at the respective
    fit cutoff. Both paths exclude the scored season and the context year.
    """
    if position is not None and position not in POSITIONS:
        raise ValueError(f"Unknown position: {position}")
    if not isinstance(test_season, Integral) or isinstance(test_season, bool):
        raise ValueError("test_season must be an integer")
    start = TRAIN_SEASONS[0]
    if position == "K":
        start = max(start, K_FIRST_SEASON)
    if min_train_season is not None:
        start = max(start, min_train_season)
    stop = test_season if refit else test_season - 1
    if window is not None:
        if not isinstance(window, Integral) or isinstance(window, bool) or window < 1:
            raise ValueError("window must be a positive integer")
        start = max(start, stop - window)
    if start >= stop:
        raise ValueError(f"test_season={test_season} leaves no train seasons from {start}")
    return list(range(start, stop)), [] if refit else [test_season - 1], [test_season]


def _regular_games(df: pd.DataFrame) -> pd.DataFrame:
    games = regular_season(df)
    if "player_id" in games:
        require_unique_games(games)
    return games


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

    seasons = [*train_seasons, *val_seasons, *test_seasons]
    if len(set(seasons)) != len(seasons):
        raise AssertionError("Season overlap detected between splits")
    if not train_seasons or not val_seasons or not test_seasons or seasons != sorted(seasons):
        raise ValueError("Expected ordered, nonempty training, validation and test seasons")
    if train_seasons[0] < TRAIN_SEASONS[0]:
        raise ValueError("Cannot use context-only seasons for fitting")
    frames = _split_seasons(_regular_games(df), train_seasons, val_seasons, test_seasons)
    if any(frame.empty for frame in frames):
        raise ValueError("Cannot publish a split missing regular-season observations")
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
    min_train_season: int = TRAIN_SEASONS[0],
) -> list[tuple]:
    """Generate expanding-window CV folds.

    For each val season, training data includes all seasons from
    min_train_season up to (but not including) the val season.

    Returns:
        List of (fold_idx, train_df, val_df) tuples.
    """
    df = _regular_games(df)
    if val_seasons is None:
        val_seasons = CV_VAL_SEASONS

    folds = []
    for i, val_season in enumerate(val_seasons):
        train_seasons, _, _ = origin_seasons(val_season + 1, min_train_season=min_train_season)
        train_df, val_df = _split_seasons(df, train_seasons, [val_season])
        if train_df.empty or val_df.empty:
            raise ValueError(f"Missing train or validation data for fold {val_season}")
        print(
            f"  Fold {i + 1}: train seasons {train_df['season'].min()}-{train_df['season'].max()} "
            f"({len(train_df)} rows), val season {val_season} ({len(val_df)} rows)"
        )
        folds.append((i, train_df, val_df))

    return folds


def rolling_origin_folds(
    df: pd.DataFrame,
    test_seasons: list[int] | None = None,
    min_train_season: int = TRAIN_SEASONS[0],
    *,
    window: int | None = None,
) -> list[tuple]:
    """Generate rolling-origin (walk-forward) train/val/test folds.

    For each test season ``T``: train = ``[min_train_season .. T-2]``, val =
    ``T-1``, test = ``T``. Unlike ``expanding_window_folds`` (where val == eval,
    an in-the-loop estimate), T is held back from that origin's training and
    checkpoint selection. Historical years have informed prior model decisions.
    With an expanding training window the final origin reproduces the ordinary
    ``temporal_split`` season-for-season.

    Re-slicing prepared rows is valid only while persisted features are
    split-independent. Depth-rank imputation and scaling fit inside each
    pipeline run, and snap percentages are already lagged and zero-filled.

    Returns:
        List of ``(origin_idx, train_df, val_df, test_df)`` tuples.
    """
    if test_seasons is None:
        test_seasons = ROLLING_ORIGIN_TEST_SEASONS

    df = _regular_games(df)

    folds = []
    for i, test_season in enumerate(test_seasons):
        partitions = origin_seasons(test_season, min_train_season=min_train_season, window=window)
        val_season = test_season - 1
        train_df, val_df, test_df = _split_seasons(df, *partitions)
        if train_df.empty or val_df.empty or test_df.empty:
            raise ValueError(f"Missing train, validation or test data for origin {test_season}")
        print(
            f"  Origin {chr(65 + i)}: train {train_df['season'].min()}-{train_df['season'].max()} "
            f"({len(train_df)} rows), val {val_season} ({len(val_df)} rows), "
            f"test {test_season} ({len(test_df)} rows)"
        )
        folds.append((i, train_df, val_df, test_df))

    return folds
