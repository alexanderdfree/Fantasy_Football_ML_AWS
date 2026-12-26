"""Chronological inputs shared by local and Batch model-development screens.

The score frame is still called test_df by the numerical pipeline. In a
screen it represents one of the development years. Opening the standard
validation or test parquet is unnecessary and would expose confirmation data.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.config import DEVELOPMENT_SEASONS, SPLITS_DIR

SEASON_ENV = "FF_DEVELOPMENT_SEASON"


def development_season(origin: int | None = None) -> int:
    if origin is None:
        origin = int(os.environ.get(SEASON_ENV, DEVELOPMENT_SEASONS[-1]))
    if origin not in DEVELOPMENT_SEASONS:
        raise ValueError(f"Development season must be one of {DEVELOPMENT_SEASONS}, got {origin}")
    return origin


def development_split() -> dict:
    return {"role": "development", "season": development_season()}


def recorded_development_split(split: dict) -> dict:
    """Use the manifest year when collecting, respecting an explicit operator pin."""
    if (
        not isinstance(split, dict)
        or split.get("role") != "development"
        or type(split.get("season")) is not int
    ):
        raise ValueError(f"Invalid recorded development split: {split}")
    expected = {"role": "development", "season": development_season(split["season"])}
    if split != expected or (SEASON_ENV in os.environ and development_split() != expected):
        raise ValueError(f"Recorded development split conflicts with {SEASON_ENV}: {split}")
    return expected


def require_split(record: dict, *, expected: dict | None = None) -> None:
    """Unversioned historical results may have been scored on 2025."""
    expected = expected or development_split()
    if record.get("evaluation_split") != expected:
        raise ValueError(
            f"Missing or incompatible evaluation split, expected {expected}, "
            f"received {record.get('evaluation_split')}. Use results from the same screen."
        )


def require_origin_frames(frames, split: dict) -> None:
    """Callbacks may add features but cannot silently change calendar roles."""
    from src.data.split import origin_seasons

    train, val, test = frames
    year = split["season"]
    fit, validation, score = origin_seasons(year)
    if (
        train.empty
        or not train["season"].isin(fit).all()
        or set(val["season"]) != set(validation)
        or set(test["season"]) != set(score)
    ):
        raise ValueError(f"Frames changed the declared {split['role']} split for {year}")


def screen_frames(frame, *, origin: int | None = None, position: str | None = None):
    """Partition before player eligibility filtering or fold-specific context fills."""
    from src.config import K_FIRST_SEASON, TRAIN_SEASONS
    from src.data.split import rolling_origin_folds

    year = development_season(origin)
    floor = K_FIRST_SEASON if position == "K" else TRAIN_SEASONS[0]
    _, train, val, score = rolling_origin_folds(
        frame.loc[frame["season"].le(year)], test_seasons=[year], min_train_season=floor
    )[0]
    return train.reset_index(drop=True), val.reset_index(drop=True), score.reset_index(drop=True)


def general_frames(*, origin: int | None = None):
    from src.data.split import read_split
    from src.training.context import current_context

    context = current_context()
    root = context.splits_dir if context else Path(SPLITS_DIR)
    return screen_frames(read_split(root / "train.parquet"), origin=origin)


def get_runner(position: str, *, origin: int | None = None):
    """Adapt a legacy self-loading ablation to the same development policy.

    K and D/ST retain their native, unfiltered providers, with imputation
    deferred until the current origin's own train rows are known.
    """
    from src.shared.pipeline import run_pipeline
    from src.shared.position_data import native_frame_and_config
    from src.shared.registry import accepts_dataframes
    from src.training.context import current_context, use_context
    from src.tuning._execution import isolated_outputs

    year = development_season(origin)

    def run(*, seed, config, context=None):
        active = context or current_context()
        scope = (
            use_context(active)
            if active is not None
            else isolated_outputs(str(Path(SPLITS_DIR).resolve().parent), seed=seed)
        )
        with scope as execution:
            if accepts_dataframes(position):
                frames = general_frames(origin=year)
            else:
                frame, config = native_frame_and_config(position, config, through=year)
                frames = screen_frames(frame, origin=year, position=position)
            return run_pipeline(position, config, *frames, seed, context=execution.with_seed(seed))

    return run
