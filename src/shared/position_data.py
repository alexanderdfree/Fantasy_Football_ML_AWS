"""Production position inputs shared by training, prediction and diagnostics."""

from __future__ import annotations

from functools import partial

import pandas as pd

from src.config import SCORING, SPLITS_DIR, TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.shared.aggregate_targets import POSITION_TARGET_MAP, predictions_to_fantasy_points
from src.shared.comparison_truth import attach_comparison_actuals, comparison_source_availability


def filter_to_position(df: pd.DataFrame, pos_code: str) -> pd.DataFrame:
    """Filter after the temporal split, then remove one-hot position indicators."""
    selected = df[df["position"] == pos_code].copy()
    selected.drop(
        columns=[f"pos_{pos}" for pos in POSITION_TARGET_MAP], errors="ignore", inplace=True
    )
    return selected


def compute_offense_targets(df: pd.DataFrame, position: str) -> pd.DataFrame:
    """Preserve raw observation availability before zero-filling training heads."""
    df = df.copy()
    available = comparison_source_availability(df, position)
    targets = POSITION_TARGET_MAP[position]
    for name in targets:
        if name != "fumbles_lost":
            df[name] = df[name].fillna(0)
    df["fumbles_lost"] = (
        df["sack_fumbles_lost"].fillna(0)
        + df["rushing_fumbles_lost"].fillna(0)
        + df["receiving_fumbles_lost"].fillna(0)
    )

    # Compare to the full PPR total by backing out unmodeled contributions.
    # TE diagnostic frames can omit non-target columns. Both receiver groups
    # also accept standalone target frames without an upstream total.
    if "fantasy_points" in df or position in ("QB", "RB"):
        preds = {name: df[name].to_numpy() for name in targets}
        residual = df["fantasy_points"] - predictions_to_fantasy_points(position, preds, "ppr")
        for name, weight in SCORING.items():
            if name not in targets and (position != "TE" or name in df):
                residual = residual - df[name].fillna(0) * weight
        n_bad = (residual.abs() > 0.01).sum()
        if n_bad:
            print(
                f"WARNING: {n_bad} {position} rows have target decomposition discrepancy > 0.01 pts"
            )

    # nflverse also counts two-point conversions. They are absent from SCORING.
    if "fantasy_points_ppr" in df:
        n_mismatch = ((df["fantasy_points"] - df["fantasy_points_ppr"]).abs() > 0.5).sum()
        if n_mismatch:
            print(f"INFO: {n_mismatch} rows differ from nflverse fantasy_points_ppr by > 0.5 pts")
    return attach_comparison_actuals(df, position, available)


def compute_team_rb_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all backs in each game before the minimum-games filter."""
    return (
        df.groupby(["recent_team", "season", "week"])
        .agg(team_rb_carries=("carries", "sum"), team_rb_targets=("targets", "sum"))
        .reset_index()
    )


def _native_frame(
    pos: str, *, impute_context: bool = True, through: int | None = None
) -> pd.DataFrame:
    """Build full K/DST histories before any season or minimum-games filtering."""
    if pos == "K":
        from src.k.data import load_data as load
        from src.k.features import compute_features
        from src.k.targets import compute_targets
    elif pos == "DST":
        from src.dst.data import build_data as load
        from src.dst.features import compute_features
        from src.dst.targets import compute_targets
    else:
        raise ValueError(f"No native data loader for position: {pos}")

    frame = load() if impute_context else load(impute_context=False)
    if through is not None:
        frame = frame.loc[frame["season"].le(through)].copy()
    frame = compute_targets(frame)
    compute_features(frame)
    return frame


def _native_splits(pos: str, frame: pd.DataFrame, *, filter_training: bool):
    if pos == "K":
        from src.k.data import season_split

        return season_split(frame, filter_training=filter_training)
    return tuple(
        frame[frame["season"].isin(seasons)].copy()
        for seasons in (TRAIN_SEASONS, VAL_SEASONS, TEST_SEASONS)
    )


def load_position_frames(pos: str, *, impute_context: bool = True):
    """Load holdout frames without building unused attention histories."""
    if pos in POSITION_TARGET_MAP:
        return tuple(
            pd.read_parquet(f"{SPLITS_DIR}/{name}.parquet") for name in ("train", "val", "test")
        )
    if pos in ("K", "DST"):
        return _native_splits(
            pos, _native_frame(pos, impute_context=impute_context), filter_training=impute_context
        )
    raise ValueError(f"Unknown position: {pos}")


def _fill_fold_context(train, val, test, feature_cols, *, context_fills, fill_nans_fn):
    values = context_fills(train)
    frames = [frame.fillna(values) for frame in (train, val, test)]
    prepared = fill_nans_fn(*frames, feature_cols)
    prepared[0].attrs["native_context_fills"] = values
    return prepared


def with_fold_imputation(pos, cfg):
    """Fit deferred Vegas context on each fold's own training rows, including refits."""
    if pos == "K":
        from src.k.data import context_fills
    elif pos == "DST":
        from src.dst.data import context_fills
    else:
        raise ValueError(f"No native context for position: {pos}")

    fill = cfg["fill_nans_fn"]
    if getattr(fill, "func", None) is not _fill_fold_context:
        fill = partial(_fill_fold_context, context_fills=context_fills, fill_nans_fn=fill)
    return {**cfg, "fill_nans_fn": fill}


def native_frame_and_config(pos, cfg, *, through: int | None = None):
    """Bind native histories through the cutoff, before fit-specific selection and fills."""
    frame = _native_frame(pos, impute_context=False, through=through)
    cfg = with_fold_imputation(pos, cfg)
    if pos == "K":
        from src.k.config import POSITION_CONFIG
        from src.k.data import load_kicks
        from src.k.features import build_nested_kick_history

        stats = list(cfg.get("attn_kick_stats", POSITION_CONFIG.attn_kick_stats))
        history = partial(
            build_nested_kick_history,
            kicks_df=load_kicks(frame),
            kick_stats=stats,
            max_games=cfg.get("attn_max_games", POSITION_CONFIG.attn_max_games),
            max_kicks_per_game=cfg.get(
                "attn_max_kicks_per_game", POSITION_CONFIG.attn_max_kicks_per_game
            ),
        )
        cfg = {**cfg, "attn_kick_stats": stats, "attn_history_builder_fn": history}
    return frame, cfg


def provide_native_dataset(pos, cfg, *, cross_validation=False):
    """Return pipeline arguments and the bound config for K or DST."""
    frame, cfg = native_frame_and_config(pos, cfg)
    if cross_validation:
        # K's holdout-only games filter must not run before expanding-window CV.
        train = frame[frame["season"].isin(TRAIN_SEASONS + VAL_SEASONS)].copy()
        test = frame[frame["season"].isin(TEST_SEASONS)].copy()
        return (train, test), cfg
    # Single-origin Ridge tuning also needs every observed validation game.
    return _native_splits(pos, frame, filter_training=False), cfg


def prepare_native_ablation(pos: str):
    from src.shared.registry import get_config

    return provide_native_dataset(pos, dict(get_config(pos)))
