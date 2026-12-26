"""Load representative splits and run isolated E2E and reproducibility tests."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from src.shared.position import Position

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALL_POSITIONS = tuple(Position.values())


def attach_external_source_columns(df: pd.DataFrame, rng=None) -> pd.DataFrame:
    """Add synthetic ff_opportunity / ESPN-QBR / contract columns to a raw
    weekly frame.

    In production ``src.data.loader`` merges these external-source columns onto
    every weekly row; synthetic test frames bypass the loader, so any test that
    then runs ``build_features`` + ``build_position_features`` must add them
    here or the prior-season aggregates won't materialise and the position
    ``include_features`` / ``attn_history_stats`` whitelists raise ``KeyError``.
    Single source of truth for the column list (mirrors
    ``src.data.external_sources``). Mutates and returns ``df``.
    """
    import numpy as np

    from src.data.external_sources import (
        CONTRACT_FEATURE_COLUMNS,
        FF_OPP_FEATURE_COLUMNS,
        QBR_FEATURE_COLUMNS,
    )

    if rng is None:
        rng = np.random.default_rng(0)
    n = len(df)
    for col in FF_OPP_FEATURE_COLUMNS:
        df[col] = rng.uniform(0.0, 20.0, n)
    for col in QBR_FEATURE_COLUMNS:  # qbr_total ~0-100, pts_added ~ small
        df[col] = rng.uniform(0.0, 80.0, n)
    for col in CONTRACT_FEATURE_COLUMNS:
        df[col] = rng.uniform(0.0, 1.0, n)
    return df


_SPLITS_DIR = _PROJECT_ROOT / "data" / "splits"


def _top_n_players(df: pd.DataFrame, n: int) -> pd.Index:
    """Return the ``n`` player_ids with the most rows in ``df`` (stable order)."""
    return (
        df.groupby("player_id").size().sort_values(ascending=False, kind="mergesort").head(n).index
    )


def _load_player_splits(
    position: str, n_players: int = 50
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and slice pre-engineered splits for a player-level position."""
    train = pd.read_parquet(_SPLITS_DIR / "train.parquet")
    val_full = pd.read_parquet(_SPLITS_DIR / "val.parquet")
    test_full = pd.read_parquet(_SPLITS_DIR / "test.parquet")

    pos_train_all = train[train["position"] == position]
    top_players = _top_n_players(pos_train_all, n_players)

    # Train: take the most recent 2 seasons to bound runtime
    recent_seasons = sorted(pos_train_all["season"].unique())[-2:]
    pos_train = pos_train_all[
        pos_train_all["season"].isin(recent_seasons) & pos_train_all["player_id"].isin(top_players)
    ].copy()

    pos_val = val_full[
        (val_full["position"] == position) & val_full["player_id"].isin(top_players)
    ].copy()
    pos_test = test_full[
        (test_full["position"] == position) & test_full["player_id"].isin(top_players)
    ].copy()

    # Fallback: if val or test are too small (test set has different players),
    # reuse the last weeks of train so each split has rows.
    if len(pos_val) < 20:
        pos_val = pos_train_all[
            pos_train_all["season"].isin(recent_seasons)
            & pos_train_all["player_id"].isin(top_players)
            & (pos_train_all["week"] >= 15)
        ].copy()
    if len(pos_test) < 20:
        pos_test = pos_train_all[
            pos_train_all["season"].isin(recent_seasons)
            & pos_train_all["player_id"].isin(top_players)
            & (pos_train_all["week"] < 10)
        ].copy()

    return pos_train, pos_val, pos_test


def _build_k_splits(n_players: int = 30) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build tiny K splits using the K loader (cached PBP parquet).

    Mirrors the logic in ``src/k/run_pipeline.py``: loads the reconstructed
    kicker weekly data, computes targets + features on the full frame, then
    splits by season (train<=2023 / val=2024 / test=2025) and subsets to
    the top-N most active kickers.
    """
    from src.k.data import load_data
    from src.k.features import compute_features
    from src.k.targets import compute_targets

    full = load_data()
    full = compute_targets(full)
    compute_features(full)

    top = _top_n_players(full, n_players)
    full = full[full["player_id"].isin(top)].copy()

    train = full[full["season"] <= 2023].copy()
    val = full[full["season"] == 2024].copy()
    test = full[full["season"] == 2025].copy()
    return train, val, test


def _build_dst_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build tiny D/ST splits using the DST team-level builder."""
    from src.dst.data import build_data
    from src.dst.features import compute_features
    from src.dst.targets import compute_targets

    full = build_data()
    full = compute_targets(full)
    compute_features(full)

    # Restrict to the last 4 seasons so rolling features stabilise while
    # keeping the frame tiny enough for a <20s pipeline round-trip.
    full = full[full["season"] >= 2022].copy()

    train = full[full["season"] <= 2023].copy()
    val = full[full["season"] == 2024].copy()
    test = full[full["season"] == 2025].copy()
    return train, val, test


def load_tiny_splits(position: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return a tiny (train, val, test) triple for the given position."""
    position = position.upper()
    if position in ("QB", "RB", "WR", "TE"):
        return _load_player_splits(position)
    if position == "K":
        return _build_k_splits()
    if position == "DST":
        return _build_dst_splits()
    raise ValueError(f"Unknown position {position!r}")


# ---------------------------------------------------------------------------
# Pipeline invocation with isolated cwd
# ---------------------------------------------------------------------------


def run_pipeline_in_tmp(
    position: str,
    cfg: dict,
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tmp_path: Path,
    seed: int = 42,
) -> dict:
    """Run the pipeline with explicit output ownership and unchanged process cwd."""
    from dataclasses import replace

    from src.shared.pipeline import run_pipeline
    from src.training.context import RunContext

    train_df, val_df, test_df = splits
    context = replace(RunContext.defaults(seed=seed), output_root=tmp_path)
    return run_pipeline(
        position, cfg, train_df.copy(), val_df.copy(), test_df.copy(), context=context
    )
