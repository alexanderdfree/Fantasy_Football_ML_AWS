"""Offline historical prediction, metadata and cache generation.

The builder owns data loading and inference and uses HTTP-independent snapshot
state. Production HTTP workers use the shared artifact reader directly.
"""

import hashlib
import io
import json
import os
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import numpy as np
import pandas as pd
import torch

import src.data.roster_meta as roster_meta
import src.dst.data as dst_data
import src.dst.features as dst_features
import src.k.data as k_data
import src.k.features as k_features
from src.artifacts import serving_snapshot, snapshot_runtime
from src.artifacts import snapshot_state as app_pkg
from src.artifacts.model_sync import refresh_sentinel_mtime
from src.artifacts.position_metadata import _ALL_POSITIONS, _ALL_TARGETS, _APPENDED_POSITIONS
from src.config import (
    CACHE_DIR,
    SCORING_HALF_PPR,
    SCORING_STANDARD,
    SEASONS,
    TEST_SEASONS,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from src.contracts.serialization import (
    _EXPERT_PRED_PREFIXES,
    _MODEL_PRED_COLUMNS,
    _MODEL_PRED_PREFIXES,
    _VALID_SCORING,
    _actual_col,
    _pred_col,
    _safe_num,
)
from src.data.cache_io import cache_signature
from src.data.espn_projections import load_espn_with_gsis_id, project_espn_to_fantasy
from src.data.expert_sources import (
    load_sleeper_with_gsis_id,
    project_expert_comparison,
    project_nflcom_to_fantasy,
    score_offensive_projections,
)
from src.data.loader import compute_fantasy_points
from src.data.nflcom_loader import load_nflcom_with_gsis_id
from src.data.providers.snapshot import live_provider_sources
from src.data.release import SEAL_NAME as DATA_RELEASE_SEAL_NAME
from src.data.split import read_splits
from src.evaluation.metrics import compute_metrics
from src.shared.aggregate_targets import (
    DST_TARGETS,
    POSITION_TARGET_MAP,
    predictions_to_fantasy_points,
)
from src.shared.comparison_scoring import score_actual_components
from src.shared.evaluation_cohorts import (
    PRIOR_IMPORTANCE_COLUMN,
    PRIOR_RANK_COLUMN,
    prior_season_standings,
)
from src.shared.registry import get_inference_spec


def _compute_scoring_formats(df):
    if "fantasy_points_standard" not in df.columns:
        df["fantasy_points_standard"] = compute_fantasy_points(df, SCORING_STANDARD)
    if "fantasy_points_half_ppr" not in df.columns:
        df["fantasy_points_half_ppr"] = compute_fantasy_points(df, SCORING_HALF_PPR)


def _load_k_splits():
    """Load kicker data with features pre-computed on full dataset.

    K uses its own data pipeline because kicking stats (FG/PAT) are only
    available from 2025 onward via nflverse's weekly API, so they are
    reconstructed from play-by-play (1999+) for 2015-2025; it uses a
    cross-season split (Train 2015-2023, Val 2024, Test 2025).
    Also returns the per-kick records dataframe needed by the attention NN's
    nested kick-history builder at inference time.
    """
    # Keep missing inputs intact until the predictor resolves the bundle's
    # fit-specific medians. Legacy models used the unfiltered training years.
    k_df = k_data.load_data(impute_context=False)
    k_df = get_inference_spec("K")["compute_targets_fn"](k_df)
    k_features.compute_features(k_df)
    kicks_df = k_data.load_kicks(k_df)
    train, val, test = k_data.season_split(k_df, filter_training=False)
    return train, val, test, kicks_df


def _load_dst_splits():
    """Load D/ST data with features pre-computed on full dataset.

    D/ST operates at team level (not player level), built from schedule
    scores and opponent offensive stats.
    """
    dst_df = dst_data.build_data(allow_scoring_fetch=False, impute_context=False)
    dst_df = get_inference_spec("DST")["compute_targets_fn"](dst_df)
    dst_features.compute_features(dst_df)
    train = dst_df[dst_df["season"].isin(TRAIN_SEASONS)].copy()
    val = dst_df[dst_df["season"].isin(VAL_SEASONS)].copy()
    test = dst_df[dst_df["season"].isin(TEST_SEASONS)].copy()
    return train, val, test


_EXPERT_KEY_COLS = ["player_id", "season", "week"]


def _historical_expert_seasons(results: pd.DataFrame) -> list[int]:
    """Seasons with played rows that can be joined to historical expert feeds."""
    if results.empty or "season" not in results.columns:
        return []
    mask = pd.Series(True, index=results.index)
    if "fantasy_points" in results.columns:
        mask &= pd.to_numeric(results["fantasy_points"], errors="coerce").notna()
    seasons = pd.to_numeric(results.loc[mask, "season"], errors="coerce").dropna()
    allowed = {int(s) for s in TEST_SEASONS}
    if allowed:
        seasons = seasons[seasons.astype(int).isin(allowed)]
    # nflreadpy rejects numpy integers, even for an in-range season.
    return sorted(int(s) for s in seasons.astype(int).unique())


def _project_rotowire_to_fantasy(
    raw_df: pd.DataFrame, pos: str, scoring_format: str
) -> pd.DataFrame:
    """Project Sleeper/RotoWire raw-stat rows onto this app's fantasy-point scale."""
    frame = raw_df.loc[raw_df["position"].eq(pos) & raw_df["player_id"].notna()]
    out = frame[_EXPERT_KEY_COLS].copy()
    if pos in POSITION_TARGET_MAP:
        out["rotowire_pred_total"] = score_offensive_projections(frame, scoring_format)
    elif pos == "DST":
        stats = frame.reindex(columns=DST_TARGETS).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        out["rotowire_pred_total"] = predictions_to_fantasy_points(
            pos, {key: stats[key].to_numpy() for key in DST_TARGETS}, scoring_format
        )
    else:
        return pd.DataFrame(columns=[*_EXPERT_KEY_COLS, "rotowire_pred_total"])
    return out


def _load_expert(source, loader, *args, required="position", **kwargs):
    """A missing expert should leave only that source unavailable."""
    try:
        frame = loader(*args, **kwargs)
        if frame is not None and (
            (not frame.empty and required in frame)
            or (source in {"espn", "rotowire"} and frame.attrs.get("archive_stats"))
        ):
            return frame
    except Exception as exc:
        print(f"[experts] {source} projections unavailable: {exc!r}")
    return None


def _assign_expert_totals(
    results: pd.DataFrame, source: str, scoring_format: str, df: pd.DataFrame, value_col: str
) -> None:
    if df.empty:
        return
    keys = results[_EXPERT_KEY_COLS].copy()
    projection = df[[*_EXPERT_KEY_COLS, value_col]].copy()
    for table in (keys, projection):
        table["player_id"] = table["player_id"].astype(str)
        for col in ("season", "week"):
            table[col] = pd.to_numeric(table[col], errors="coerce")
    projection = projection.dropna(subset=_EXPERT_KEY_COLS).drop_duplicates(
        _EXPERT_KEY_COLS, keep="last"
    )
    joined = keys.merge(projection, on=_EXPERT_KEY_COLS, how="left", sort=False)
    values = pd.to_numeric(joined[value_col], errors="coerce").to_numpy(dtype=np.float64)
    mask = ~np.isnan(values)
    results.loc[mask, _pred_col(source, scoring_format)] = np.round(values[mask], 2).astype(
        np.float32
    )


def _apply_expert_source(results, source, raw, *, compare):
    """Join native display forecasts and, for historical rows, independent graded totals."""
    project = {
        "espn": project_espn_to_fantasy,
        "nflcom": project_nflcom_to_fantasy,
        "rotowire": _project_rotowire_to_fantasy,
    }[source]
    for fmt in _VALID_SCORING:
        results[_pred_col(source, fmt)] = np.nan
        if compare:
            results[_pred_col(f"{source}_comparison", fmt)] = np.nan
        if raw is None:
            continue
        for pos in _ALL_POSITIONS:
            if compare:
                try:
                    shared = project_expert_comparison(raw, pos, fmt, source=source)
                    _assign_expert_totals(
                        results, f"{source}_comparison", fmt, shared, "expert_pred_total"
                    )
                except Exception as exc:
                    print(f"[experts] {source} {pos}/{fmt} comparison unavailable: {exc!r}")
                    results.attrs[f"{source}_complete"] = False
            if (source, pos) in {("nflcom", "DST"), ("rotowire", "K")}:
                continue
            try:
                projected = project(raw, pos, fmt)
                _assign_expert_totals(results, source, fmt, projected, f"{source}_pred_total")
            except Exception as exc:
                print(f"[experts] {source} {pos}/{fmt} projection failed: {exc!r}")
                results.attrs[f"{source}_complete"] = False
    if compare and source != "nflcom":
        # D/ST has one scoring rule across formats. The snapshot's D/ST comparison
        # column omits the points-allowed tier and only applies to defenses.
        results[_pred_col(source, "comparison")] = results[
            _pred_col(f"{source}_comparison", "ppr")
        ].where(results["position"].eq("DST"))


@live_provider_sources()
def _apply_expert_predictions(
    results: pd.DataFrame,
    *,
    nflcom_loader=None,
    rotowire_loader=None,
    espn_loader=None,
) -> None:
    """Load each historical feed once, preserving incomplete retrieval flags."""
    seasons = _historical_expert_seasons(results)
    loaders = {
        "nflcom": nflcom_loader or load_nflcom_with_gsis_id,
        "rotowire": rotowire_loader or load_sleeper_with_gsis_id,
        "espn": espn_loader or load_espn_with_gsis_id,
    }
    for source, loader in loaders.items():
        raw = None
        if seasons:
            if source == "nflcom":
                raw = _load_expert(source, loader, seasons=seasons)
            else:
                raw = _load_expert(source, loader, seasons)
        provider = "sleeper" if source == "rotowire" else source
        results.attrs[f"{source}_complete"] = not seasons or (
            raw is not None and raw.attrs.get(f"{provider}_fetch_complete_v1") is not False
        )
        _apply_expert_source(results, source, raw, compare=True)


def _apply_position_models(
    train, val, test, pos, results, *, kick_history=None, opponent_weekly=None, upcoming=False
):
    """Write per-format forecasts and, only for played rows, historical diagnostics."""
    from src.prediction.frames import predict_position, reduced_special_teams
    from src.shared.comparison_scoring import ACTUAL_BASIS, EXCLUDED_SOURCES, comparison_actuals

    # Select a registry-owned name before deriving any artifact filename.
    # A request may choose a supported position; its string must never become
    # the filesystem path supplied to a pickle-based model/scaler loader.
    for configured_position in _ALL_POSITIONS:
        if pos == configured_position:
            canonical_position = configured_position
            break
    else:
        raise ValueError(f"Unknown model position: {pos!r}")
    pos = canonical_position
    cache = app_pkg.current_cache()
    reg = get_inference_spec(pos)
    if upcoming:
        from src.prediction.forward import live_spec

        reg = live_spec(pos, reg)
    if kick_history is None and pos == "K":
        kick_history = cache.get("k_kicks_df")
    if (
        opponent_weekly is None
        and reg.get("opp_attn_kind") == "offense"
        and reg.get("opp_attn_history_stats")
    ):
        opponent_weekly = pd.read_parquet(f"{CACHE_DIR}/weekly_{SEASONS[0]}_{SEASONS[-1]}.parquet")
        if "season_type" in opponent_weekly:
            opponent_weekly = opponent_weekly[opponent_weekly["season_type"].eq("REG")].copy()
    prediction = predict_position(
        pos,
        train,
        val,
        test,
        reg,
        kicks=kick_history,
        opponent_weekly=opponent_weekly,
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
    )
    for key, error in prediction.errors.items():
        print(f"[prediction] {key}: {error}")
    # A reduced bundle can supply raw heads, but the dashboard and live
    # forecast columns promise complete, format-specific fantasy points.
    partial = {family for family, raw in prediction.raw.items() if reduced_special_teams(pos, raw)}
    index = prediction.frame.index
    with app_pkg.current_state().results_write_lock:
        owner = results.attrs if upcoming else cache
        errors = owner.setdefault("position_load_errors", {})
        for key in list(errors):
            if key == pos or key.startswith(f"{pos}_"):
                errors.pop(key)
        errors.update(prediction.errors)
        for family in _MODEL_PRED_PREFIXES:
            totals = None if family in partial else prediction.totals.get(family)
            for scoring in _VALID_SCORING:
                results.loc[index, _pred_col(family, scoring)] = (
                    np.round(totals[scoring], 2).astype(np.float32)
                    if totals is not None
                    else np.nan
                )
        # Keep the descriptor pinned by the predictor beside its exact raw
        # heads. Neither belongs in the historical cache for an upcoming game.
        metadata = {
            family: bundle.serving_metadata() for family, bundle in prediction.bundles.items()
        }
        if upcoming:
            results.attrs.setdefault("archive_models", {})[pos] = metadata
            results.attrs.setdefault("model_bundle_ids", {})[pos] = prediction.bundle_ids
            for family, raw in prediction.raw.items():
                for target, values in raw.items():
                    results.loc[index, f"pred_{family}_{target}"] = np.asarray(
                        values, dtype=np.float64
                    )
            return
        for scoring in _VALID_SCORING:
            results.loc[index, f"comparison_actual_{scoring}"] = comparison_actuals(
                prediction.frame, pos, scoring
            ).to_numpy(dtype=float)
        results.loc[index, "comparison_actual_basis"] = ACTUAL_BASIS
        results.loc[index, "comparison_excluded_sources"] = ",".join(EXCLUDED_SOURCES.get(pos, {}))
        for family in _MODEL_PRED_PREFIXES:
            raw = prediction.raw.get(family, {})
            components = pd.DataFrame(raw)
            for scoring in _VALID_SCORING:
                results.loc[index, _pred_col(f"{family}_comparison", scoring)] = (
                    score_actual_components(components, pos, scoring).to_numpy() if raw else np.nan
                )
            if pos == "DST":
                results.loc[index, _pred_col(family, "comparison")] = np.round(
                    results.loc[index, _pred_col(f"{family}_comparison", "ppr")], 2
                )
            for target in reg["targets"]:
                results.loc[index, f"pred_{family}_{target}"] = (
                    np.round(np.asarray(raw[target], dtype=np.float64), 2).astype(np.float32)
                    if target in raw
                    else np.nan
                )
        for target in reg["targets"]:
            if target in prediction.frame:
                results.loc[index, f"actual_{target}"] = prediction.frame[target].to_numpy(
                    dtype=np.float32
                )
        details = prediction.details
        if partial:
            metrics = {
                key: row
                for key, row in details["target_metrics"].items()
                if key not in ("total", "total_by_format")
            }
            details = {**details, "target_metrics": metrics}
        cache.setdefault("position_details", {})[pos] = details
        cache.setdefault("model_bundle_ids", {})[pos] = prediction.bundle_ids
        cache.setdefault("model_metadata", {})[pos] = metadata


def _artifact_only():
    return not app_pkg.allows_runtime_inference()


def _ensure_base_data():
    """Load splits + build empty results frame. Idempotent. No model loads."""
    snapshot_runtime._discard_invalidated_generation()
    if app_pkg.current_snapshot() is not None:
        return
    if _artifact_only():
        _ensure_metrics()
        return
    cache = app_pkg.current_cache()
    if cache.get("base_loaded"):
        return
    with app_pkg.current_state().cache_lock:
        # Re-check under lock: another thread may have populated between our
        # fast-path check and lock acquisition.
        if cache.get("base_loaded") or "results" in cache:
            return
        try:
            cache["prediction_inputs_fingerprint"] = _compute_models_fingerprint()[0]
            _load_base_data_locked()
        except Exception:
            # Shared split/K/DST initialization precedes per-position error
            # bookkeeping. Preserve the failure state while the original
            # exception propagates to request/prewarm diagnostics.
            cache["base_load_error"] = "Shared data initialization failed"
            raise
        cache.pop("base_load_error", None)


def _load_base_splits():
    """Load the skill train/val/test splits (REG-filtered + scoring formats).
    Shared by the boot path and the hydrated-container refresh path so the two
    can't drift (training/inference-path parity, AGENTS.md)."""
    train, val, test = read_splits()
    for df in [train, val, test]:
        _compute_scoring_formats(df)
    return train, val, test


def _offense_prior_standings(results, val):
    """Prior-season shared-component importance for the forecast-free ``elite_top24``.

    Each offense position's production target builder scores the validation
    split, so this truth matches the Batch cohort reports. K and D/ST stay
    unavailable: the skill split is not their authoritative source.
    """
    out = pd.DataFrame(
        np.nan, index=results.index, columns=[PRIOR_IMPORTANCE_COLUMN, PRIOR_RANK_COLUMN]
    )
    if val is None or val.empty or "position" not in results:
        return out
    for pos in ("QB", "RB", "WR", "TE"):
        rows = results["position"].eq(pos)
        if not rows.any():
            continue
        reg = get_inference_spec(pos)
        try:
            prior = reg["compute_targets_fn"](reg["filter_fn"](val))
        except KeyError as missing:
            # The cohort then reports ``prior_season_scores_missing``; it never
            # substitutes a full-fantasy or fabricated prior-season rank.
            print(f"[comparison] {pos} prior-season importance unavailable: missing {missing}")
            continue
        out.loc[rows] = prior_season_standings(results.loc[rows], [prior], pos).to_numpy()
    return out


def _prediction_splits():
    """One loader for historical boot, hydration retries and live forecasts."""
    skill = _load_base_splits()
    k_train, k_val, k_test, kicks = _load_k_splits()
    splits = dict.fromkeys(_ALL_POSITIONS, skill)
    splits["K"] = (k_train, k_val, k_test)
    splits["DST"] = _load_dst_splits()
    return splits, kicks


def _load_base_data_locked():
    splits, kicks = _prediction_splits()
    _, val, test = splits["QB"]
    keep_cols = [
        "player_id",
        "player_display_name",
        "position",
        "recent_team",
        "season",
        "week",
        "headshot_url",
        "fantasy_points",
        "fantasy_points_half_ppr",
        "fantasy_points_standard",
        # Pregame depth rank (last snapshot before game day): selects the
        # forecast-free ``weekly_depth_starters`` comparison cohort.
        "depth_chart_rank",
    ]
    keep_cols = [c for c in keep_cols if c in test.columns]
    # The skill parquet also carries kicker rows. Keep only authoritative
    # K/DST inputs and align their indices with the rows prediction writes.
    results = test.loc[~test["position"].isin(_APPENDED_POSITIONS), keep_cols].copy()
    results[[PRIOR_IMPORTANCE_COLUMN, PRIOR_RANK_COLUMN]] = _offense_prior_standings(results, val)
    offset = results.index.max() + 1 if len(results) else 0
    parts = [results]
    for pos in _APPENDED_POSITIONS:
        train, val, frame = splits[pos]
        frame = frame.set_axis(range(offset, offset + len(frame)))
        offset += len(frame)
        splits[pos] = (train, val, frame)
        rows = frame.reindex(columns=keep_cols)
        # Neither K nor DST has a reception term, so scoring is format invariant.
        for col in ("fantasy_points_half_ppr", "fantasy_points_standard"):
            if col in keep_cols and col not in frame:
                rows[col] = frame["fantasy_points"]
        if "headshot_url" in keep_cols and "headshot_url" not in frame:
            rows["headshot_url"] = ""
        parts.append(rows)
    results = roster_meta.attach_age_and_rookie(pd.concat(parts))

    # NaN denotes a missing prediction, distinct from a genuine zero. Allocate
    # raw-stat breakdowns and forecasts in one block to avoid fragmentation.
    columns = [
        *(_pred_col(model, fmt) for fmt in _VALID_SCORING for model in _MODEL_PRED_PREFIXES),
        *(f"actual_{t}" for t in _ALL_TARGETS),
        *(f"pred_{model}_{t}" for t in _ALL_TARGETS for model in _MODEL_PRED_PREFIXES),
    ]
    results = pd.concat(
        [results, pd.DataFrame(np.nan, index=results.index, columns=columns)], axis=1
    )
    _apply_expert_predictions(results)
    app_pkg.current_cache().update(
        splits=splits, k_kicks_df=kicks, results=results, positions_loaded=set(), base_loaded=True
    )


def _refresh_special_teams_locked(pos):
    """Rebuild live K/DST inputs after a model swap, keeping result rows aligned.

    On a row-count change, retain the aligned split. A fresh kicker model still
    needs the new per-kick history independently of that split (#441).
    """
    cache = app_pkg.current_cache()
    results = cache.get("results")
    if results is None:
        return
    try:
        if pos == "K":
            train, val, test, cache["k_kicks_df"] = _load_k_splits()
        else:
            train, val, test = _load_dst_splits()
    except Exception as exc:
        print(f"[{pos}] data refresh failed: {exc!r} — reusing cached inputs")
        return
    existing = results.index[results["position"] == pos]
    if len(existing) != len(test):
        print(f"[{pos}] split row count changed ({len(existing)} cached vs {len(test)} fresh)")
        return
    cache["splits"][pos] = (train, val, test.set_axis(existing))


def _load_splits_locked(results):
    """Restore splits for local inference without replacing hydrated results.

    The skill positions retain their parquet index. K and DST rows were
    appended, so their split indices must be remapped before writing forecasts.
    """
    try:
        splits, k_kicks_df = _prediction_splits()
    except Exception as exc:
        print(f"[app] _load_splits_locked failed: {exc!r} — splits unavailable")
        return
    cache = app_pkg.current_cache()
    for pos_label in _APPENDED_POSITIONS:
        pos_train, pos_val, pos_test = splits[pos_label]
        existing_index = results.index[results["position"] == pos_label]
        if len(existing_index) == len(pos_test):
            splits[pos_label] = (pos_train, pos_val, pos_test.set_axis(existing_index))
        else:
            # Row counts diverged, so the fresh frame's index can't be aligned
            # to the shared results frame; writing preds against its range index
            # would CREATE ghost rows in results (a ``.loc`` insert), not skip
            # them. Mark the position failed instead so _apply_position_models
            # never runs for it and /health surfaces the degradation (#1000).
            print(
                f"[{pos_label}] _load_splits_locked: row-count mismatch "
                f"({len(existing_index)} cached rows vs {len(pos_test)} fresh) — "
                f"marking {pos_label} failed (cannot align pred writes)"
            )
            _record_position_failure(
                pos_label,
                refresh_sentinel_mtime(pos_label),
                f"{pos_label} split row-count mismatch on hydrated container "
                f"({len(existing_index)} cached vs {len(pos_test)} fresh)",
            )
            # A later retry must not write predictions against an unaligned index.
            del splits[pos_label]
    cache["splits"] = splits
    cache["k_kicks_df"] = k_kicks_df


def _ensure_position_loaded(pos):
    """Load a position once per sentinel, including failed attempts."""
    if _artifact_only():
        return snapshot_runtime._ensure_metrics()
    _ensure_base_data()
    if app_pkg.current_snapshot() is not None:
        return
    cache = app_pkg.current_cache()
    attempted = pos in cache.get("positions_loaded", ()) or pos in cache.get("positions_failed", ())
    if attempted and not _sentinel_advanced(cache, pos):
        return
    with app_pkg.current_state().cache_lock:
        _load_positions_locked((pos,))


def _ensure_all_positions_loaded():
    """Warm all pending positions in parallel, raising only if every model failed."""
    if _artifact_only():
        return snapshot_runtime._ensure_metrics()
    _ensure_base_data()
    if app_pkg.current_snapshot() is not None:
        return
    with app_pkg.current_state().cache_lock:
        _load_positions_locked(_ALL_POSITIONS)
        cache = app_pkg.current_cache()
        if len(cache.get("positions_failed", ())) == len(_ALL_POSITIONS):
            raise RuntimeError(
                "All positions failed to load — see position_load_errors: "
                f"{list(cache.get('position_load_errors', {}))}"
            )


def _sentinel_advanced(cache, pos):
    """Compare to the last attempt, successful or failed."""
    stored = cache.get("positions_failed_mtime", {}).get(pos)
    if stored is None:
        stored = cache.get("positions_mtime", {}).get(pos)
    return stored is not None and refresh_sentinel_mtime(pos) > stored


def _record_position_failure(pos, sentinel, message):
    """A failed replacement must not leave the previous forecasts marked healthy."""
    cache = app_pkg.current_cache()
    if "metrics_by_format" in cache or app_pkg.current_state().snapshots.current() is not None:
        snapshot_runtime._invalidate_metrics_cache(reason=f"position-failed:{pos}")
    cache.get("positions_loaded", set()).discard(pos)
    cache.get("positions_mtime", {}).pop(pos, None)
    for key in ("position_details", "model_metadata", "model_bundle_ids"):
        cache.get(key, {}).pop(pos, None)
    results = cache.get("results")
    if isinstance(results, pd.DataFrame) and "position" in results:
        prefixes = tuple(
            prefix
            for model in _MODEL_PRED_PREFIXES
            for prefix in (f"{model}_pred", f"{model}_comparison_pred", f"pred_{model}_")
        )
        columns = [col for col in results if col.startswith(prefixes)]
        results.loc[results["position"] == pos, columns] = np.nan
    cache.setdefault("positions_failed", set()).add(pos)
    cache.setdefault("positions_failed_mtime", {})[pos] = sentinel
    cache.setdefault("position_load_errors", {})[pos] = message


def _load_positions_locked(positions):
    """One refresh policy for targeted inference and aggregate pre-warm.

    A verified disk generation only carries results. When a model changes,
    rederive splits on demand, aligned to those results (#550, #789). Keep
    cache updates in the calling thread. Workers must never take the parent's
    cache lock, and serialize pandas writes with the separate results lock.
    """
    cache = app_pkg.current_cache()
    if "splits" not in cache and cache.get("results") is not None:
        _load_splits_locked(cache["results"])
    if "splits" not in cache:
        for pos in positions:
            if pos not in cache.get("positions_loaded", ()) or _sentinel_advanced(cache, pos):
                _record_position_failure(
                    pos, refresh_sentinel_mtime(pos), f"Missing splits for {pos}"
                )
        return
    loaded = cache.setdefault("positions_loaded", set())
    failed = cache.setdefault("positions_failed", set())
    mtimes = cache.setdefault("positions_mtime", {})
    failed_mtimes = cache.setdefault("positions_failed_mtime", {})
    errors = cache.setdefault("position_load_errors", {})
    for pos in positions:
        # Recheck after acquiring the lock. A failed attempt stays cached until
        # the sentinel advances, so a persistent error cannot cause a retry storm.
        if _sentinel_advanced(cache, pos):
            loaded.discard(pos)
            failed.discard(pos)
            mtimes.pop(pos, None)
            failed_mtimes.pop(pos, None)
            for key in list(errors):
                if key == pos or key.startswith(f"{pos}_"):
                    errors.pop(key)
            cache.get("position_details", {}).pop(pos, None)
            if pos in _APPENDED_POSITIONS:
                _refresh_special_teams_locked(pos)
            if "metrics_by_format" in cache or len(positions) == 1:
                snapshot_runtime._invalidate_metrics_cache(reason=f"in-flight-refresh:{pos}")
            print(f"[{pos}] in-flight refresh detected (sentinel mtime advanced) — re-loading")

    def load(pos):
        # A refresh racing this attempt must be visible to the next request.
        sentinel = refresh_sentinel_mtime(pos)
        try:
            train, val, test = cache["splits"][pos]
            print(f"Applying {pos}-specific model...")
            _apply_position_models(train, val, test, pos, cache["results"])
            return pos, sentinel, None
        except Exception as exc:
            return pos, sentinel, exc

    pending = [pos for pos in positions if pos not in loaded and pos not in failed]
    if not pending:
        return
    if len(pending) == 1:
        outcomes = [load(pending[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(pending)) as pool:
            futures = [pool.submit(copy_context().run, load, pos) for pos in pending]
            outcomes = [future.result() for future in futures]
    for pos, sentinel, error in outcomes:
        if error is None:
            loaded.add(pos)
            mtimes[pos] = sentinel
        else:
            traceback.print_exception(error)
            _record_position_failure(pos, sentinel, repr(error))
            print(f"[app] {pos} fully failed: {error!r} — serving degraded")


# Only local inference computes input fingerprints. Both modes consume the
# same immutable generation via snapshot_runtime.
_REPO_ROOT = snapshot_runtime._REPO_ROOT
_K_PBP_SEASONS = tuple(s for s in k_data.SEASONS if s <= 2024)
_FULL_RAW_FINGERPRINT_FILES = frozenset(
    {
        f"depth_charts_v3_{cache_signature(SEASONS)}.parquet",
        f"dst_scoring_pbp_v1_{cache_signature(SEASONS)}.parquet",
        *(
            f"kicker_backfill_pbp_v1_{season}.parquet"
            for season in k_data.SEASONS
            if season >= 2025
        ),
    }
)
_SERVING_RAW_FINGERPRINT_FILES = frozenset(
    {
        ".release.json",
        *_FULL_RAW_FINGERPRINT_FILES,
        f"injuries_{SEASONS[0]}_{SEASONS[-1]}.parquet",
        *(
            {f"kicker_pbp_{_K_PBP_SEASONS[0]}_{_K_PBP_SEASONS[-1]}.parquet"}
            if _K_PBP_SEASONS
            else set()
        ),
        f"kicker_kicks_pbp_{k_data.SEASONS[0]}_{k_data.SEASONS[-1]}.parquet",
        f"rosters_{SEASONS[0]}_{SEASONS[-1]}.parquet",
        f"schedules_{SEASONS[0]}_{SEASONS[-1]}.parquet",
        f"snap_counts_{SEASONS[0]}_{SEASONS[-1]}.parquet",
        f"team_stats_{SEASONS[0]}_{SEASONS[-1]}.parquet",
        f"weekly_{SEASONS[0]}_{SEASONS[-1]}.parquet",
    }
)


def _iter_fingerprint_paths():
    """Yield absolute paths whose (size, mtime) define cache validity.

    Walks each position's model dir, the base data splits, and the production
    serving raw inputs. Any change to a trained model, a split, or one of those
    raw inputs invalidates the predictions cache automatically.

    Do not fingerprint every local ``data/raw/*.parquet``. Developer checkouts
    often contain analysis-only or loader-side-effect caches (contracts,
    redzone, expert-source joins, older kicker PBP, generated team_stats, etc.)
    that the production container does not boot-sync before trying to hydrate
    the S3 prediction cache. Including them makes locally seeded caches miss in
    ECS even when the actual serving inputs are identical.
    """
    for pos in _ALL_POSITIONS:
        for name in (".manifest-etag", ".synced_model_key"):
            identity = os.path.join(_REPO_ROOT, "src", pos.lower(), "outputs", name)
            if os.path.isfile(identity):
                yield identity
        model_dir = os.path.join(_REPO_ROOT, "src", pos.lower(), "outputs", "models")
        if not os.path.isdir(model_dir):
            continue
        for dirpath, _, filenames in os.walk(model_dir):
            for fname in filenames:
                yield os.path.join(dirpath, fname)
    splits_dir = os.path.join(_REPO_ROOT, "data", "splits")
    for name in ("train.parquet", "val.parquet", "test.parquet", DATA_RELEASE_SEAL_NAME):
        path = os.path.join(splits_dir, name)
        if os.path.isfile(path):
            yield path
    raw_dir = os.path.join(_REPO_ROOT, "data", "raw")
    if os.path.isdir(raw_dir):
        for fname in sorted(os.listdir(raw_dir)):
            if fname in _SERVING_RAW_FINGERPRINT_FILES:
                yield os.path.join(raw_dir, fname)


_FINGERPRINT_CONTENT_BYTES = 64 * 1024  # 64 KB head-sample per file
_FULL_CONTENT_FINGERPRINT_FILES = _FULL_RAW_FINGERPRINT_FILES | {
    ".release.json",
    DATA_RELEASE_SEAL_NAME,
}


def _compute_models_fingerprint():
    """Return (sha256_hex, files_list) over the fingerprint paths.

    Previously this combined ``(size, mtime_ns)`` per file. Mtime was the
    sensitive bit: ECS task replacement re-syncs the model dir from S3, and
    boto3's ``download_file`` stamps the local file with the *download* time,
    not the upload time on S3 — so every fresh container saw a different
    fingerprint and missed the cache on boot even when the content was
    byte-identical. Model files retain ``(size, head-bytes)`` hashing, where
    head-bytes is the first 64 KB of each file's content (every retrain rewrites
    weights at the start of the joblib pickle / torch state dict; even tiny
    config changes shift those leading bytes), and reading 64 KB per file
    keeps the boot-time fingerprint compute fast (~50ish files in the
    aggregate). Release metadata, depth charts, and historical K/DST scoring
    sources are hashed completely: later games can change without altering the
    first parquet row group or file size. In a coherent release, the release ID
    additionally identifies the complete content of every input dependency.
    """
    files = []
    paths = sorted(_iter_fingerprint_paths())
    h = hashlib.sha256()
    for path in paths:
        try:
            st = os.stat(path)
        except OSError:
            continue
        try:
            content = hashlib.sha256()
            with open(path, "rb") as f:
                if os.path.basename(path) in _FULL_CONTENT_FINGERPRINT_FILES:
                    for chunk in iter(lambda: f.read(_FINGERPRINT_CONTENT_BYTES), b""):
                        content.update(chunk)
                else:
                    content.update(f.read(_FINGERPRINT_CONTENT_BYTES))
        except OSError:
            # File disappeared between stat and open — same handling as the
            # stat OSError above (skip this entry; differing fingerprint will
            # naturally invalidate the cache).
            continue
        content_hash = content.hexdigest()
        rel = os.path.relpath(path, _REPO_ROOT)
        entry = {"path": rel, "size": st.st_size, "content_hash": content_hash}
        files.append(entry)
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(st.st_size).encode("ascii"))
        h.update(b"\x00")
        h.update(content_hash.encode("ascii"))
        h.update(b"\x00")
    return h.hexdigest(), files


def _snapshot_response_bytes():
    return snapshot_runtime._snapshot_response_bytes(
        fingerprint=None if _artifact_only() else _compute_models_fingerprint
    )


def _try_hydrate_from_disk():
    if _artifact_only():
        return snapshot_runtime._try_hydrate_from_disk()
    return snapshot_runtime._try_hydrate_from_disk(
        fingerprint=_compute_models_fingerprint,
        mtimes={pos: refresh_sentinel_mtime(pos) for pos in _ALL_POSITIONS},
    )


def _persist_cache_to_disk(*, required=False):
    """Publish a complete local generation only from unchanged inference inputs.

    Remote release publication belongs to the offline builder, which captured
    model heads before inference and performs the final pointer CAS.
    Required offline writes fail closed; runtime persistence remains best-effort.
    """

    def unavailable(reason):
        if required:
            raise RuntimeError(f"Required serving cache persistence failed: {reason}")
        return None

    if _artifact_only():
        return unavailable("artifact-only workers cannot construct snapshots")
    cache = app_pkg.current_cache()
    if "results" not in cache or "metrics_by_format" not in cache:
        return unavailable("results or metrics are missing")
    incomplete = [
        source
        for source in _EXPERT_PRED_PREFIXES
        if cache["results"].attrs.get(f"{source}_complete") is False
    ]
    if incomplete:
        reason = f"Expert results are incomplete: {', '.join(incomplete)}"
        print(f"[predcache] {reason} — not publishing incomplete results")
        return unavailable(reason)
    sha, input_files = _compute_models_fingerprint()
    expected = cache.get("prediction_inputs_fingerprint")
    if expected != sha or _any_position_sentinel_advanced():
        print("[predcache] inputs changed or not recorded before inference — skipping publication")
        return unavailable("inputs changed or were not recorded before inference")
    metrics_payload = {
        "metrics_by_format": cache["metrics_by_format"],
        "position_details": cache.get("position_details", {}),
        "position_load_errors": cache.get("position_load_errors", {}),
        "model_bundle_ids": cache.get("model_bundle_ids", {}),
        "model_metadata": cache.get("model_metadata", {}),
        "comparison_snapshot": cache.get("comparison_snapshot"),
    }
    try:
        parquet = io.BytesIO()
        cache["results"].to_parquet(parquet, index=True)
        snapshot = snapshot_runtime._snapshot_bytes()
        if snapshot is None:
            return unavailable("browser snapshot serialization failed")
        files = {
            snapshot_runtime._PREDICTIONS_PARQUET: parquet.getvalue(),
            snapshot_runtime._METRICS_JSON: json.dumps(metrics_payload).encode(),
            snapshot_runtime._FINGERPRINT_JSON: json.dumps(
                {
                    "schema_version": snapshot_runtime._PREDICTIONS_CACHE_SCHEMA_VERSION,
                    "computation_id": uuid.uuid4().hex,
                    "sha256": sha,
                    "files": input_files,
                }
            ).encode(),
            snapshot_runtime._SNAPSHOT_JSON: snapshot,
        }
        if _compute_models_fingerprint()[0] != expected or _any_position_sentinel_advanced():
            print("[predcache] inputs changed during serialization — skipping publication")
            return unavailable("inputs changed during serialization")
        directory = serving_snapshot.publish_local(snapshot_runtime._PREDICTIONS_CACHE_DIR, files)
        app_pkg.current_state().cache["snapshot_generation"] = directory.name
        print(f"[predcache] committed generation {directory.name[:12]}")
        return directory
    except Exception as exc:
        if required:
            raise RuntimeError("Required serving cache persistence failed") from exc
        print(f"[predcache] publication failed: {exc!r} — serving in-memory results")
        return None


def _ensure_metrics():
    if _artifact_only():
        return snapshot_runtime._ensure_metrics()
    snapshot_runtime._discard_invalidated_generation()
    if app_pkg.current_snapshot() is not None:
        return
    cache = app_pkg.current_cache()

    def ready():
        return (
            "metrics_by_format" in cache
            and not _any_position_sentinel_advanced()
            and not _positions_pending()
        )

    if ready():
        return
    with app_pkg.current_state().cache_lock:
        if ready():
            return
        if "metrics_by_format" in cache:
            # A sentinel touch need not change model bytes. Never let a stale
            # generation with the same fingerprint satisfy a refresh.
            snapshot_runtime._invalidate_metrics_cache(reason="sentinel-advance")
        elif _try_hydrate_from_disk() and not _positions_pending():
            return
        # A degraded disk generation omits errored positions from both sets.
        # Retry them once before publishing a complete aggregate (#834, #1442).
        cache["prediction_inputs_fingerprint"] = _compute_models_fingerprint()[0]
        _ensure_all_positions_loaded()
        _compute_metrics_locked()


def _any_position_sentinel_advanced() -> bool:
    cache = app_pkg.current_cache()
    # Snapshot the sets to tolerate concurrent position loads on this fast path.
    attempted = set(cache.get("positions_loaded", ())) | set(cache.get("positions_failed", ()))
    return any(_sentinel_advanced(cache, pos) for pos in attempted)


def _positions_pending() -> bool:
    """A hydrated position with errors needs a retry until an attempt is recorded."""
    cache = app_pkg.current_cache()
    loaded = cache.get("positions_loaded")
    if loaded is None:
        return False
    return not set(_ALL_POSITIONS).issubset(set(loaded) | set(cache.get("positions_failed", ())))


def _compute_metrics_locked():
    """Compute overall + per-position MAE/RMSE/R² for every model under each
    of the three scoring formats, caching the results under
    ``_cache["metrics_by_format"][fmt]``. Keeps ``_cache["metrics"]`` as a PPR
    alias for callers that haven't migrated.
    """
    cache = app_pkg.current_cache()
    results = cache["results"]
    metrics_by_format = {}
    for fmt in _VALID_SCORING:
        actual_col = _actual_col(fmt)
        if actual_col not in results.columns:
            continue
        actual_values = results[actual_col].values
        per_format = {}
        for name, prefix in _MODEL_PRED_COLUMNS:
            pred_col = _pred_col(prefix, fmt)
            if pred_col not in results.columns:
                per_format[name] = {"overall": None, "by_position": []}
                continue
            pred_series = results[pred_col]
            # Skip rows where this model has no prediction (a position whose
            # model failed to load). LightGBM and attn_nn are both trained for
            # all six positions, so K/DST rows are real, not skipped.
            available_mask = pred_series.notna().values
            if not available_mask.any():
                per_format[name] = {"overall": None, "by_position": []}
                continue
            y_avail = actual_values[available_mask]
            preds_avail = pred_series.values[available_mask]
            overall = compute_metrics(y_avail, preds_avail)
            positions_avail = results.loc[available_mask, "position"].values
            by_position = []
            for pos in _ALL_POSITIONS:
                pos_mask = positions_avail == pos
                if not pos_mask.any():
                    continue
                pm = compute_metrics(y_avail[pos_mask], preds_avail[pos_mask])
                # Round per-position metrics to 4 decimals to match the overall
                # row below — without this, by_position dicts ship full
                # double-precision floats while overall is pre-rounded.
                # _safe_num maps NaN/inf to None: compute_metrics returns
                # r2=NaN for <2-sample slices (e.g. a thin position/week), and a
                # literal NaN in the jsonified /api/metrics payload makes the
                # browser's JSON.parse reject the whole response (#363 F7).
                pm = {k: _safe_num(round(v, 4)) for k, v in pm.items()}
                pm["position"] = pos
                pm["n_samples"] = int(pos_mask.sum())
                by_position.append(pm)
            per_format[name] = {
                "overall": {k: _safe_num(round(v, 4)) for k, v in overall.items()},
                "by_position": by_position,
            }
        metrics_by_format[fmt] = per_format
    cache["metrics_by_format"] = metrics_by_format
    cache["metrics"] = metrics_by_format.get("ppr", {})
    owner = app_pkg.current_state()
    if not owner.defer_snapshot_publication:
        _persist_cache_to_disk()
        owner.publish()
    print("Ready!")


def _get_data(scoring="ppr"):
    """Full load: all positions + metrics for the requested scoring format."""
    _ensure_metrics()
    return snapshot_runtime._cached_data(scoring)
