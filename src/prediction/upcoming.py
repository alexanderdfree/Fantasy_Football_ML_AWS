"""Live upcoming-week predictions: frame builder, inference, and artifact publication.

The forward-looking slate (matchups, Vegas lines, active rosters, injuries)
comes from ESPN (:mod:`src.data.espn_live`); historical context stays on
nflverse. To reuse the training feature functions and encodings, we splice synthetic player-week rows for the upcoming
slate onto the full nflverse history and run the real offline pipeline
(``load_raw_data`` -> ``preprocess`` -> ``engineer.build_features``), then feed
the upcoming slice to the shared per-position prediction adapter
(``core._apply_position_models``). The artifact is **built by a scheduled CI
job** (``.github/workflows/refresh-upcoming-week.yml``) and uploaded to S3;
serving only **downloads** it — a background poller syncs the latest from S3,
it does not build it in the serving container (ADR-0018; the in-container build
was reverted in #1069 -> #1076 because a 2-worker task OOMs running
``load_raw_data`` + ``build_features`` + inference).

K/DST reuse their separate training builders through upcoming_special_teams,
including live-season kick and opposing-offense histories.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

import src.data.roster_meta as roster_meta
from src.artifacts import forecast_archive, snapshot_runtime
from src.artifacts import upcoming as artifact
from src.artifacts import upcoming_transfer as upcoming_artifact
from src.config import CACHE_DIR, SEASONS
from src.contracts import upcoming_status
from src.contracts.serialization import (
    _MODEL_PRED_PREFIXES,
    _VALID_SCORING,
    _int_or_none,
    _player_row,
    _pred_col,
    _round_or_none,
    _safe_str,
)
from src.data import (
    espn_live,
    live_qbr,
    live_schedule,
    live_snap_counts,
    live_sources,
    nfl_source,
    official_inactives,
    practice_reports,
)
from src.data.cache_io import atomic_write_parquet
from src.data.expert_sources import EXPERT_SCORING_VERSION, load_sleeper_with_gsis_id
from src.data.external_sources import FF_OPP_FEATURE_COLUMNS
from src.data.live_build import (
    HISTORICAL_CACHE_ENV,
    historical_cache_dir,
    require_mutable_live_cache,
    run_in_live_overlay,
)
from src.data.loader import load_raw_data, load_team_week_stats
from src.data.nflcom_loader import load_nflcom_with_gsis_id
from src.data.official_rosters import OfficialRosterVerifier
from src.data.preprocessing import preprocess
from src.data.redzone_pbp import redzone_coverage, seed_live_redzone
from src.data.release import live_source_cache
from src.data.source_result import content_identity
from src.features.engineer import _OUT_SET_TEAM_NORMALIZATION, build_features
from src.features.roster_availability import weekly_roster_status
from src.prediction import forecast_evidence, kicker_roles, roster_sources, upcoming_special_teams
from src.prediction import historical as core
from src.prediction.forward import forward_identity, pin_forward_manifest
from src.prediction.live_experts import expert_coverage, load_live_rotowire, project_live_kickers
from src.shared import weather_features

UPCOMING_POSITIONS = (*espn_live.SKILL_POSITIONS, "K", "DST")
_ESPN_HEADSHOT = "https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"

# This is source coverage, separate from the fixed training/evaluation years.
_NFLCOM_ARCHIVE_LAST_SEASON = 2025

# Per-player, slowly-changing attributes that load_raw_data merges per game but
# the synthetic upcoming rows lack (no current-week merge exists yet). They're
# pass-through model features (build_features doesn't derive anything from them),
# so we carry each player's most-recent value forward onto the upcoming week.
# Depth is game-specific. Only current-season charts for the live team can
# supply it, with gaps counted separately from the model's missing-value fill.
_CARRYFORWARD_ATTRS = (
    "contract_apy_cap_pct",
    "contract_guaranteed",
    "contract_years_remaining",
    "contract_age",
)
# Defaults for rows still missing after carry-forward (rookies / new players) and
# for current-health columns (which are about *this* week, not the past).
# depth_chart_rank uses the TRAINING sentinel -1 (loader.py fills unknown ranks
# with -1), which build_position_features remaps to the train-mean of real ranks
# (~0 after standardization) — the same neutral value training gives unknown
# players. A literal 3.0 is NOT remapped: it standardizes as a real rank-3
# (buried), a train/serve mismatch that most hurt the depth-sensitive QB head
# (#1270). Missing practice reports use the fitted training mean in core;
# an unpublished team report must not be encoded as full participation.
_CONTEXT_DEFAULTS = {"depth_chart_rank": -1.0, "game_status": 1.0}


def _schedules_path() -> str:
    return os.path.join(CACHE_DIR, f"schedules_{SEASONS[0]}_{SEASONS[-1]}.parquet")


def _load_history(
    season: int,
    week: int,
    schedules: pd.DataFrame,
    roster_tables: dict | None = None,
    live_redzone: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Load archived history plus fresh, completed games in the live season.

    Evaluation seasons stay fixed. The CI builder is a fresh process each
    invocation; an isolated cache also prevents a schema-valid, stale current
    season parquet from being reused. Team box scores must advance with player
    stats because serving reconstructs attention tokens from both sources.
    """
    require_mutable_live_cache(CACHE_DIR)
    historical_root = historical_cache_dir(CACHE_DIR)
    archived = tuple(range(SEASONS[0], season))
    # Releases are sealed under the full configured range. Reading a
    # subset filename would miss that cache and silently refetch it.
    snapshot = preprocess(load_raw_data(list(SEASONS), cache_dir=historical_root))
    history = snapshot[snapshot["season"].isin(archived)].copy()
    extra = list(range(SEASONS[-1] + 1, season))
    if extra:
        with (
            tempfile.TemporaryDirectory(prefix="ff-live-archive-") as extra_cache,
            live_source_cache(extra_cache),
        ):
            intervening = preprocess(load_raw_data(extra, cache_dir=extra_cache))
            extra_teams = load_team_week_stats(extra, cache_dir=extra_cache)
            if set(extra) - set(intervening["season"]) or set(extra) - set(extra_teams["season"]):
                raise RuntimeError("Archived stats are not available for every history season")
            extra_schedules = pd.read_parquet(
                os.path.join(extra_cache, f"schedules_{extra[0]}_{extra[-1]}.parquet")
            )
            _augment_schedules_cache(extra_schedules)
            _merge_live_team_stats(extra_teams)
        history = pd.concat([history, intervening], ignore_index=True)

    played = schedules.loc[
        schedules["season"].eq(season)
        & schedules["game_type"].eq("REG")
        & schedules["week"].le(week)
        & schedules["home_score"].notna()
        & schedules["away_score"].notna()
    ]
    if played.empty:
        result = history.copy()
        result.attrs["live_history_sources"] = {
            "season": season,
            "completed_games": 0,
            "player_rows": 0,
            "coverage": {
                name: upcoming_status.coverage(0, 0)
                for name in ("snap_counts", "ff_opportunity", "qbr", "redzone")
            },
        }
        return result
    keys = pd.concat(
        [
            played[["season", "week", side]].rename(columns={side: "recent_team"})
            for side in ("home_team", "away_team")
        ],
        ignore_index=True,
    )
    with tempfile.TemporaryDirectory(prefix="ff-live-history-") as fresh_cache:
        # PFR can publish the new season later than player/PBP stats. Prepare
        # this optional source in the disposable cache: an empty frame means
        # unknown snaps, which the existing loader/preprocessor already handle.
        # Never persist that empty response in the archive or substitute last
        # season's snaps. The next CI build retries the real source.
        if season in SEASONS:
            # Historical replay uses the same sealed full-range inputs, filtered
            # to completed matchups below. It must not query today's sources.
            current = snapshot
            team_stats = load_team_week_stats(list(SEASONS), cache_dir=historical_root)
            opportunity_path = os.path.join(
                historical_root, f"ff_opportunity_{SEASONS[0]}_{SEASONS[-1]}.parquet"
            )
            qbr_recovery = {}
            snap_counts_recovery = {}
        else:
            with live_source_cache(fresh_cache):
                if roster_tables is not None:
                    # The loader and recovery paths must share the same live
                    # identities, without touching the sealed historical root.
                    for key, filename in (
                        ("weekly_rosters", f"rosters_weekly_{season}_{season}.parquet"),
                        ("seasonal_rosters", f"rosters_{season}_{season}.parquet"),
                        ("crosswalk", "player_id_bridge_v2.parquet"),
                        ("player_metadata", "player_metadata_v1.parquet"),
                    ):
                        atomic_write_parquet(
                            roster_tables[key], os.path.join(fresh_cache, filename)
                        )
                reused_pbp = seed_live_redzone(fresh_cache, season, played, live_redzone)
                try:
                    snaps = nfl_source.snap_counts([season])
                except Exception as exc:  # observed upstream 404 at the season opener
                    print(f"[upcoming_week] live snap counts unavailable: {exc!r}")
                    snaps = pd.DataFrame(columns=["pfr_player_id", "season", "week", "offense_pct"])
                atomic_write_parquet(
                    snaps, os.path.join(fresh_cache, f"snap_counts_{season}_{season}.parquet")
                )
                current = preprocess(load_raw_data([season], cache_dir=fresh_cache))
                team_stats = load_team_week_stats([season], cache_dir=fresh_cache)
            opportunity_path = os.path.join(
                fresh_cache, f"ff_opportunity_{season}_{season}.parquet"
            )
        current = current.merge(keys, on=["season", "week", "recent_team"], how="inner")
        if season not in SEASONS:
            recovery = (
                {"player_ids": roster_tables["crosswalk"]} if roster_tables is not None else {}
            )
            with live_source_cache(fresh_cache):
                current, snap_counts_recovery = live_snap_counts.recover_snap_counts(
                    current, schedules, season, **recovery
                )
                current, qbr_recovery = live_qbr.recover_qbr(current, schedules, season, **recovery)
            redzone = redzone_coverage(fresh_cache, season, played)
        opportunity_rows = 0
        opportunity = pd.DataFrame()
        if os.path.isfile(opportunity_path):
            opportunity_keys = ["player_id", "season", "week"]
            opportunity = pd.read_parquet(opportunity_path)
            opportunity_rows = len(
                opportunity.merge(current[opportunity_keys], on=opportunity_keys, how="inner")
            )
        actual = pd.MultiIndex.from_frame(current[["season", "week", "recent_team"]])
        missing = pd.MultiIndex.from_frame(keys).difference(actual)
        if len(missing):
            raise RuntimeError(
                f"Completed-game player stats are not available yet: {list(missing)}"
            )
        team_keys = keys.rename(columns={"recent_team": "team"})
        team_stats = team_stats.merge(team_keys, on=["season", "week", "team"], how="inner")
        missing_team = pd.MultiIndex.from_frame(team_keys).difference(
            pd.MultiIndex.from_frame(team_stats[["season", "week", "team"]])
        )
        if len(missing_team):
            raise RuntimeError(
                f"Completed-game team stats are not available yet: {list(missing_team)}"
            )
        _merge_live_team_stats(team_stats)
    source_coverage = _history_source_coverage(current, opportunity)
    if season not in SEASONS:
        source_coverage["redzone"] = redzone
    result = pd.concat([history, current], ignore_index=True)
    result.attrs["live_history_sources"] = {
        "season": season,
        "completed_games": len(played),
        "player_rows": len(current),
        "snap_counts": source_coverage["snap_counts"]["status"],
        "ff_opportunity": source_coverage["ff_opportunity"]["status"],
        "ff_opportunity_rows": opportunity_rows,
        "qbr_observed_rows": int(current["qbr_total"].notna().sum())
        if "qbr_total" in current
        else 0,
        "coverage": source_coverage,
        "redzone_origin": (
            "historical_release"
            if season in SEASONS
            else "verified_special_teams_pbp"
            if reused_pbp
            else "live_pbp"
            if redzone["observed"]
            else "missing_for_imputation"
        ),
        "snap_counts_recovery": snap_counts_recovery,
        "qbr_recovery": qbr_recovery,
    }
    return result


def _history_source_coverage(current: pd.DataFrame, opportunity: pd.DataFrame) -> dict:
    """Count actual observations before the model's missing-value encoding.

    Opportunity is expected only for players with pass/rush/receiving usage;
    players with no opportunities do not require a modeled opportunity row.
    QBR is expected for quarterbacks with passing attempts, not every player.
    """
    keys = ["player_id", "season", "week"]
    skill = current
    if "position" in current:
        skill = current[current["position"].isin(espn_live.SKILL_POSITIONS)]
    snap_rows = int(skill["snap_pct"].notna().sum()) if "snap_pct" in skill else 0
    usage = [c for c in ("attempts", "carries", "targets") if c in skill]
    expected_opp = skill.loc[skill[usage].fillna(0).gt(0).any(axis=1)] if usage else skill
    observed_opp = 0
    if not opportunity.empty and set([*keys, *FF_OPP_FEATURE_COLUMNS]).issubset(opportunity):
        usable = opportunity.loc[
            opportunity[list(FF_OPP_FEATURE_COLUMNS)].notna().all(axis=1), keys
        ]
        observed_opp = len(expected_opp[keys].merge(usable.drop_duplicates(keys), on=keys))
    qbs = skill[skill["position"].eq("QB")] if "position" in skill else skill.iloc[:0]
    if "attempts" in qbs:
        qbs = qbs[qbs["attempts"].fillna(0).gt(0)]
    observed_qbr = (
        int(qbs[["qbr_total", "pts_added"]].notna().all(axis=1).sum())
        if {"qbr_total", "pts_added"}.issubset(qbs)
        else 0
    )
    return {
        "snap_counts": upcoming_status.coverage(snap_rows, len(skill)),
        "ff_opportunity": upcoming_status.coverage(observed_opp, len(expected_opp)),
        "qbr": upcoming_status.coverage(observed_qbr, len(qbs)),
    }


# --------------------------------------------------------------------------
# Schedule-cache augmentation (Risk #1)
# --------------------------------------------------------------------------
def _augment_schedules_cache(sched_rows: pd.DataFrame) -> None:
    """Augment the mutable overlay by matchup, preserving the sealed release."""
    path = _schedules_path()
    if sched_rows is None or sched_rows.empty or not os.path.exists(path):
        return
    require_mutable_live_cache(CACHE_DIR)
    existing = pd.read_parquet(path)
    # ESPN and nflverse IDs differ for the same game. The matchup key prevents
    # duplicate schedule joins after adding the live season's completed games.
    keys = upcoming_special_teams.GAME_KEYS
    existing = upcoming_special_teams.normalize_schedules(existing)
    new = upcoming_special_teams.normalize_schedules(sched_rows)
    # Release schemas can encode optional IDs as strings in the live season
    # and integers in the historical cache. Keep numeric columns numeric so
    # Arrow can serialize the union (notably old_game_id).
    for col in existing.select_dtypes(include="number").columns.intersection(new.columns):
        new[col] = pd.to_numeric(new[col], errors="coerce")
    combined = pd.concat([existing, new], ignore_index=True).drop_duplicates(keys, keep="last")
    atomic_write_parquet(combined, path)
    # Drop the module-cached schedules so consumers re-read the augmented file.
    weather_features._schedule_cache = None


# --------------------------------------------------------------------------
# Frame assembly
# --------------------------------------------------------------------------
def _build_skeleton(
    season: int, week: int, slate: pd.DataFrame, roster: pd.DataFrame, history_columns
) -> pd.DataFrame:
    """Synthetic player-week rows for the upcoming slate, shaped like a
    preprocessed history row (raw stats absent → NaN; features come from prior
    games via ``build_features``'s shift/rolling, so the current row's own NaNs
    are never self-referenced)."""
    matchup = slate[["recent_team", "opponent_team", "is_home"]].drop_duplicates("recent_team")
    skel = roster.merge(matchup, on="recent_team", how="inner")
    skel["season"] = season
    skel["week"] = week
    skel["season_type"] = "REG"
    # Align to the history schema so concat doesn't introduce ragged columns;
    # absent stat columns become NaN (handled downstream).
    skel = skel.reindex(columns=list(dict.fromkeys(list(history_columns) + list(skel.columns))))
    return skel


def build_upcoming_week_frame(
    season: int,
    week: int,
    slate: pd.DataFrame,
    roster: pd.DataFrame,
    injuries_df: pd.DataFrame | None = None,
    rosters_df: pd.DataFrame | None = None,
    depth_chart_ranks: dict[str, float] | None = None,
    game_status_map: dict[str, float] | None = None,
    practice_status_map: dict[str, float] | None = None,
    contract_features: pd.DataFrame | None = None,
    schedules: pd.DataFrame | None = None,
    inactive_rows: pd.DataFrame | None = None,
    roster_tables: dict | None = None,
    live_redzone: pd.DataFrame | None = None,
):
    """Featurize the upcoming (season, week) via the real offline pipeline.

    Returns archived and current-season context plus marked synthetic rows.
    Inference excludes years already supplied by its train/validation frames,
    retaining the held-out year needed by career/debut features. Context matters because
    ``core._apply_position_models`` rebuilds every within-season lookback from
    the frame it receives — the attention game-history arrays, the
    ``shift(1)``-rolling L3 features, QB's ``season_starts_to_date`` — so a
    frame holding only week W served every mid-season week as a Week-1
    cold start (#1411). The artifact still serializes only the week-W rows
    (``run_upcoming_inference`` slices predictions, not inputs).
    ``injuries_df`` (ESPN Out/Doubtful), ``rosters_df``
    (``nfl_source.rosters_weekly``), and official gameday ``inactive_rows``
    (``status='INA'``) together size the role-inheritance vacancy out-set as
    training does. The supplied live active ``roster`` defines this week's
    available population, including nonparticipants. Without weekly rosters
    the live population remains usable, but RES/INA vacancies are unknown.
    QB role selection receives the live depth ranks before inheritance is computed;
    missing ranks retain the prior-role fallback. Historical QB context uses the
    participation-based role proxy, while the marked upcoming rows never do.
    ``depth_chart_ranks`` / ``game_status_map`` /
    ``practice_status_map`` / ``contract_features`` are the live role/health/
    contract signals applied in ``_fill_current_week_context`` (``None`` →
    carry-forward / defaults only).
    """
    if schedules is None:
        schedules = nfl_source.schedules([season])
    # Require completed player/team box scores strictly for weeks before the
    # target week (matching upcoming_special_teams.before_week): schedules
    # publish scores within minutes of early-window TNF/Friday/Saturday games,
    # while nflverse player_stats and team_stats publish nightly.
    history = _load_history(
        season, week - 1, schedules, roster_tables=roster_tables, live_redzone=live_redzone
    )
    # A cold history load creates the base schedule cache. Augment afterwards
    # so the first uncached build receives the live calendar too.
    _augment_schedules_cache(schedules)
    history = upcoming_special_teams.before_week(history, season, week)
    history["_is_upcoming"] = False
    skel = _build_skeleton(season, week, slate, roster, history.columns)
    skel["_is_upcoming"] = True
    keys = ["player_id", "season", "week"]
    if pd.MultiIndex.from_frame(history[keys]).isin(pd.MultiIndex.from_frame(skel[keys])).any():
        raise RuntimeError("The upcoming slate overlaps completed player games")
    combined = pd.concat([history, skel], ignore_index=True)
    availability_rosters = _availability_rosters(
        season, week, roster, rosters_df, inactive_rows=inactive_rows
    )
    featurized = build_features(
        combined,
        injuries_df=injuries_df,
        rosters_df=availability_rosters,
        qb_depth_chart_ranks=depth_chart_ranks,
    )
    if not featurized.index.is_unique:
        # _apply_position_models writes predictions by index; a duplicated index
        # would land week-W predictions on context rows (and vice versa).
        raise RuntimeError("build_features returned a non-unique index")
    sl = featurized[featurized["_is_upcoming"].eq(True)].copy()
    sl = _fill_current_week_context(
        sl, history, depth_chart_ranks, game_status_map, practice_status_map, contract_features
    )
    # Season-to-date context is REG-only already: preprocess() filters history to
    # REG and _build_skeleton stamps REG on the synthetic rows.
    ctx = featurized[featurized["_is_upcoming"].eq(False)]
    if week > 1 and ctx[ctx["season"].eq(season)].empty:
        # Mid-season with no completed-week rows (e.g. nflverse weekly lagging)
        # degrades to exactly the #1411 one-week cold-start — make it visible.
        print(
            f"[upcoming_week] WARNING: no season-to-date rows for {season} W{week}; attention history/rollups will cold-start"
        )
    # No ignore_index: _apply_position_models writes predictions by index, so
    # both slices must keep their original (disjoint) ``featurized`` indices.
    result = pd.concat([ctx, sl])
    result.attrs["live_history_sources"] = history.attrs.get("live_history_sources", {})
    return result


def _fill_current_week_context(
    slice_df: pd.DataFrame,
    history: pd.DataFrame,
    depth_chart_ranks: dict[str, float] | None = None,
    game_status_map: dict[str, float] | None = None,
    practice_status_map: dict[str, float] | None = None,
    contract_features: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Populate the current-week contextual columns the synthetic rows lack.

    Depth is a current assignment. Use the training sentinel when a verified
    team chart is missing. Only contract values can carry forward.
    ESPN sets current game status. Official NFL reports and nflverse set practice status for covered
    players. Unknown practice reports are marked for fitted-mean imputation
    in core. The remaining ``_CARRYFORWARD_ATTRS`` carry forward.
    """
    # --- live signals that should beat the (possibly stale) carry-forward ---
    if "depth_chart_rank" in slice_df.columns:
        slice_df["depth_chart_rank"] = slice_df["player_id"].map(depth_chart_ranks or {})
    if contract_features is not None and not contract_features.empty:
        for col in live_sources.CONTRACT_FEATURE_COLUMNS:
            if col in slice_df.columns and col in contract_features.columns:
                live = slice_df["player_id"].map(contract_features[col])
                slice_df[col] = live.where(live.notna(), slice_df[col])
    # --- carry slowly-changing attrs forward for anything still missing ---
    present = [c for c in _CARRYFORWARD_ATTRS if c in history.columns and c in slice_df.columns]
    if present:
        latest = (
            history.sort_values(["player_id", "season", "week"])
            .groupby("player_id")[present]
            .last()
        )
        for c in present:
            carried = slice_df["player_id"].map(latest[c])
            slice_df[c] = slice_df[c].where(slice_df[c].notna(), carried)
    # --- live current-week health overrides the healthy default ---
    if game_status_map and "game_status" in slice_df.columns:
        gs = slice_df["player_id"].map(game_status_map)
        slice_df["game_status"] = gs.where(gs.notna(), slice_df["game_status"])
    slice_df["practice_status"] = slice_df["player_id"].map(practice_status_map or {})
    slice_df["_practice_status_missing"] = slice_df["practice_status"].isna()
    for col, default in _CONTEXT_DEFAULTS.items():
        if col in slice_df.columns:
            slice_df[col] = slice_df[col].fillna(default)
    return slice_df


# --------------------------------------------------------------------------
# Inference (reuse core._apply_position_models verbatim)
# --------------------------------------------------------------------------
def run_upcoming_inference(
    featurized: pd.DataFrame,
    roster: pd.DataFrame,
    slate: pd.DataFrame,
    season: int,
    week: int,
    *,
    splits,
    special_teams: upcoming_special_teams.SpecialTeamsFrames | None = None,
):
    """Predict with full season context, then return only the forecast week (#1411)."""
    # Keep each input schema separate. K's merge sentinel columns must not
    # appear as all-NaN columns in DST or skill-position frames.
    frames = {}
    if special_teams is not None:
        featurized = featurized.reset_index(drop=True)
        offset = len(featurized)
        for pos, frame in (("K", special_teams.kicker), ("DST", special_teams.defense)):
            frame = frame.set_axis(range(offset, offset + len(frame)))
            offset += len(frame)
            frame["_is_upcoming"] = frame["season"].eq(season) & frame["week"].eq(week)
            frames[pos] = frame
    columns = [
        "player_id",
        "position",
        "recent_team",
        "season",
        "week",
        "opponent_team",
        "is_home",
        "implied_team_total",
        "headshot_url",
        "player_display_name",
        "_is_upcoming",
        "is_returning_from_absence",
    ]
    results = pd.concat(
        [frame.reindex(columns=columns) for frame in (featurized, *frames.values())]
    )
    # Index-preserving display + matchup enrichment (.map keeps the index that
    # _apply_position_models writes against).
    name_map = dict(
        zip(roster["player_id"], roster.get("espn_name", roster["player_id"]), strict=False)
    )
    head_map = {
        pid: _ESPN_HEADSHOT.format(espn_id=eid)
        for pid, eid in zip(roster["player_id"], roster.get("espn_id", []), strict=False)
        if eid
    }
    spread_map = dict(zip(slate["recent_team"], slate["spread_line"], strict=False))
    total_map = dict(zip(slate["recent_team"], slate["total_line"], strict=False))
    results["player_display_name"] = (
        results["player_id"]
        .map(name_map)
        .fillna(results["player_display_name"])
        .fillna(results["player_id"])
    )
    results["headshot_url"] = (
        results["player_id"].map(head_map).fillna(results["headshot_url"]).fillna("")
    )
    results["spread_line"] = results["recent_team"].map(spread_map)
    results["total_line"] = results["recent_team"].map(total_map)

    for fmt in _VALID_SCORING:
        for prefix in _MODEL_PRED_PREFIXES:
            results[_pred_col(prefix, fmt)] = np.nan
    results.attrs["archive_models"] = {}
    positions = UPCOMING_POSITIONS if special_teams is not None else espn_live.SKILL_POSITIONS
    for pos in positions:
        if pos not in splits:
            continue
        train, val, _ = splits[pos]
        fitted_through = max(train["season"].max(), val["season"].max())
        frame = frames.get(pos, featurized)
        context = frame[frame["season"].gt(fitted_through)].copy()
        histories = {}
        if pos in frames:
            histories = {
                "kick_history": special_teams.kicks,
                "opponent_weekly": special_teams.opponent_weekly,
            }
        try:
            core._apply_position_models(
                train, val, context, pos, results, upcoming=True, **histories
            )
        except Exception as e:
            print(f"[upcoming_week] {pos} inference failed: {e!r}")
    return results[results["_is_upcoming"].eq(True)].copy()


# ESPN's fantasy appliedTotal is PPR (stock league ``leaguedefaults/3``); the
# three formats differ only by the reception weight — identical to
# src/config.py's SCORING_STANDARD/HALF_PPR/PPR "receptions" values — so the
# non-PPR formats derive exactly by removing the reception share.
_ESPN_RECEPTION_WEIGHT = {"ppr": 1.0, "half_ppr": 0.5, "standard": 0.0}


def _nflcom_enabled(season: int) -> bool:
    return season <= _NFLCOM_ARCHIVE_LAST_SEASON or os.environ.get(
        "FF_UPCOMING_NFLCOM", ""
    ).lower() in ("1", "true", "yes")


def _fetch_upcoming_expert_frames(
    season: int, week: int, *, nflcom_loader=None, rotowire_loader=None, espn_loader=None
):
    """Fetch only the requested week. Unverified live NFL.com coverage is opt-in."""
    kwargs = {"weeks": [week], "force_refresh": True}
    nfl = None
    if nflcom_loader is not None or _nflcom_enabled(season):
        nfl = core._load_expert(
            "nflcom", nflcom_loader or load_nflcom_with_gsis_id, [season], **kwargs
        )
    with live_source_cache(CACHE_DIR):
        rw = core._load_expert(
            "rotowire", rotowire_loader or load_sleeper_with_gsis_id, [season], **kwargs
        )
    espn = core._load_expert(
        "espn",
        espn_loader or espn_live.fetch_fantasy_projections,
        season,
        week,
        required="player_id",
    )
    return nfl, rw, espn


def _expert_digest(raw_nflcom, raw_rotowire, raw_espn) -> str:
    """Bind player assignments and raw projections, including same-total revisions."""
    parts = []
    for name, df in (("nfl", raw_nflcom), ("rw", raw_rotowire), ("espn", raw_espn)):
        if df is None or (df.empty and not df.attrs.get("archive_stats")):
            parts.append(f"{name}:none")
            continue
        content = [df.to_dict("records"), df.attrs.get("archive_stats", [])]
        parts.append(f"{name}:{content_identity(content)}")
    return "|".join(parts)


def _espn_points_for_format(raw_espn: pd.DataFrame, fmt: str) -> pd.DataFrame:
    """Convert the ESPN PPR frame to one scoring format's join frame.

    Offense uses ESPN's PPR total adjusted for reception weight. K and DST
    already use our scoring rules and have zero reception weight.
    Returns the ``_assign_expert_totals`` shape: key cols + espn_pred_total.
    """
    out = raw_espn[["player_id", "season", "week"]].copy()
    rec = pd.to_numeric(raw_espn["espn_receptions"], errors="coerce").fillna(0.0)
    ppr = pd.to_numeric(raw_espn["espn_ppr_total"], errors="coerce")
    out["espn_pred_total"] = ppr - (1.0 - _ESPN_RECEPTION_WEIGHT[fmt]) * rec
    return out


def _apply_upcoming_experts(results: pd.DataFrame, raw_nflcom, raw_rotowire, raw_espn) -> None:
    """Use the shared scorers, adding verified live kicker stats and ESPN PPR points."""
    core._apply_expert_source(results, "nflcom", raw_nflcom, compare=False)
    core._apply_expert_source(results, "rotowire", raw_rotowire, compare=False)
    for fmt in _VALID_SCORING:
        results[_pred_col("espn", fmt)] = np.nan
        if raw_rotowire is not None:
            try:
                rw = project_live_kickers(raw_rotowire, fmt)
                core._assign_expert_totals(results, "rotowire", fmt, rw, "rotowire_pred_total")
            except Exception as exc:
                print(f"[upcoming_week] RotoWire K/{fmt} projection failed: {exc!r}")
        if raw_espn is not None and not raw_espn.empty:
            try:
                esp = _espn_points_for_format(raw_espn, fmt)
                core._assign_expert_totals(results, "espn", fmt, esp, "espn_pred_total")
            except Exception as e:  # noqa: BLE001 - one source can degrade
                print(f"[upcoming_week] ESPN {fmt} projection failed: {e!r}")


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------
def _results_to_upcoming_rows(results: pd.DataFrame, scoring: str) -> list[dict]:
    """Add matchup information to the shared wire fields. No actuals are available."""
    return [
        {
            **_player_row(row, scoring),
            "opponent": _safe_str(row.get("opponent_team")),
            "is_home": _int_or_none(row.get("is_home")),
            "spread_line": _round_or_none(row.get("spread_line")),
            "total_line": _round_or_none(row.get("total_line")),
            "implied_team_total": _round_or_none(row.get("implied_team_total")),
            "actual": None,
        }
        for row in results.to_dict(orient="records")
    ]


def _build_artifact(season: int, week: int, results: pd.DataFrame, *, source_status=None) -> dict:
    errors = results.attrs.get("position_load_errors")
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "available": True,
        "season": int(season),
        "week": int(week),
        "week_label": f"Week {week} · {season}",
        "no_actuals": True,
        "positions": list(UPCOMING_POSITIONS),
        "degraded_positions": snapshot_runtime._degraded_positions(errors)
        if errors is not None
        else snapshot_runtime._degraded_positions(),
        "source_status": source_status or {},
        "scoring": {fmt: _results_to_upcoming_rows(results, scoring=fmt) for fmt in _VALID_SCORING},
    }


def _input_signature(
    season,
    week,
    slate: pd.DataFrame,
    roster: pd.DataFrame,
    depth_chart_ranks: dict[str, float] | None = None,
    game_status_map: dict[str, float] | None = None,
    practice_status_map: dict[str, float] | None = None,
    contract_features: pd.DataFrame | None = None,
    rosters_df: pd.DataFrame | None = None,
    expert_digest: str = "",
    special_teams_digest: str = "",
    schedule_digest: str = "",
    source_digest: str = "",
) -> str:
    """Stable hash of (models + slate lines + roster id-set + live depth chart +
    injury/practice statuses + contracts + weekly RES/INA out-set)."""
    try:
        model_fp = core._compute_models_fingerprint()
    except Exception:  # noqa: BLE001
        model_fp = ""
    slate_part = (
        slate.sort_values("recent_team")
        .reindex(
            columns=[
                "recent_team",
                "opponent_team",
                "is_home",
                "spread_line",
                "total_line",
                "game_id",
                "kickoff",
            ]
        )
        .to_csv(index=False)
    )
    roster_part = (
        roster.reindex(columns=["player_id", "position", "recent_team"])
        .sort_values("player_id")
        .to_csv(index=False)
    )
    depth_part = ",".join(f"{k}:{v}" for k, v in sorted((depth_chart_ranks or {}).items()))
    inj_part = ",".join(f"{k}:{v}" for k, v in sorted((game_status_map or {}).items()))
    prac_part = ",".join(f"{k}:{v}" for k, v in sorted((practice_status_map or {}).items()))
    if contract_features is not None and not contract_features.empty:
        contract_part = content_identity(contract_features)
    else:
        contract_part = ""
    if (
        rosters_df is not None
        and not rosters_df.empty
        and {"status", "player_id", "week"} <= set(rosters_df.columns)
    ):
        side = rosters_df[rosters_df["status"].isin(["RES", "INA"])]
        rosters_part = ",".join(
            sorted((side["player_id"].astype(str) + ":" + side["week"].astype(str)).unique())
        )
    else:
        rosters_part = ""
    blob = (
        f"{season}|{week}|{model_fp}|{slate_part}|{roster_part}|"
        f"{depth_part}|{inj_part}|{prac_part}|{contract_part}|{rosters_part}|{expert_digest}|"
        f"{special_teams_digest}|{schedule_digest}|{source_digest}|expert_scoring={EXPERT_SCORING_VERSION}"
    )
    forward = forward_identity()
    if forward:
        blob += f"|forward={forward}"
    return hashlib.sha256(blob.encode()).hexdigest()


# --------------------------------------------------------------------------
# Cache write + read
# --------------------------------------------------------------------------
def _write_artifact(payload: dict) -> None:
    path = artifact._artifact_path()
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    os.makedirs(snapshot_runtime._PREDICTIONS_CACHE_DIR, exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def _publication_games(scheduled, calendar):
    """Join ESPN kickoffs to the same game IDs used for grading and weather."""
    keys = ["season", "week", "home_team", "away_team"]
    games = scheduled[[*keys, "kickoff"]].merge(
        calendar[[*keys, "game_id"]], on=keys, how="left", validate="one_to_one"
    )
    if (
        games.empty
        or games.isna().any().any()
        or games.game_id.duplicated().any()
        or pd.concat([games.home_team, games.away_team]).duplicated().any()
        or any(pd.Timestamp(t).tzinfo is None for t in games.kickoff)
    ):
        raise ValueError("Cannot verify the pregame schedule and kickoff times")
    return games[["game_id", "home_team", "away_team", "kickoff"]].to_dict("records")


@pin_forward_manifest
def refresh_upcoming_week_cache() -> dict | None:
    """Detect the next week, build + infer, and write + publish the artifact.

    Each one-shot job rebuilds from its pinned release and fresh live inputs.

    An outage, unverified schedule, empty roster or missing required inputs
    preserve the last publication. Only a verified offseason may replace it
    with an unavailable forecast. A failed upload fails the job.
    """
    require_mutable_live_cache(CACHE_DIR)
    now = datetime.now(UTC)
    nfl_season = now.year - (now.month < 3)
    detected = espn_live.next_unplayed_week(max(SEASONS[-1], nfl_season))
    if detected is None:
        payload = {
            "generated_at": now.isoformat(),
            "available": False,
            "reason": "offseason",
        }
        _publish_artifact(payload)
        return payload
    season, week = detected

    slate, sched_rows = espn_live.fetch_slate(season, week)
    source_times = {"slate": datetime.now(UTC).isoformat()}
    if slate.empty or sched_rows.empty:
        # Transient source failures must not replace the last good local file.
        return {"generated_at": now.isoformat(), "available": False, "reason": "no_slate"}
    with live_source_cache(CACHE_DIR):
        schedule_context, weather_metadata = live_schedule.fetch_schedule_context(
            season, sched_rows
        )
    source_times["weather"] = datetime.now(UTC).isoformat()
    team_id_to_code = dict(zip(slate["team_id"], slate["recent_team"], strict=False))
    official_roster_verifier = OfficialRosterVerifier(season, week)
    pinned = roster_sources.for_forecast(season, week, slate, sched_rows, datetime.now(UTC))
    if pinned:
        rosters_df = pinned.weekly
        roster = pinned.active
        player_ids = pinned.ids
        roster_source = pinned.roster_source
        source_times.update(pinned.source_times)
    else:
        # One weekly reference supplies identity aliases and reserve/inactive
        # statuses to every live consumer. Failure remains explicit in coverage.
        try:
            with live_source_cache(CACHE_DIR):
                rosters_df = nfl_source.rosters_weekly([season])
        except Exception as e:  # noqa: BLE001 - network/data boundary
            print(
                f"[upcoming_week] rosters_weekly({season}) failed: {e!r}; out-set -> injuries-only"
            )
            rosters_df = None
        with live_source_cache(CACHE_DIR):
            # Weekly name/DOB recovery is safe for individual gaps. Without the
            # primary ID feed we also lose injury matches across the entire slate.
            primary_ids = espn_live.espn_to_gsis_map()
            if not primary_ids:
                raise RuntimeError("Live player ID crosswalk unavailable after retries")
            roster = espn_live.fetch_active_rosters(
                team_id_to_code,
                include_kickers=True,
                season=season,
                week=week,
                rosters_df=rosters_df,
                official_roster_verifier=official_roster_verifier,
            )
            roster_source = dict(roster.attrs.get("source_metadata", {}))
            player_ids = {**primary_ids, **roster.attrs.get("recovered_ids", {})}
        roster_source["weekly_reference_available"] = bool(
            roster_source.get("identity_reference_rows")
        )
        source_times["roster"] = datetime.now(UTC).isoformat()
    if roster.empty:
        return {"generated_at": now.isoformat(), "available": False, "reason": "no_roster"}
    missing_roster_teams = set(slate["recent_team"]) - set(roster["recent_team"])
    if missing_roster_teams:
        raise RuntimeError(
            f"Live roster is missing scheduled teams: {sorted(missing_roster_teams)}"
        )

    # Both Out exclusion and status values must use the SAME recent, complete
    # snapshot. An outage leaves the last published artifact untouched.
    if pinned:
        injury_report = pinned.injuries
    else:
        injury_report = espn_live.fetch_injury_report(
            season, week, team_id_to_code, id_map=player_ids
        )
        source_times["injuries"] = datetime.now(UTC).isoformat()
    injuries_df = injury_report.injuries

    # Don't surface projections for players ruled OUT or gameday-inactive (they
    # won't play); keep them in injuries_df / inactive_rows so role-inheritance
    # still sizes vacancies. Practice report joins also need those identities.
    practice_identity_roster = roster
    out_ids = set(injuries_df.loc[injuries_df["report_status"] == "Out", "gsis_id"])
    roster_source["injury_excluded_players"] = int(roster["player_id"].isin(out_ids).sum())
    if out_ids:
        roster = roster[~roster["player_id"].isin(out_ids)].copy()

    if pinned:
        inactives_report = pinned.inactives
    else:
        with live_source_cache(CACHE_DIR):
            # A slow roster refresh can cross the 90-minute reporting deadline.
            # Let the source observe its own clock. The build start still records
            # the age of the earliest inputs in inputs_fetched_at.
            inactives_report = official_inactives.fetch_official_inactives(
                season,
                week,
                practice_identity_roster,
                scheduled_teams=set(slate["recent_team"]),
                rosters_df=rosters_df,
                schedule_rows=sched_rows,
            )
        source_times["inactives"] = datetime.now(UTC).isoformat()
    inactive_ids = inactives_report.inactive_ids
    roster_source["gameday_inactive_excluded_players"] = int(
        roster["player_id"].isin(inactive_ids).sum()
    )
    if inactive_ids:
        roster = roster[~roster["player_id"].isin(inactive_ids)].copy()

    # Live role + health + contract signals the synthetic rows otherwise lack:
    # ESPN sets depth_chart_rank + game_status; official NFL reports set
    # practice_status; nflverse OTC sets the current-season contract_* values.
    if pinned:
        depth_chart_ranks = pinned.ranks
        observed_depth = pinned.observed_depth
        depth_metadata = pinned.depth_metadata
        # Never mix a pinned roster with later club/ESPN role observations.
        kicker_guidance = {}
    else:
        observed_depth = {}
        depth_metadata = {}
        depth_chart_ranks = espn_live.fetch_depth_chart_ranks(
            season,
            team_id_to_code,
            id_map=player_ids,
            roster=roster,
            week=week,
            rosters_df=rosters_df,
            metadata=depth_metadata,
            observed=observed_depth,
        )
        source_times["depth"] = datetime.now(UTC).isoformat()
        kicker_guidance = kicker_roles.resolve_kicker_roles(
            roster,
            season=season,
            week=week,
            team_id_to_code=team_id_to_code,
            schedule_rows=sched_rows,
        )
        if kicker_guidance:
            source_times["kicker_roles"] = datetime.now(UTC).isoformat()
    game_status_map = injury_report.statuses
    with live_source_cache(CACHE_DIR):
        practice_report = practice_reports.fetch_practice_report(
            season,
            week,
            roster,
            rosters_df=rosters_df,
            identity_roster=practice_identity_roster,
            official_roster_verifier=official_roster_verifier,
            schedule_rows=sched_rows,
        )
    practice_status_map = practice_report.values
    source_times["practice"] = datetime.now(UTC).isoformat()
    with live_source_cache(CACHE_DIR):
        contracts = live_sources.fetch_contract_result(season)
    source_times["contracts"] = datetime.now(UTC).isoformat()
    contract_features, contract_metadata = contracts.data, contracts.metadata()
    contract_metadata["coverage"].update(
        live_sources.projected_contract_coverage(contracts, roster)
    )
    # Retrieval timestamps describe freshness, not a change to input data.
    source_references = {
        name: {key: metadata.get(key) for key in ("status", "content_id", "coverage")}
        for name, metadata in (
            ("contracts", contract_metadata),
            ("inactives", inactives_report.metadata.get("source_result", {})),
            ("practice", practice_report.metadata.get("source_result", {})),
            ("weather", weather_metadata.get("source_result", {})),
        )
    }

    if kicker_guidance:
        source_references["kicker_roles"] = {
            team: {key: value for key, value in role.items() if key != "retrieved_at"}
            for team, role in kicker_guidance.items()
        }
    # Expert projections share the pinned roster identities when available.
    rotowire_loader = partial(load_live_rotowire, roster=roster)
    nflcom_loader = None
    if pinned:
        source_references["roster_release_id"] = pinned.release_id
        rotowire_loader = partial(
            rotowire_loader, player_ids_loader=lambda: pinned.tables["crosswalk"]
        )
        if _nflcom_enabled(season):
            nflcom_loader = partial(
                load_nflcom_with_gsis_id, rosters=pinned.tables["seasonal_rosters"]
            )
    # Live identity lookups are independent of the pinned historical splits.
    with live_source_cache(CACHE_DIR):
        raw_nflcom, raw_rotowire, raw_espn = _fetch_upcoming_expert_frames(
            season,
            week,
            rotowire_loader=rotowire_loader,
            nflcom_loader=nflcom_loader,
            espn_loader=partial(
                espn_live.fetch_fantasy_projections,
                id_map=player_ids,
                roster=roster,
                team_id_to_code=team_id_to_code,
            ),
        )
    source_times["experts"] = datetime.now(UTC).isoformat()

    games = _publication_games(sched_rows, schedule_context)
    splits, historical_kicks = core._prediction_splits()
    special = upcoming_special_teams.prepare_special_teams(
        season,
        week,
        roster,
        sched_rows,
        historical_kicks,
        schedule_context=schedule_context,
        weather_status=weather_metadata["by_game"],
    )

    sig = _input_signature(
        season,
        week,
        slate,
        roster,
        depth_chart_ranks,
        game_status_map,
        practice_status_map,
        contract_features,
        rosters_df=rosters_df,
        expert_digest=_expert_digest(raw_nflcom, raw_rotowire, raw_espn),
        special_teams_digest=special.digest,
        schedule_digest=hashlib.sha256(
            pd.util.hash_pandas_object(schedule_context, index=False).values.tobytes()
        ).hexdigest(),
        source_digest=content_identity(
            {"sources": source_references, "observed_depth": sorted(observed_depth.items())}
        ),
    )
    featurized = build_upcoming_week_frame(
        season,
        week,
        slate,
        roster[roster["position"].isin(espn_live.SKILL_POSITIONS)],
        injuries_df=injuries_df,
        rosters_df=rosters_df,
        depth_chart_ranks=depth_chart_ranks,
        game_status_map=game_status_map,
        practice_status_map=practice_status_map,
        contract_features=contract_features,
        schedules=schedule_context,
        inactive_rows=inactives_report.rows,
        live_redzone=special.redzone,
        **({"roster_tables": pinned.tables} if pinned else {}),
    )
    source_times["history"] = datetime.now(UTC).isoformat()
    results = run_upcoming_inference(
        featurized, roster, slate, season, week, splits=splits, special_teams=special
    )
    archive_models = results.attrs.pop("archive_models", {})
    # Require a usable prediction for every listed row in every position.
    # Individual optional models may still degrade explicitly.
    for pos in UPCOMING_POSITIONS:
        rows = results[results["position"] == pos]
        model_cols = [_pred_col(p, "ppr") for p in _MODEL_PRED_PREFIXES]
        if rows.empty or not np.isfinite(rows[model_cols].to_numpy(dtype=float)).any(axis=1).all():
            raise RuntimeError(f"{pos} upcoming inference produced missing predictions")
    # Age-at-kickoff + rookie flag for the frontend's Age/Rookies filters
    # (same best-effort semantics as the season-leaders path).
    results = roster_meta.attach_age_and_rookie(
        results, rosters=rosters_df, schedules=schedule_context, live_roster=roster
    )
    # Expert columns for the homepage (best-effort; nulls when a feed is down).
    _apply_upcoming_experts(results, raw_nflcom, raw_rotowire, raw_espn)
    payload = _build_artifact(season, week, results, source_status=special.source_status)
    payload["games"] = games
    kicker_counts = roster.loc[roster.position.eq("K"), "recent_team"].value_counts()
    payload["source_status"]["multiple_kicker_teams"] = sorted(
        kicker_counts[kicker_counts > 1].index
    )
    payload["sources"] = {
        "roster": {
            "provider": "ESPN",
            "status": "available",
            **roster_source,
            "covered_teams": sorted(set(roster["recent_team"])),
            "player_rows": len(roster),
        },
        "injuries": injury_report.metadata,
        "depth": depth_metadata,
        "kicker_roles": kicker_guidance,
        "inactives": inactives_report.metadata,
        "practice": practice_report.metadata,
        "weather": weather_metadata,
        "contracts": contract_metadata,
        "history": featurized.attrs.get("live_history_sources", {}),
        "player_metadata": {
            "missing_players": int(
                (
                    results["position"].ne("DST") & results[["age", "is_rookie"]].isna().any(axis=1)
                ).sum()
            ),
        },
        "experts": expert_coverage(
            results,
            nflcom_enabled=_nflcom_enabled(season),
            archive_through=_NFLCOM_ARCHIVE_LAST_SEASON,
        ),
    }
    if pinned:
        payload["roster_release_id"] = pinned.release_id
    payload["inputs_fetched_at"] = pinned.as_of if pinned else now.isoformat()
    payload["code_revision"] = os.environ.get("GITHUB_SHA")
    payload["data_release"] = os.environ.get("FF_DATA_RELEASE")
    payload["model_bundle_ids"] = results.attrs.get("model_bundle_ids", {})
    payload["input_signature"] = sig
    payload["data_quality"] = upcoming_status.data_quality(payload["sources"])
    evidence = forecast_evidence.capture(
        payload,
        results,
        slate=slate,
        roster=practice_identity_roster,
        live_depth=observed_depth,
        history=featurized,
        special=special,
        experts={"rotowire": raw_rotowire, "espn": raw_espn, "nflcom": raw_nflcom},
        model_metadata=archive_models,
        source_times=source_times,
    )
    _publish_artifact(payload, evidence=evidence)
    print(f"[upcoming_week] refreshed {season} W{week}: {len(results)} players")
    return payload


def _publish_artifact(payload: dict, *, evidence=None) -> None:
    """A configured publisher must fail if the fresh local artifact never reaches S3."""
    if evidence is not None:
        forecast_archive.verify_pair(evidence, payload)
    _write_artifact(payload)
    if not upload_artifact_to_s3() and os.environ.get(artifact._ENV_BUCKET, "").strip():
        raise RuntimeError("[upcoming_week] artifact built but the S3 upload failed")
    if evidence is not None:
        bucket = os.environ.get(artifact._ENV_BUCKET, "").strip()
        directory = Path(artifact._artifact_path()).parent
        if not bucket and os.environ.get("FF_STAGE_FORECAST_EVIDENCE") == "1":
            # The maintenance worker has no publisher permissions. Its control
            # stage binds the final payload and timestamps the successful CAS.
            (directory / forecast_archive.STAGE_FILE).write_text(
                json.dumps(evidence, allow_nan=False)
            )
        else:
            forecast_archive.archive_publication(
                evidence,
                bucket=bucket,
                prefix=os.environ.get(artifact._ENV_PREFIX, "models"),
                directory=directory,
            )


def upload_artifact_to_s3() -> bool:
    """Upload the local artifact to S3 (the CI builder). Best-effort; ``False`` on
    unset bucket / missing file / any S3 error (never raises)."""
    bucket = os.environ.get(artifact._ENV_BUCKET, "").strip()
    path = artifact._artifact_path()
    if not bucket or not os.path.isfile(path):
        return False
    return upcoming_artifact.upload(path, bucket, artifact._s3_artifact_key())


def main() -> None:
    """CLI entry for the scheduled CI builder: build the upcoming-week artifact
    from the live ESPN slate + the models/data on disk, write it, and upload to
    S3. Run by .github/workflows/refresh-upcoming-week.yml.

    Require a fresh publication, including a verified offseason marker.
    Unreachable scoreboards and anomalous empty slates fail the job.
    """
    artifact = refresh_upcoming_week_cache()
    if artifact is None:
        raise SystemExit("[upcoming_week] FATAL: builder produced no artifact")
    if artifact.get("available") is False:
        reason = artifact.get("reason", "unknown")
        if reason == "offseason":
            print("[upcoming_week] verified offseason; unavailable artifact published")
            return
        raise SystemExit(
            f"[upcoming_week] FATAL: artifact unavailable (reason={reason}); nothing uploaded"
        )


def _merge_live_team_stats(team_stats: pd.DataFrame) -> None:
    require_mutable_live_cache(CACHE_DIR)
    existing = load_team_week_stats(list(SEASONS), cache_dir=CACHE_DIR)
    combined = pd.concat([existing, team_stats], ignore_index=True).drop_duplicates(
        ["season", "week", "team"], keep="last"
    )
    atomic_write_parquet(
        combined, os.path.join(CACHE_DIR, f"team_stats_{SEASONS[0]}_{SEASONS[-1]}.parquet")
    )


def _availability_rosters(
    season: int,
    week: int,
    roster: pd.DataFrame,
    rosters_df: pd.DataFrame | None,
    inactive_rows: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Use the live active population for the slate and weekly statuses for absences.

    ESPN's verified active roster includes players who may never take a snap. Its
    current-week ACT population replaces the archived feed's possibly stale ACT rows;
    known RES/INA statuses (including official 90-minute gameday inactives) exclude
    players in the shared feature builder. These context rows never enter the
    statistics/history frame.
    """
    columns = ["player_id", "position", "team", "season", "week", "status"]
    live = roster.rename(columns={"recent_team": "team"})[["player_id", "position", "team"]].copy()
    live["season"], live["week"], live["status"] = season, week, "ACT"
    live["status_description_abbr"] = "A01"
    live["game_type"] = "REG"
    if rosters_df is None or rosters_df.empty:
        combined = live
    elif not set(columns) <= set(rosters_df):
        print("[upcoming_week] weekly roster schema unavailable; using live active population")
        combined = live
    else:
        weekly = rosters_df.copy()
        weekly["status"] = weekly_roster_status(weekly)
        weekly["team"] = weekly["team"].replace(_OUT_SET_TEAM_NORMALIZATION)
        replaced = (
            weekly["season"].eq(season)
            & weekly["week"].eq(week)
            & weekly["team"].isin(live["team"])
            & weekly["status"].eq("ACT")
        )
        combined = pd.concat([weekly.loc[~replaced], live], ignore_index=True)
    if inactive_rows is not None and not inactive_rows.empty:
        inact = (
            inactive_rows[["player_id", "position", "team", "season", "week"]]
            .drop_duplicates(["player_id", "season", "week"])
            .copy()
        )
        inact["team"] = inact["team"].replace(_OUT_SET_TEAM_NORMALIZATION)
        inact["status"] = "INA"
        inact["status_description_abbr"] = "I01"
        inact["game_type"] = "REG"
        overridden = (
            combined["season"].eq(season)
            & combined["week"].eq(week)
            & combined["player_id"].isin(inact["player_id"])
        )
        combined = pd.concat([combined.loc[~overridden], inact], ignore_index=True)
    return combined


def cli() -> None:
    """Bootstrap the isolated cache before the child imports feature consumers."""
    if os.environ.get(HISTORICAL_CACHE_ENV):
        require_mutable_live_cache(CACHE_DIR)
        main()
    else:
        raise SystemExit(
            run_in_live_overlay(CACHE_DIR, [sys.executable, "-m", "src.prediction.upcoming"])
        )


if __name__ == "__main__":
    cli()
