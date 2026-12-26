"""Live upcoming-week predictions: frame builder, inference, cache, and poller.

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

import contextlib
import hashlib
import json
import os
import sys
import tempfile
import threading
from datetime import UTC, datetime
from functools import partial

import numpy as np
import pandas as pd

import src.data.roster_meta as roster_meta
from src.artifacts import snapshot_state as app_pkg
from src.artifacts import upcoming_transfer as upcoming_artifact
from src.config import CACHE_DIR, SEASONS
from src.contracts import upcoming_status
from src.contracts.serialization import (
    _MODEL_PRED_PREFIXES,
    _bool_or_none,
    _int_or_none,
    _pred_col,
    _round_or_none,
    _safe_num,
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
from src.data.release import live_source_cache
from src.data.source_result import SourceResult, content_identity
from src.features.engineer import _OUT_SET_TEAM_NORMALIZATION, build_features
from src.features.roster_availability import weekly_roster_status
from src.prediction import historical as core
from src.prediction import upcoming_special_teams
from src.shared import weather_features

UPCOMING_POSITIONS = (*espn_live.SKILL_POSITIONS, "K", "DST")
_VALID_SCORING = ("ppr", "half_ppr", "standard")

_ARTIFACT_NAME = "upcoming_week.json"
_ESPN_HEADSHOT = "https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"

# The artifact is built OUT of serving (a scheduled CI job — see
# .github/workflows/refresh-upcoming-week.yml) and uploaded to S3; the serving
# container only DOWNLOADS + serves it. Running the full data+feature build in
# the 2-worker serving task OOM'd it (PBP rebuild + 2025-PBP download), so the
# build never runs here. This is the ADR-0018 CI-artifact path.
_ENV_BUCKET = "FF_MODEL_S3_BUCKET"
_ENV_PREFIX = "FF_MODEL_S3_PREFIX"
# How often the serving container re-pulls the artifact from S3 (a cheap GET);
# 0 disables. Conditional reads avoid downloading an unchanged artifact.
_DOWNLOAD_INTERVAL_S = int(os.environ.get("FF_UPCOMING_SYNC_INTERVAL_S", "60"))
# This is source coverage, separate from the fixed training/evaluation years.
_NFLCOM_ARCHIVE_LAST_SEASON = 2025

# Per-player, slowly-changing attributes that load_raw_data merges per game but
# the synthetic upcoming rows lack (no current-week merge exists yet). They're
# pass-through model features (build_features doesn't derive anything from them),
# so we carry each player's most-recent value forward onto the upcoming week.
# Left NaN they fill to a constant downstream, which makes the attention models
# blind to depth — most visibly the QB head, which then can't separate starters
# from backups and roughly doubles every projection (verified 2026 W1).
_CARRYFORWARD_ATTRS = (
    "depth_chart_rank",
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

# Memoized history (the build_features INPUT frame). nflverse history is stable,
# so build it once per process and reuse across polls.
_history_lock = threading.Lock()
_history_cache: pd.DataFrame | None = None
_history_seasons: tuple[int, ...] | None = None

# Last-built input signature → skip the heavy rebuild when nothing changed.
_state_lock = threading.Lock()
_last_signature: str | None = None


def _artifact_path() -> str:
    return os.path.join(core._PREDICTIONS_CACHE_DIR, _ARTIFACT_NAME)


def _schedules_path() -> str:
    return os.path.join(CACHE_DIR, f"schedules_{SEASONS[0]}_{SEASONS[-1]}.parquet")


# --------------------------------------------------------------------------
# History (build_features input) — memoized
# --------------------------------------------------------------------------
def _load_history(season: int, week: int, schedules: pd.DataFrame) -> pd.DataFrame:
    """Load archived history plus fresh, completed games in the live season.

    Evaluation seasons stay fixed. The CI builder is a fresh process each
    invocation; an isolated cache also prevents a schema-valid, stale current
    season parquet from being reused. Team box scores must advance with player
    stats because serving reconstructs attention tokens from both sources.
    """
    global _history_cache, _history_seasons
    require_mutable_live_cache(CACHE_DIR)
    historical_root = historical_cache_dir(CACHE_DIR)
    archived = tuple(range(SEASONS[0], season))
    with _history_lock:
        if _history_cache is None or _history_seasons != archived:
            # Releases are sealed under the full configured range. Reading a
            # subset filename would miss that cache and silently refetch it.
            snapshot = preprocess(load_raw_data(list(SEASONS), cache_dir=historical_root))
            archived_history = snapshot[snapshot["season"].isin(archived)].copy()
            extra = list(range(SEASONS[-1] + 1, season))
            if extra:
                with (
                    tempfile.TemporaryDirectory(prefix="ff-live-archive-") as extra_cache,
                    live_source_cache(extra_cache),
                ):
                    intervening = preprocess(load_raw_data(extra, cache_dir=extra_cache))
                    extra_teams = load_team_week_stats(extra, cache_dir=extra_cache)
                    if set(extra) - set(intervening["season"]) or set(extra) - set(
                        extra_teams["season"]
                    ):
                        raise RuntimeError(
                            "Archived stats are not available for every history season"
                        )
                    extra_schedules = pd.read_parquet(
                        os.path.join(extra_cache, f"schedules_{extra[0]}_{extra[-1]}.parquet")
                    )
                    _augment_schedules_cache(extra_schedules)
                    _merge_live_team_stats(extra_teams)
                archived_history = pd.concat([archived_history, intervening], ignore_index=True)
            _history_cache = archived_history
            _history_seasons = archived
        history = _history_cache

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
                for name in ("snap_counts", "ff_opportunity", "qbr")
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
            current = preprocess(load_raw_data(list(SEASONS), cache_dir=historical_root))
            team_stats = load_team_week_stats(list(SEASONS), cache_dir=historical_root)
            opportunity_path = os.path.join(
                historical_root, f"ff_opportunity_{SEASONS[0]}_{SEASONS[-1]}.parquet"
            )
            qbr_recovery = {}
            snap_counts_recovery = {}
        else:
            with live_source_cache(fresh_cache):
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
            # Resolve the live identity bridge independently of pinned providers.
            with live_source_cache(fresh_cache):
                current, snap_counts_recovery = live_snap_counts.recover_snap_counts(
                    current, schedules, season
                )
            current, qbr_recovery = live_qbr.recover_qbr(current, schedules, season)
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
    """Merge the upcoming season's schedule rows into the on-disk schedules
    parquet so ``build_features`` computes ``implied_team_total`` for the new
    week.

    ``engineer.build_features`` reads ``schedules_{lo}_{hi}.parquet`` directly
    (and ``weather_features._load_schedules`` caches it), keyed on the
    ``SEASONS`` range — the upcoming season is absent, so the implied total (the
    top Week-1 feature) would silently NaN→0. We splice the ESPN-derived rows in
    (dedupe on ``game_id``), atomically, and reset the module cache. Idempotent;
    the new-season rows are inert for historical features (keyed by season/week).
    No ``src/shared`` edit, so no retrain is triggered.
    """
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
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        combined.to_parquet(tmp)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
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
    history = _load_history(season, week - 1, schedules).copy()
    # A cold history load creates the base schedule cache. Augment afterwards
    # so the first uncached build receives the live calendar too.
    _augment_schedules_cache(schedules)
    history = history[
        history["season"].lt(season) | (history["season"].eq(season) & history["week"].lt(week))
    ]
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

    Precedence per column: **live signal → carry-forward → default**.
    ``depth_chart_rank`` (live ESPN depth chart) and ``contract_*`` (live nflverse
    OTC derive) win over the carried value. ESPN sets current game status;
    official NFL reports / nflverse set practice status only for covered
    players. Unknown practice reports are marked for fitted-mean imputation
    in core. The remaining ``_CARRYFORWARD_ATTRS`` carry forward.
    """
    # --- live signals that should beat the (possibly stale) carry-forward ---
    if depth_chart_ranks and "depth_chart_rank" in slice_df.columns:
        live = slice_df["player_id"].map(depth_chart_ranks)
        slice_df["depth_chart_rank"] = live.where(live.notna(), slice_df["depth_chart_rank"])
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
    special_teams: upcoming_special_teams.SpecialTeamsFrames | None = None,
):
    """Run the four skill-position models over the season-to-date frame.

    ``featurized`` carries the current season's completed weeks alongside the
    synthetic week-W rows (see ``build_upcoming_week_frame``); the whole frame
    goes through ``_apply_position_models`` so the per-position lookback
    rebuild sees real history (#1411), and only the (season, week) rows are
    returned for serialization. Builds a SEPARATE results frame (never touches
    the prod 2025 ``_cache["results"]``), indexed to ``featurized`` so
    ``_apply_position_models`` writes land on the right rows. Returns the results
    frame with per-format prediction columns + display/matchup fields, plus
    ``actual_*`` left null (no games played yet).
    """
    core._ensure_base_data()
    special_frames = {}
    if special_teams is not None:
        # Keep the input schemas separate. K's presence-based merge sentinels
        # must not appear as all-NaN columns in DST or skill-position frames.
        featurized = featurized.reset_index(drop=True)
        offset = len(featurized)
        for pos, frame in (("K", special_teams.kicker), ("DST", special_teams.defense)):
            frame = frame.copy()
            frame.index = range(offset, offset + len(frame))
            offset += len(frame)
            frame["_is_upcoming"] = frame["season"].eq(season) & frame["week"].eq(week)
            special_frames[pos] = frame

    keep = [
        c
        for c in (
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
        )
        if c in featurized.columns
    ]
    results = pd.concat(
        [
            featurized[keep],
            *[
                frame.reindex(
                    columns=list(
                        dict.fromkeys(
                            [*keep, "player_display_name", "headshot_url", "_is_upcoming"]
                        )
                    )
                )
                for frame in special_frames.values()
            ],
        ],
    ).copy()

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
        .fillna(results.get("player_display_name", results["player_id"]))
    )
    results["headshot_url"] = (
        results["player_id"]
        .map(head_map)
        .fillna(results.get("headshot_url", pd.Series("", index=results.index)))
        .fillna("")
    )
    results["spread_line"] = results["recent_team"].map(spread_map)
    results["total_line"] = results["recent_team"].map(total_map)

    # Pre-init prediction columns to NaN (mirror core._load_base_data_locked) so
    # a position whose models fail to load renders "--".
    for fmt in _VALID_SCORING:
        for prefix in _MODEL_PRED_PREFIXES:
            results[_pred_col(prefix, fmt)] = np.nan
    for prefix in _MODEL_PRED_PREFIXES:
        results[f"{prefix}_pred"] = np.nan

    splits = app_pkg._cache.get("splits", {})
    positions = UPCOMING_POSITIONS if special_teams is not None else espn_live.SKILL_POSITIONS
    for pos in positions:
        if pos not in splits:
            continue
        train, val, _ = splits[pos]
        fitted_through = max(train["season"].max(), val["season"].max())
        position_frame = special_frames.get(pos, featurized)
        context = position_frame[position_frame["season"].gt(fitted_through)].copy()
        try:
            if pos in ("K", "DST"):
                core._apply_position_models(
                    train,
                    val,
                    context,
                    pos,
                    results,
                    kick_history=special_teams.kicks,
                    opponent_weekly=special_teams.opponent_weekly,
                )
            else:
                core._apply_position_models(train, val, context, pos, results)
        except Exception as e:  # noqa: BLE001 - one position's failure must not sink the rest
            print(f"[upcoming_week] {pos} inference failed: {e!r}")
    # The season-to-date context rows exist only to give the per-position
    # lookback rebuild real history; only week W is served.
    return results[results["_is_upcoming"].eq(True)].copy()


# --------------------------------------------------------------------------
# Expert projections for the upcoming slate (NFL.com + RotoWire + ESPN)
# --------------------------------------------------------------------------
_UPCOMING_EXPERTS = ("nflcom", "rotowire", "espn")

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
    """Best-effort raw expert projection frames for one (season, week).

    Runs only in the CI artifact builder (serving just downloads the artifact).
    NFL.com's archive publishes the current week's CSVs pre-game but not
    guaranteed; Sleeper serves the upcoming week live; ESPN's fantasy API
    serves weekly point projections year-round. Any source failing (or empty)
    degrades to None → its expert column stays null → the frontend renders
    "--" and hides that column (per-source gating).
    """
    allow_nflcom = nflcom_loader is not None or _nflcom_enabled(season)
    if nflcom_loader is None:
        nflcom_loader = load_nflcom_with_gsis_id
    if rotowire_loader is None:
        rotowire_loader = load_sleeper_with_gsis_id
    if espn_loader is None:
        espn_loader = espn_live.fetch_fantasy_projections
    raw_nflcom = None
    try:
        if allow_nflcom:
            raw_nflcom = nflcom_loader([season], weeks=[week], force_refresh=True)
    except Exception as e:  # noqa: BLE001 - expert data is optional
        print(f"[upcoming_week] NFL.com projections unavailable: {e!r}")
    if raw_nflcom is not None and (raw_nflcom.empty or "position" not in raw_nflcom.columns):
        raw_nflcom = None
    raw_rotowire = None
    try:
        raw_rotowire = rotowire_loader([season], weeks=[week], force_refresh=True)
    except Exception as e:  # noqa: BLE001 - expert data is optional
        print(f"[upcoming_week] RotoWire projections unavailable: {e!r}")
    if raw_rotowire is not None and (raw_rotowire.empty or "position" not in raw_rotowire.columns):
        raw_rotowire = None
    raw_espn = None
    try:
        raw_espn = espn_loader(season, week)
    except Exception as e:  # noqa: BLE001 - expert data is optional
        print(f"[upcoming_week] ESPN projections unavailable: {e!r}")
    if raw_espn is not None and (raw_espn.empty or "player_id" not in raw_espn.columns):
        raw_espn = None
    return raw_nflcom, raw_rotowire, raw_espn


def _expert_digest(raw_nflcom, raw_rotowire, raw_espn) -> str:
    """Compact change-detection digest of the expert frames for _input_signature.

    Row count + numeric-content sum per source: cheap, order-invariant, and
    moves whenever a projection value or the covered player set changes.
    """
    parts = []
    for name, df in (("nfl", raw_nflcom), ("rw", raw_rotowire), ("espn", raw_espn)):
        if df is None or df.empty:
            parts.append(f"{name}:none")
            continue
        num = df.select_dtypes("number")
        total = round(float(num.fillna(0).to_numpy().sum()), 2) if not num.empty else 0.0
        parts.append(f"{name}:{len(df)}:{total}")
    return "|".join(parts)


def _espn_points_for_format(raw_espn: pd.DataFrame, fmt: str) -> pd.DataFrame:
    """Convert the ESPN PPR frame to one scoring format's join frame.

    ``espn_ppr_total`` is ESPN's own PPR appliedTotal; subtracting the non-PPR
    share of projected receptions lands the other formats exactly (verified
    against ESPN's standard stock league — see espn_live._STAT_ID_RECEPTIONS).
    Returns the ``_assign_expert_totals`` shape: key cols + espn_pred_total.
    """
    out = raw_espn[["player_id", "season", "week"]].copy()
    rec = pd.to_numeric(raw_espn["espn_receptions"], errors="coerce").fillna(0.0)
    ppr = pd.to_numeric(raw_espn["espn_ppr_total"], errors="coerce")
    out["espn_pred_total"] = ppr - (1.0 - _ESPN_RECEPTION_WEIGHT[fmt]) * rec
    return out


def _apply_upcoming_experts(results: pd.DataFrame, raw_nflcom, raw_rotowire, raw_espn) -> None:
    """Project + join the expert frames onto the upcoming results in place.

    Mirrors core._apply_expert_predictions (same projector + key-join helpers)
    scoped to the upcoming positions; per-source/position failures degrade to
    null columns, never break the artifact build. ESPN needs no per-position
    pass: its frame is already fantasy points keyed by player/season/week.
    """
    for source in _UPCOMING_EXPERTS:
        for fmt in _VALID_SCORING:
            results[_pred_col(source, fmt)] = np.nan
    for fmt in _VALID_SCORING:
        for pos in UPCOMING_POSITIONS:
            if raw_nflcom is not None:
                try:
                    nfl = core.project_nflcom_to_fantasy(raw_nflcom, pos, fmt)
                    core._assign_expert_totals(results, "nflcom", fmt, nfl, "nflcom_pred_total")
                except Exception as e:  # noqa: BLE001 - one source/position can degrade
                    print(f"[upcoming_week] NFL.com {pos}/{fmt} projection failed: {e!r}")
            if raw_rotowire is not None:
                try:
                    rw = core._project_rotowire_to_fantasy(raw_rotowire, pos, fmt)
                    core._assign_expert_totals(results, "rotowire", fmt, rw, "rotowire_pred_total")
                except Exception as e:  # noqa: BLE001 - one source/position can degrade
                    print(f"[upcoming_week] RotoWire {pos}/{fmt} projection failed: {e!r}")
        if raw_espn is not None:
            try:
                esp = _espn_points_for_format(raw_espn, fmt)
                core._assign_expert_totals(results, "espn", fmt, esp, "espn_pred_total")
            except Exception as e:  # noqa: BLE001 - one source can degrade
                print(f"[upcoming_week] ESPN {fmt} projection failed: {e!r}")


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------
def _results_to_upcoming_rows(results: pd.DataFrame, scoring: str) -> list[dict]:
    """Serialize the results frame into homepage rows for one scoring format.

    Mirrors ``serialization._records_to_player_rows`` (so the frontend can reuse
    its renderer + player modal) but adds matchup/Vegas fields and forces
    ``actual: null`` (no games played yet).
    """
    pred_keys = {prefix: _pred_col(prefix, scoring) for prefix in _MODEL_PRED_PREFIXES}
    rows: list[dict] = []
    for r in results.to_dict(orient="records"):
        spread = r.get("spread_line")
        total = r.get("total_line")
        rows.append(
            {
                "player_id": _safe_str(r.get("player_id")),
                "name": _safe_str(r.get("player_display_name")),
                "position": _safe_str(r.get("position")),
                "team": _safe_str(r.get("recent_team")),
                "opponent": _safe_str(r.get("opponent_team")),
                "is_home": int(r["is_home"]) if pd.notna(r.get("is_home")) else None,
                "spread_line": _round_or_none(spread),
                "total_line": _round_or_none(total),
                "implied_team_total": _round_or_none(r.get("implied_team_total")),
                "actual": None,
                "ridge_pred": _safe_num(r.get(pred_keys["ridge"])),
                "nn_pred": _safe_num(r.get(pred_keys["nn"])),
                "attn_nn_pred": _safe_num(r.get(pred_keys["attn_nn"])),
                "lgbm_pred": _safe_num(r.get(pred_keys["lgbm"])),
                "nflcom_pred": _safe_num(r.get(_pred_col("nflcom", scoring))),
                "rotowire_pred": _safe_num(r.get(_pred_col("rotowire", scoring))),
                "espn_pred": _safe_num(r.get(_pred_col("espn", scoring))),
                "headshot": _safe_str(r.get("headshot_url", "")),
                "age": _int_or_none(r.get("age")),
                "is_rookie": _bool_or_none(r.get("is_rookie")),
            }
        )
    return rows


def _build_artifact(season: int, week: int, results: pd.DataFrame, *, source_status=None) -> dict:
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "available": True,
        "season": int(season),
        "week": int(week),
        "week_label": f"Week {week} · {season}",
        "no_actuals": True,
        "positions": list(UPCOMING_POSITIONS),
        "degraded_positions": core._degraded_positions(),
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
    injury/practice statuses + contracts + weekly RES/INA out-set) — recompute
    only on a real change (model swap, line/roster move, depth-chart shuffle,
    injury/practice update, contract change, reserve/inactive move)."""
    try:
        model_fp = core._compute_models_fingerprint()
    except Exception:  # noqa: BLE001
        model_fp = ""
    slate_part = slate.sort_values("recent_team")[
        ["recent_team", "opponent_team", "is_home", "spread_line", "total_line"]
    ].to_csv(index=False)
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
    return hashlib.sha256(blob.encode()).hexdigest()


# --------------------------------------------------------------------------
# Cache write + read
# --------------------------------------------------------------------------
def _write_artifact(payload: dict) -> None:
    path = _artifact_path()
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    os.makedirs(core._PREDICTIONS_CACHE_DIR, exist_ok=True)
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def _write_unavailable(reason: str) -> None:
    _write_artifact(
        {"generated_at": datetime.now(UTC).isoformat(), "available": False, "reason": reason}
    )


def read_cached_artifact() -> dict | None:
    """Return the on-disk artifact, or ``None`` if absent/unreadable."""
    path = _artifact_path()
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return None


def refresh_upcoming_week_cache(force: bool = False) -> dict | None:
    """Detect the next week, build + infer, and write + publish the artifact.

    Change-gated on ``_input_signature`` (models + lines + roster) unless
    ``force``. Returns the artifact dict (or the unavailable/None result).

    Fails loudly instead of degrading in two builder-fatal cases: it propagates
    :class:`espn_live.EspnUnreachableError` from week detection (an ESPN outage
    must not be recorded as "offseason" — the 2026-08 silent-stale incident;
    raised before any write, so the last-good local artifact stays untouched),
    and ``_publish_artifact`` raises when a configured S3 upload fails (the
    fresh artifact is on disk but S3 — what serving reads — is still stale).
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
        _publish_artifact(payload, "offseason")
        return payload
    season, week = detected

    slate, sched_rows = espn_live.fetch_slate(season, week)
    if slate.empty:
        _write_unavailable("no_slate")
        return read_cached_artifact()
    with live_source_cache(CACHE_DIR):
        schedule_context, weather_metadata = live_schedule.fetch_schedule_context(
            season, sched_rows
        )
    team_id_to_code = dict(zip(slate["team_id"], slate["recent_team"], strict=False))
    official_roster_verifier = OfficialRosterVerifier(season, week)
    # One weekly reference supplies identity aliases and reserve/inactive
    # statuses to every live consumer. Failure remains explicit in coverage.
    try:
        with live_source_cache(CACHE_DIR):
            rosters_df = nfl_source.rosters_weekly([season])
    except Exception as e:  # noqa: BLE001 - network/data boundary
        print(f"[upcoming_week] rosters_weekly({season}) failed: {e!r}; out-set -> injuries-only")
        rosters_df = None
    with live_source_cache(CACHE_DIR):
        roster = espn_live.fetch_active_rosters(
            team_id_to_code,
            include_kickers=True,
            season=season,
            week=week,
            rosters_df=rosters_df,
            official_roster_verifier=official_roster_verifier,
        )
        roster_source = dict(roster.attrs.get("source_metadata", {}))
        player_ids = {**espn_live.espn_to_gsis_map(), **roster.attrs.get("recovered_ids", {})}
    roster_source["weekly_reference_available"] = bool(roster_source.get("identity_reference_rows"))
    if roster.empty:
        _write_unavailable("no_roster")
        return read_cached_artifact()
    missing_roster_teams = set(slate["recent_team"]) - set(roster["recent_team"])
    if missing_roster_teams:
        raise RuntimeError(
            f"Live roster is missing scheduled teams: {sorted(missing_roster_teams)}"
        )

    # Both Out exclusion and status values must use the SAME recent, complete
    # snapshot. An outage leaves the last published artifact untouched.
    injury_report = espn_live.fetch_injury_report(season, week, team_id_to_code, id_map=player_ids)
    injuries_df = injury_report.injuries

    # Don't surface projections for players ruled OUT or gameday-inactive (they
    # won't play); keep them in injuries_df / inactive_rows so role-inheritance
    # still sizes vacancies. Practice report joins also need those identities.
    practice_identity_roster = roster
    out_ids = set(injuries_df.loc[injuries_df["report_status"] == "Out", "gsis_id"])
    roster_source["injury_excluded_players"] = int(roster["player_id"].isin(out_ids).sum())
    if out_ids:
        roster = roster[~roster["player_id"].isin(out_ids)].copy()

    with live_source_cache(CACHE_DIR):
        inactives_report = official_inactives.fetch_official_inactives(
            season,
            week,
            practice_identity_roster,
            scheduled_teams=set(slate["recent_team"]),
            rosters_df=rosters_df,
            schedule_rows=sched_rows,
            now=now,
        )
    inactive_ids = inactives_report.inactive_ids
    roster_source["gameday_inactive_excluded_players"] = int(
        roster["player_id"].isin(inactive_ids).sum()
    )
    if inactive_ids:
        roster = roster[~roster["player_id"].isin(inactive_ids)].copy()

    # Live role + health + contract signals the synthetic rows otherwise lack:
    # ESPN sets depth_chart_rank + game_status; official NFL reports set
    # practice_status; nflverse OTC sets the current-season contract_* values.
    depth_chart_ranks = espn_live.fetch_depth_chart_ranks(
        season, team_id_to_code, id_map=player_ids
    )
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
    with live_source_cache(CACHE_DIR):
        contract_features = live_sources.fetch_contract_features(season)
    contract_metadata = (
        contract_features.attrs.get("source_result")
        or SourceResult.capture(
            contract_features,
            provider="nflverse OTC contracts",
            effective_period={"season": season},
            value_kind="derived",
        ).metadata()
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

    # Expert projections for the slate (NFL.com + RotoWire + ESPN), fetched up front so
    # a projection update alone re-triggers the rebuild via the signature.
    raw_nflcom, raw_rotowire, raw_espn = _fetch_upcoming_expert_frames(
        season, week, espn_loader=partial(espn_live.fetch_fantasy_projections, id_map=player_ids)
    )

    core._ensure_base_data()
    special = upcoming_special_teams.prepare_special_teams(
        season,
        week,
        roster,
        sched_rows,
        app_pkg._cache["k_kicks_df"],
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
        source_digest=content_identity(source_references),
    )
    with _state_lock:
        if not force and sig == _last_signature and read_cached_artifact() is not None:
            return read_cached_artifact()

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
    )
    results = run_upcoming_inference(featurized, roster, slate, season, week, special_teams=special)
    # Require a usable prediction for every listed row in every position.
    # Individual optional models may still degrade explicitly.
    for pos in UPCOMING_POSITIONS:
        rows = results[results["position"] == pos]
        model_cols = [_pred_col(p, "ppr") for p in ("ridge", "nn", "attn_nn", "lgbm")]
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
    payload["sources"] = {
        "roster": {
            "provider": "ESPN",
            "status": "available",
            **roster_source,
            "covered_teams": sorted(set(roster["recent_team"])),
            "player_rows": len(roster),
        },
        "injuries": injury_report.metadata,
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
        "experts": {
            "nflcom": {
                "status": "available"
                if raw_nflcom is not None
                else "unavailable"
                if _nflcom_enabled(season)
                else "historical_only",
                "verified_archive_through_season": _NFLCOM_ARCHIVE_LAST_SEASON,
            },
            "rotowire": {"status": "available" if raw_rotowire is not None else "unavailable"},
            "espn": {"status": "available" if raw_espn is not None else "unavailable"},
        },
    }
    payload["inputs_fetched_at"] = now.isoformat()
    payload["code_revision"] = os.environ.get("GITHUB_SHA")
    payload["input_signature"] = sig
    payload["data_quality"] = upcoming_status.data_quality(payload["sources"])
    _publish_artifact(payload, sig)
    print(f"[upcoming_week] refreshed {season} W{week}: {len(results)} players")
    return payload


def _publish_artifact(payload: dict, sig: str) -> None:
    """Write the artifact locally, publish it to S3, then commit ``sig``.

    When a bucket IS configured (the CI builder), a failed upload raises: the
    builder's one job is a fresh artifact ON S3, and a green exit with a stale
    S3 object is exactly the silent failure mode of the 2026-08 incident.
    ``_last_signature`` is committed only after a successful publish so the
    next run rebuilds + re-uploads instead of signature-skipping. No bucket
    (local/dev/tests) keeps the old best-effort behavior.
    """
    global _last_signature
    _write_artifact(payload)
    if not upload_artifact_to_s3() and os.environ.get(_ENV_BUCKET, "").strip():
        raise RuntimeError(
            "[upcoming_week] artifact built but the S3 upload failed; "
            "left _last_signature uncommitted so the next run re-publishes"
        )
    with _state_lock:
        _last_signature = sig


# --------------------------------------------------------------------------
# S3 transfer (CI builds + uploads; serving downloads)
# --------------------------------------------------------------------------
def _s3_artifact_key() -> str:
    prefix = os.environ.get(_ENV_PREFIX, "models").strip("/")
    return f"{prefix}/predictions_cache/{_ARTIFACT_NAME}"


def upload_artifact_to_s3() -> bool:
    """Upload the local artifact to S3 (the CI builder). Best-effort; ``False`` on
    unset bucket / missing file / any S3 error (never raises)."""
    bucket = os.environ.get(_ENV_BUCKET, "").strip()
    path = _artifact_path()
    if not bucket or not os.path.isfile(path):
        return False
    return upcoming_artifact.upload(path, bucket, _s3_artifact_key())


def sync_artifact_from_s3() -> bool:
    """Download the CI-built artifact from S3 into data/serving_cache (serving).
    Validate before replacement, retaining last-good data on errors. Cold starts
    can recover a valid prior S3 version. Unchanged/failed syncs return False."""
    bucket = os.environ.get(_ENV_BUCKET, "").strip()
    if not bucket:
        return False
    return upcoming_artifact.sync(_artifact_path(), bucket, _s3_artifact_key())


# --------------------------------------------------------------------------
# Serving-side download poller (lightweight — no build, just an S3 GET)
# --------------------------------------------------------------------------
def start_artifact_download_poller(
    interval_s: int | None = None, stop_event: threading.Event | None = None
) -> threading.Thread | None:
    """Daemon thread that re-pulls the CI-built artifact from S3 so a fresh build
    appears without a redeploy.

    Interval from ``FF_UPCOMING_SYNC_INTERVAL_S`` (default 60s); ``0`` disables.
    Cheap (a single S3 GET) — none of the build/PBP/OOM cost that the in-serving
    build had. Broad try/except so a transient S3 error never kills the loop.
    """
    interval = _DOWNLOAD_INTERVAL_S if interval_s is None else interval_s
    if interval <= 0:
        return None
    ev = stop_event or threading.Event()

    def _loop():
        while not ev.is_set():
            try:
                sync_artifact_from_s3()
            except Exception as e:  # noqa: BLE001 - poller must never die
                print(f"[upcoming_week] artifact sync failed: {e!r}")
            ev.wait(interval)

    t = threading.Thread(target=_loop, name="upcoming-week-sync", daemon=True)
    t.start()
    return t


def main() -> None:
    """CLI entry for the scheduled CI builder: build the upcoming-week artifact
    from the live ESPN slate + the models/data on disk, write it, and upload to
    S3. Run by .github/workflows/refresh-upcoming-week.yml.

    Exits non-zero (red CI) whenever a fresh artifact was NOT published: an
    unreachable ESPN raises out of ``refresh_upcoming_week_cache``; an empty
    slate/roster after a successful week detection (inherently anomalous — the
    detection just saw a scheduled game) surfaces here as an ``available:
    False`` artifact with a non-offseason reason. Only a VERIFIED offseason
    (ESPN answered every probe: nothing scheduled) exits green without an
    upload. Guards the 2026-08 incident: a scoreboard 403 block read as
    "offseason", ~160 straight runs stayed green, and serving kept a 20-day-old
    artifact.
    """
    artifact = refresh_upcoming_week_cache(force=True)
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
