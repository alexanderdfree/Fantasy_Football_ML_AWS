"""Red-zone & goal-line per-game aggregates from play-by-play data.

Produces a (player_id, season, week, recent_team) frame with per-game red-zone
touch counts that feed into the attention NN's history sequence. The
motivation is the RB attention-NN's weakness on the two sparse TD heads —
``rushing_tds`` (+0.080 MAE vs Ridge) and ``receiving_tds`` (+0.035) — where
the model has no upstream red-zone-usage signal to learn TD propensity from.
The ``hurdle_poisson`` architectural fix was rejected (TODO.md archive) because
it regressed aggregate FP MAE; this loader adds the missing feature instead.

Mirrors the schema-gated cache pattern from :mod:`src.k.data` (see the
``[FIXED] K underprojection: stale PBP cache survived fg_yards_made schema
addition`` archive entry — a cache that survives a schema change silently
zeros downstream targets when ``fillna(0)`` runs).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

import pandas as pd

from src.config import CACHE_DIR
from src.contracts.upcoming_status import coverage
from src.data import nfl_source
from src.data.cache_io import atomic_write_parquet, cache_signature, cached_parquet_has_columns
from src.data.live_build import require_mutable_live_cache
from src.data.release import assert_source_fetch_allowed

# Feature columns the current implementation produces (excluding the four
# ``player_id``/``season``/``week``/``recent_team`` merge keys). Single
# source of truth for both the schema-gate below and ``src/data/loader.py``'s
# zero-backfill so adding a sixth column here doesn't require a coordinated
# edit in two places — silent drift between the two lists used to risk a
# new aggregation surviving the merge but missing the backfill, leaving NaN
# rows that look identical to "player did not appear in PBP".
RZ_PBP_FEATURE_COLUMNS: tuple[str, ...] = (
    "redzone_carries",
    "redzone_targets",
    "inside10_carries",
    "inside5_carries",
    "redzone_target_share",
)

# Per-game aggregate columns the current implementation produces. A cached
# parquet missing any of these was written by an older code version and must
# be regenerated rather than served — downstream merges left-join then
# fillna(0), so a missing column would silently zero the feature across the
# entire training range (same bug class as the K fg_yards_made incident).
_REQUIRED_RZ_PBP_COLUMNS = frozenset(
    ("player_id", "season", "week", "recent_team") + RZ_PBP_FEATURE_COLUMNS
)


def _aggregate_one_season(pbp: pd.DataFrame) -> pd.DataFrame:
    """Aggregate one season's PBP frame into per-(player, week, team) red-zone counts.

    Three independent aggregations:

    1. Rushing-side: for run plays with a ``rusher_player_id``, count plays
       with ``yardline_100 <= {20, 10, 5}`` grouped by player-week-team.
    2. Receiving-side: for pass-attempt rows with a ``receiver_player_id``,
       count plays with ``yardline_100 <= 20`` grouped by player-week-team.
    3. Team-level denominator: for all pass attempts, count plays with
       ``yardline_100 <= 20`` grouped by team-week. Used to convert
       ``redzone_targets`` (count) into ``redzone_target_share`` (rate).

    The rushing filter requires ``play_type == "run"`` so that QB kneel-downs
    (``play_type == "qb_kneel"``, often inside the 5 in victory formation) and
    penalty-nullified plays (``play_type == "no_play"``) — both of which carry
    a ``rusher_player_id`` and ``rush_attempt == 1`` — don't inflate the carry
    counts. This mirrors the receiving filter, which requires ``pass_attempt
    == 1`` so designed runs from shotgun (with a ``receiver_player_id`` field
    set by the parser) don't leak into the target count.

    All three aggregates also exclude two-point-conversion plays
    (``two_point_attempt == 1``): they sit at ``yardline_100 == 2`` and carry a
    rusher/receiver id + ``play_type``/``pass_attempt``, so they'd otherwise
    inflate red-zone carries, targets, and the team pass-attempt denominator —
    but a 2pt conversion is scored separately from the rushing/receiving TDs
    these features predict (#369 F28).

    Regular-season-only filter applied defensively. The public caller in
    this module already filters before delegating; the redundant guard here
    keeps the invariant local so direct/ad-hoc callers (notebooks, REPL)
    can't accidentally fold playoff plays into the per-game aggregates.
    """
    if "season_type" in pbp.columns:
        pbp = pbp[pbp["season_type"] == "REG"]
    in_rz = pbp["yardline_100"] <= 20

    # --- Rushing-side aggregates ---
    rush = pbp[
        (pbp["rusher_player_id"].notna())
        & (pbp["play_type"] == "run")
        & (pbp["two_point_attempt"] != 1)
    ].copy()
    rush_yl = rush["yardline_100"]
    rush["_rz_carry"] = (rush_yl <= 20).astype("int32")
    rush["_in10_carry"] = (rush_yl <= 10).astype("int32")
    rush["_in5_carry"] = (rush_yl <= 5).astype("int32")

    rushing = (
        rush.groupby(["rusher_player_id", "season", "week", "posteam"], dropna=True)
        .agg(
            redzone_carries=("_rz_carry", "sum"),
            inside10_carries=("_in10_carry", "sum"),
            inside5_carries=("_in5_carry", "sum"),
        )
        .reset_index()
        .rename(columns={"rusher_player_id": "player_id", "posteam": "recent_team"})
    )

    # --- Receiving-side aggregates ---
    recv = pbp[
        (pbp["receiver_player_id"].notna())
        & (pbp["pass_attempt"] == 1)
        & (pbp["two_point_attempt"] != 1)
    ].copy()
    recv["_rz_target"] = (recv["yardline_100"] <= 20).astype("int32")

    receiving = (
        recv.groupby(["receiver_player_id", "season", "week", "posteam"], dropna=True)
        .agg(redzone_targets=("_rz_target", "sum"))
        .reset_index()
        .rename(columns={"receiver_player_id": "player_id", "posteam": "recent_team"})
    )

    # --- Team red-zone targets (denominator for redzone_target_share) ---
    # Must share the numerator's domain (#923): the ``redzone_targets``
    # numerator above counts in-RZ passes that have a ``receiver_player_id``, so
    # the denominator excludes throwaways / spikes / no-receiver plays
    # (``pass_attempt == 1`` but ``receiver_player_id`` NaN). Counting those in
    # the denominator only systematically deflated every player's share by the
    # throwaway rate. ``team_rz_pass_attempts`` is now "team RZ targets".
    team_rz_pass = (
        pbp[
            (pbp["pass_attempt"] == 1)
            & in_rz
            & (pbp["two_point_attempt"] != 1)
            & (pbp["receiver_player_id"].notna())
        ]
        .groupby(["posteam", "season", "week"], dropna=True)
        .size()
        .rename("team_rz_pass_attempts")
        .reset_index()
        .rename(columns={"posteam": "recent_team"})
    )

    # --- Merge rushing + receiving on player-week-team ---
    merged = rushing.merge(
        receiving, on=["player_id", "season", "week", "recent_team"], how="outer"
    )
    # Players who only rushed have NaN targets and vice versa; zero them.
    for col in ("redzone_carries", "inside10_carries", "inside5_carries", "redzone_targets"):
        if col in merged.columns:
            merged[col] = merged[col].fillna(0).astype("int32")

    # --- Compute redzone_target_share ---
    merged = merged.merge(team_rz_pass, on=["recent_team", "season", "week"], how="left")
    denom = merged["team_rz_pass_attempts"]
    # 0/0 → 0 (player has no RZ targets in a game with no team RZ pass attempts).
    merged["redzone_target_share"] = (merged["redzone_targets"] / denom.where(denom > 0)).fillna(
        0.0
    )
    return merged.drop(columns=["team_rz_pass_attempts"])


def _cache_path(cache_dir: str, seasons: list[int]) -> str:
    return os.path.join(cache_dir, f"redzone_pbp_v2_{cache_signature(seasons)}.parquet")


def aggregate_live_redzone(pbp: pd.DataFrame, season: int) -> pd.DataFrame | None:
    """Reuse the pregame K/DST pull without requiring optional fields for K/DST."""
    if not set(nfl_source.PBP_REDZONE_COLS).issubset(pbp):
        return None
    current = pbp.loc[pbp["season"].eq(season), list(nfl_source.PBP_REDZONE_COLS)]
    if current.empty:
        return None
    try:
        return _aggregate_one_season(current)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        print(f"[upcoming_week] cannot reuse K/DST red-zone data: {exc!r}")
        return None


def _team_weeks(rows: pd.DataFrame, season: int) -> set:
    return set(
        rows.loc[rows["season"].eq(season), ["week", "recent_team"]].itertuples(
            index=False, name=None
        )
    )


def seed_live_redzone(
    cache_dir: str, season: int, played: pd.DataFrame, redzone: pd.DataFrame | None
) -> bool:
    """Seed only the disposable history cache, leaving gaps for the normal loader.

    Every completed team-week must have an observed rusher or target. A
    possession recorded only on a kick suffices for K/DST but not for this.
    """
    if played.empty or redzone is None or not _REQUIRED_RZ_PBP_COLUMNS.issubset(redzone):
        return False
    rows = redzone.loc[:, sorted(_REQUIRED_RZ_PBP_COLUMNS)]
    expected = {
        (game.week, team)
        for game in played.itertuples()
        for team in (game.home_team, game.away_team)
    }
    if (
        ("season" in played and not played["season"].eq(season).all())
        or rows.isna().any().any()
        or not rows["season"].eq(season).all()
        or rows.duplicated(["player_id", "week", "recent_team"]).any()
        or _team_weeks(rows, season) != expected
    ):
        return False
    path = _cache_path(cache_dir, [season])
    if Path(path).exists() or Path(cache_dir).resolve() == Path(CACHE_DIR).resolve():
        return False
    require_mutable_live_cache(cache_dir)
    assert_source_fetch_allowed(path)
    atomic_write_parquet(rows, path)
    return True


def redzone_coverage(cache_dir: str, season: int, played: pd.DataFrame) -> dict:
    """Count games with actual rush/target aggregates for both teams.

    The one-season extractor only persists successful reads. It emits rows
    for all rushers and targeted receivers even when their red-zone usage
    was zero. Check those rows before the downstream missing-to-zero fill.
    """
    path = _cache_path(cache_dir, [season])
    if played.empty or not Path(path).is_file():
        return coverage(0, len(played))
    try:
        rows = pd.read_parquet(path, columns=sorted(_REQUIRED_RZ_PBP_COLUMNS)).dropna()
    except (OSError, KeyError, ValueError) as exc:
        print(f"[upcoming_week] red-zone coverage unavailable: {exc!r}")
        return coverage(0, len(played))
    teams = _team_weeks(rows, season)
    observed = sum(
        (game.week, game.home_team) in teams and (game.week, game.away_team) in teams
        for game in played.itertuples()
    )
    return coverage(observed, len(played))


def reconstruct_redzone_from_pbp(
    seasons: list[int],
    cache_dir: str | None = None,
) -> pd.DataFrame:
    """Reconstruct per-(player_id, season, week, recent_team) red-zone aggregates from PBP.

    Returned columns:
        player_id, season, week, recent_team,
        redzone_carries, redzone_targets, inside10_carries, inside5_carries,
        redzone_target_share

    Caches the aggregated frame at
    ``{cache_dir}/redzone_pbp_{seasons[0]}_{seasons[-1]}.parquet``. The cache
    is schema-gated by :data:`_REQUIRED_RZ_PBP_COLUMNS` — a parquet missing
    any required column is regenerated rather than served (mirrors the K
    pattern so the same class of bug can't ship again).

    Args:
        seasons: list of season years to extract.
        cache_dir: override for ``CACHE_DIR``. Resolved at call time so
            module-level monkeypatches of ``CACHE_DIR`` take effect.
    """
    if cache_dir is None:
        cache_dir = CACHE_DIR
    # v2 invalidates schema-compatible caches built before the no-play,
    # kneel-down and two-point-attempt exclusions.
    cache_path = _cache_path(cache_dir, seasons)
    if os.path.exists(cache_path) and cached_parquet_has_columns(
        cache_path, _REQUIRED_RZ_PBP_COLUMNS
    ):
        return pd.read_parquet(cache_path)
    assert_source_fetch_allowed(cache_path)

    def fetch(yr: int) -> pd.DataFrame:
        print(f"  Loading PBP red-zone aggregates for {yr}...")
        pbp = nfl_source.pbp_data([yr], nfl_source.PBP_REDZONE_COLS)
        return _aggregate_one_season(pbp[pbp["season_type"] == "REG"])

    all_weekly: list[pd.DataFrame] = []
    skipped_seasons: list[int] = []
    # Each download temporarily decodes a full, wide season while other
    # loaders are also running. Limit that peak to two and retain year order.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(copy_context().run, fetch, yr) for yr in seasons]
        for yr, future in zip(seasons, futures, strict=True):
            try:
                all_weekly.append(future.result())
            except Exception as e:
                print(f"  WARNING: red-zone PBP extraction failed for {yr} ({e}); skipping")
                skipped_seasons.append(yr)

    if not all_weekly:
        return pd.DataFrame(columns=sorted(_REQUIRED_RZ_PBP_COLUMNS))

    result = pd.concat(all_weekly, ignore_index=True)

    if skipped_seasons:
        # Don't poison the cache with a partial result — the next call would
        # treat it as authoritative for the full range and silently serve
        # incomplete data. Same rule as K's loader.
        print(f"  Skipped seasons {skipped_seasons}; not caching partial result to {cache_path}")
        return result

    os.makedirs(cache_dir, exist_ok=True)
    atomic_write_parquet(result, cache_path)
    print(f"  Cached red-zone PBP aggregates: {len(result)} rows -> {cache_path}")
    return result
