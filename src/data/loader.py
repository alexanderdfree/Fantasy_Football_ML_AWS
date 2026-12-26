import os
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pandas as pd

from src.config import (
    CACHE_DIR,
    SCORING,
    SCORING_HALF_PPR,
    SCORING_PPR,
    SCORING_STANDARD,
    SEASONS,
)
from src.data import nfl_source
from src.data.cache_io import atomic_write_parquet, cache_signature, cached_parquet_has_columns
from src.data.external_sources import (
    CONTRACT_FEATURE_COLUMNS,
    FF_OPP_FEATURE_COLUMNS,
    QBR_FEATURE_COLUMNS,
    load_contracts,
    load_ff_opportunity,
    load_qbr_weekly,
)
from src.data.identity import (
    bridge_snap_counts,
    load_player_id_bridge,
    load_player_metadata,
    schedule_team_code_normalization,
    snap_team_codes,
    valid_player_ids,
)
from src.data.participation import restore_offensive_appearances
from src.data.redzone_pbp import RZ_PBP_FEATURE_COLUMNS, reconstruct_redzone_from_pbp
from src.data.release import DataReleaseError, assert_source_fetch_allowed

# Legacy (NFL-Data-Exchange) depth-chart schema. The merge in ``load_raw_data``
# and the audit in ``src/scripts/audit_features.py`` both depend on exactly these
# columns, so the 2025+ ESPN feed is normalized back to this shape rather than
# changing every consumer (see ``_normalize_espn_depth``).
_DEPTH_CANONICAL_COLS = ["gsis_id", "season", "week", "formation", "depth_team"]

# Schedule-side relocation map (OAK→LV, SD→LAC, STL→LA) — reused so the ESPN
# depth feed's team codes align with the schedule for the as-of join. The 2025
# ESPN code set already matches the schedule's exactly; this only future-proofs
# against a legacy code reappearing.
_TEAM_CODE_NORMALIZATION = schedule_team_code_normalization()


def _resolve_snap_teams(weekly, source, keys):
    """Use a player-week fallback only when all recorded team names agree."""

    weekly = weekly.assign(_snap_team=snap_team_codes(weekly["recent_team"]))
    source["_snap_team"] = snap_team_codes(source.pop("team"))
    if weekly["_snap_team"].isna().any() or source["_snap_team"].isna().any():
        # Include both feeds. A missing team must not attach a second club's
        # snaps to the weekly row or create a null-to-null match in a collision.
        columns = [*keys, "_snap_team"]
        teams = pd.concat([weekly[columns], source[columns]], ignore_index=True)
        known = teams.dropna(subset=["_snap_team"]).drop_duplicates()
        ambiguous = known.duplicated(keys, keep=False)
        lookup = known.loc[~ambiguous].set_index(keys)["_snap_team"]
        for frame in (weekly, source):
            missing = frame["_snap_team"].isna()
            index = pd.MultiIndex.from_frame(frame.loc[missing, keys])
            frame.loc[missing, "_snap_team"] = lookup.reindex(index).array
        if ambiguous.any():
            collisions = pd.MultiIndex.from_frame(known.loc[ambiguous, keys])
            unresolved = source["_snap_team"].isna()
            source = source.loc[
                ~(unresolved & pd.MultiIndex.from_frame(source[keys]).isin(collisions))
            ]
    return weekly, source


def _attach_snap_pct(weekly: pd.DataFrame, snaps: pd.DataFrame) -> pd.DataFrame:
    """Join at most one observation per player-game, preserving observed zeros."""
    keys = ["player_id", "season", "week"]
    columns = ["gsis_id", "season", "week", "offense_pct"]
    if "offense_snaps" in snaps:
        columns.append("offense_snaps")
    if "team" in snaps and "recent_team" in weekly:
        columns.append("team")
    source = (
        snaps[columns]
        .dropna(subset=["gsis_id"])
        .rename(columns={"gsis_id": "player_id", "offense_pct": "snap_pct"})
    )
    if "team" in source:
        # A crosswalk collision can put the same ID on two different clubs
        # in one week. Keep the original weekly team spelling in the output.
        weekly, source = _resolve_snap_teams(weekly, source, keys)
        keys.append("_snap_team")
    rates = source[[*keys, "snap_pct"]].drop_duplicates()
    # Missing evidence does not dispute a measured rate, including zero.
    # Identical rows have already collapsed, so keep a lone missing value
    # only when the group has no observation at all.
    missing_duplicate = rates["snap_pct"].isna() & rates.duplicated(keys, keep=False)
    rates = rates.loc[~missing_duplicate].copy()
    conflicts = rates.duplicated(keys, keep=False)
    if conflicts.any():
        print(f"WARNING: ignoring {int(conflicts.sum())} conflicting snap percentages")
        rates.loc[conflicts, "snap_pct"] = float("nan")
        rates = rates.drop_duplicates(keys)
    if "offense_snaps" in source and rates["snap_pct"].isna().any():
        # A disputed or missing rate can still identify a played zero-stat
        # game. Require positive counts from every observation for that game.
        played = pd.to_numeric(source["offense_snaps"], errors="coerce").gt(0).fillna(False)
        confirmed = (
            source.assign(_played_offense=played)
            .groupby(keys, dropna=False)["_played_offense"]
            .all()
        )
        rates = rates.join(confirmed, on=keys, validate="one_to_one")
    result = weekly.merge(rates, on=keys, how="left", validate="many_to_one")
    return result.drop(columns="_snap_team", errors="ignore")


def _is_espn_offense(pos_grp: pd.Series) -> pd.Series:
    """Boolean mask selecting offensive rows in the 2025+ ESPN depth feed.

    The feed groups players by personnel package in ``pos_grp``; today the only
    offensive value is ``"3WR 1TE"`` while defenses are ``"Base 4-3 D"`` /
    ``"Base 3-4 D"`` and special teams is ``"Special Teams"``. Select offense
    *negatively* (not a defensive front, not special teams) so a future
    offensive label (``"2WR 2TE"``, ``"Empty"``, …) isn't silently dropped.
    """
    g = pos_grp.fillna("").str.strip()
    return ~(g.str.endswith(" D") | g.eq("Special Teams"))


def _normalize_espn_depth(espn: pd.DataFrame, schedules: pd.DataFrame, season: int) -> pd.DataFrame:
    """Collapse the 2025+ ESPN depth feed into the legacy 5-column depth shape.

    The ESPN feed is a daily snapshot time-series (``dt`` timestamp, no
    season/week) keyed by ``gsis_id`` with depth rank in ``pos_rank``. For each
    of a team's weekly games we keep the latest snapshot at/before kickoff (an
    as-of join on the schedule's ``gameday`` — leakage-safe since depth charts
    are pre-game public info), then take the player's best (min) offensive rank
    that week, mirroring the legacy ``min(depth_team)`` semantics.

    Returns ``gsis_id, season, week, formation="Offense", depth_team`` (str rank
    to match the legacy dtype; the downstream merge re-coerces it to numeric).
    Returns empty if the schedule lacks the columns the join needs — the
    loader's ``-1`` sentinel + consumer-side impute then cover the gap.
    """
    empty = pd.DataFrame({c: pd.Series(dtype="object") for c in _DEPTH_CANONICAL_COLS})
    required = {"season", "week", "game_type", "gameday", "home_team", "away_team"}
    if not required.issubset(schedules.columns):
        return empty

    off = espn[_is_espn_offense(espn["pos_grp"])].copy()
    if off.empty:
        return empty
    off["snapshot_ts"] = pd.to_datetime(off["dt"], errors="coerce", utc=True).dt.tz_localize(None)
    off = off.dropna(subset=["snapshot_ts"])
    off["team"] = off["team"].replace(_TEAM_CODE_NORMALIZATION)
    # ESPN numbers receivers across formation slots (WR1/WR2/WR3 are all
    # starters). Legacy depth_team is the depth level WITHIN a slot. Preserve
    # single-slot ranks, and normalize multi-slot positions before dropping
    # unidentified players so an unknown starter cannot promote their backup.
    if {"pos_abb", "pos_slot"}.issubset(off):
        grouping = ["team", "snapshot_ts", "pos_grp"]
        multi_slot = off.groupby([*grouping, "pos_abb"])["pos_slot"].transform("nunique").gt(1)
        slot_rank = off.groupby([*grouping, "pos_slot"])["pos_rank"].rank(method="dense")
        off["pos_rank"] = off["pos_rank"].where(~multi_slot, slot_rank)
    off = off.loc[valid_player_ids(off["gsis_id"])]
    if off.empty:
        return empty
    # Best (min) rank per player per snapshot — a player can hold multiple slots
    # in one snapshot; min mirrors the legacy ``min(depth_team)`` (order-independent).
    snap = off.groupby(["gsis_id", "team", "snapshot_ts"], as_index=False)["pos_rank"].min()

    sched = schedules[(schedules["game_type"] == "REG") & (schedules["season"] == season)]
    # gameday is date-granularity, so kickoff is that day's midnight: a snapshot
    # taken the morning of the game falls *after* it and maps to the prior day's
    # snapshot instead. Conservative and leakage-safe; coverage stays ~99.8%.
    kickoff = pd.to_datetime(sched["gameday"], errors="coerce")
    cal = pd.concat(
        [
            pd.DataFrame(
                {
                    "team": sched[side].replace(_TEAM_CODE_NORMALIZATION),
                    "week": sched["week"],
                    "kickoff": kickoff,
                }
            )
            for side in ("home_team", "away_team")
        ],
        ignore_index=True,
    ).dropna(subset=["kickoff"])
    if cal.empty:
        return empty

    # Pair each player-snapshot with each of their team's weekly games, keep
    # snapshots at/before that game's kickoff, then take the latest such snapshot
    # per (player, week) — the depth chart entering that game. A bye week has no
    # cal row, so the prior snapshot correctly carries to the next played week.
    merged = snap.merge(cal, on="team")
    merged = merged[merged["snapshot_ts"] <= merged["kickoff"]]
    if merged.empty:
        return empty
    idx = merged.groupby(["gsis_id", "week"])["snapshot_ts"].idxmax()
    out = merged.loc[idx, ["gsis_id", "week", "pos_rank"]].rename(
        columns={"pos_rank": "depth_team"}
    )
    out["season"] = season
    out["formation"] = "Offense"
    # Drop rows whose latest snapshot has a NaN rank before the int cast — a NaN
    # ``pos_rank`` (e.g. a player listed without a numeric depth) would otherwise
    # raise IntCastingNaNError and abort the whole ESPN-season normalize. These
    # rows carry no usable rank anyway; dropping them mirrors the missing-rank
    # gap the loader's -1 sentinel already covers. (#924)
    out = out.dropna(subset=["depth_team"])
    out["depth_team"] = out["depth_team"].astype("int64").astype(str)
    return out[_DEPTH_CANONICAL_COLS]


def load_team_week_stats(
    seasons: list[int] | None = None, cache_dir: str = CACHE_DIR
) -> pd.DataFrame:
    """Load NFL team-week stats from nflverse release parquets.

    Returns one row per (team, season, week) with full historical defensive
    and offensive columns (def_tds, def_safeties, def_fumbles_forced,
    fg_blocked, pat_blocked, passing_yards, rushing_yards, ...).

    Cache pattern mirrors ``load_raw_data``: persist the concatenated frame
    to ``{cache_dir}/team_stats_{min}_{max}.parquet`` and short-circuit on
    subsequent calls.
    """
    if seasons is None:
        seasons = SEASONS

    os.makedirs(cache_dir, exist_ok=True)
    path = f"{cache_dir}/team_stats_{cache_signature(seasons)}.parquet"

    if os.path.exists(path) and cached_parquet_has_columns(path, ("_team_stats_schema_v2",)):
        return pd.read_parquet(path)

    assert_source_fetch_allowed(path)
    parts = []
    skipped = []
    # Fetch independent releases together, retaining input order and the
    # producer's capture/replay context for each provider request.
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [
            pool.submit(copy_context().run, nfl_source.team_week_stats_release, s) for s in seasons
        ]
        for s, future in zip(seasons, futures, strict=True):
            try:
                parts.append(future.result())
            except Exception as e:
                # nflverse release for the current season can 404 mid-season;
                # skip so cache build succeeds on older seasons.
                skipped.append(s)
                print(f"WARNING: team_stats fetch failed for {s} ({e}); skipping")

    if not parts:
        # Don't poison the cache with an empty frame — let the next call retry.
        return pd.DataFrame()
    df = pd.concat(parts, ignore_index=True)
    df["_team_stats_schema_v2"] = True
    if skipped:
        # Partial coverage: some seasons failed to fetch. Return what we have for
        # THIS call, but do NOT persist a partial frame as the authoritative cache
        # — a cache-hit on the next call would serve the incomplete frame forever,
        # and downstream fillna(0) would silently zero the missing seasons' team
        # stats (the cache-survives-gap failure mode this codebase guards against
        # in redzone_pbp / k.data). (#807)
        print(f"WARNING: team_stats partial coverage (skipped seasons {skipped}); not caching")
        return df
    atomic_write_parquet(df, path)
    return df


def load_raw_data(seasons: list[int] | None = None, cache_dir: str = CACHE_DIR) -> pd.DataFrame:
    """Load and merge NFL weekly data, rosters, snap counts, and schedules.

    Most network/parquet fetches (weekly, rosters, schedules, snap counts,
    injuries, red-zone PBP) run in a ``ThreadPoolExecutor`` so a cold cache
    populates in parallel. Depth charts start as soon as schedules are ready:
    the 2025+ ESPN format needs kickoffs to map its daily snapshots onto NFL
    weeks (see ``_fetch_depth`` / ``_normalize_espn_depth``). Each fetch is
    HTTP/parquet I/O and so spends most of its time off the GIL. Cache hits
    short-circuit at the start of each helper so warm starts pay only the
    parquet read cost (also fanned out, but trivial).
    """
    if seasons is None:
        seasons = SEASONS

    os.makedirs(cache_dir, exist_ok=True)
    signature = cache_signature(seasons)

    def cached(name, fetch, required=(), *, index=None):
        """The same read, replay guard and atomic write for complete raw sources."""
        path = f"{cache_dir}/{name}_{signature}.parquet"
        if os.path.exists(path) and (not required or cached_parquet_has_columns(path, required)):
            return pd.read_parquet(path)
        assert_source_fetch_allowed(path)
        frame = fetch(seasons)
        atomic_write_parquet(frame, path, index=index)
        return frame

    def _fetch_weekly(years):
        weekly = nfl_source.weekly_data(years)
        weekly["_weekly_modern_schema_v2"] = True
        return weekly

    def _fetch_rosters(years):
        rosters = nfl_source.rosters(years)
        # Mixed jersey numbers (strings and integers) cannot round-trip as objects.
        for col in rosters.columns:
            if rosters[col].dtype == object:
                rosters[col] = rosters[col].astype("string")
        return rosters

    def _fetch_snap_counts(years):
        supported = [s for s in years if s >= 2012]
        return nfl_source.snap_counts(supported) if supported else pd.DataFrame()

    def _fetch_depth(schedules):
        # v3 preserves week realignment and ranks WRs within each slot.
        depth_path = f"{cache_dir}/depth_charts_v3_{signature}.parquet"
        if os.path.exists(depth_path):
            return pd.read_parquet(depth_path)
        assert_source_fetch_allowed(depth_path)
        # nflreadpy's load_depth_charts serves the legacy NFL-Data-Exchange schema
        # for ≤2024 and the new ESPN schema (dt/pos_grp/pos_rank, daily snapshots,
        # no season/week) for ≥2025. Pull legacy via the nfl_source shim; normalize
        # ESPN to the legacy 5-column shape so the downstream Offense/depth_team
        # merge stays untouched.
        old_seasons = [s for s in seasons if s <= 2024]
        new_seasons = [s for s in seasons if s >= 2025]
        parts = []
        if old_seasons:
            # The legacy NFL Data Exchange ``week`` is stale by one game: the chart
            # labeled week W reflects the lineup from week W-1, not the one entering
            # week W (audited 2026-05-30 by src/analysis/audit_depth_alignment.py —
            # rank-1-QB vs actual-starter match 0.873 at the raw label vs 0.913 after
            # ``week -= 1`` (the argmax over shifts ±2); at QB-change weeks 0.227 match
            # the current week vs 0.707 the prior week). Realign so week-W
            # ``depth_chart_rank`` is the chart entering week W's game — matching the
            # >=2025 ESPN as-of-kickoff path (``_normalize_espn_depth``), which removes
            # a train(stale)/test(current) skew. REG-only: playoff ``week`` numbers
            # overlap the regular season, and ``_normalize_espn_depth`` is REG-only too.
            # The labeled week-1 chart (preseason roster) shifts to week 0 and drops out
            # of the (player, season, week) merge; the "extra" week-19 label backfills
            # week 18, so coverage stays ~99%. The residual QB-change-week lag is
            # depth-chart inertia (charts react ~2 weeks late) — a source limit no
            # uniform relabel fixes.
            legacy = nfl_source.depth_charts(old_seasons)
            legacy = legacy[legacy["game_type"] == "REG"].copy()
            # Guard the coerce: errors="coerce" + dropna silently drops ANY
            # non-numeric week. After the REG filter every week should be an
            # integer, so a non-zero non-numeric count signals upstream schema
            # drift (string week labels, or a renamed game_type letting playoff
            # rows through) that would quietly shrink depth coverage. Warn loudly
            # — the -1 sentinel + consumer-side impute still cover the gap. (#809)
            _wk = pd.to_numeric(legacy["week"], errors="coerce")
            _n_nonnumeric = int(_wk.isna().sum())
            if _n_nonnumeric > 0:
                print(
                    f"WARNING: _fetch_depth dropped {_n_nonnumeric} legacy depth "
                    f"rows with non-numeric 'week' after the REG filter — expected "
                    f"0; suspect upstream nflverse depth_charts schema drift."
                )
            legacy["week"] = _wk - 1
            legacy = legacy.dropna(subset=["week"])
            legacy["week"] = legacy["week"].astype(int)
            parts.append(legacy[_DEPTH_CANONICAL_COLS])
        skipped = []
        for s in new_seasons:
            url = (
                "https://github.com/nflverse/nflverse-data/releases/download/"
                f"depth_charts/depth_charts_{s}.parquet"
            )
            # The nflverse ESPN release for the current season can 404 mid-season;
            # skip that season (mirrors the team_week_stats skip above) so a
            # transient miss doesn't abort the depth-chart load for all six
            # positions. The loader's -1 sentinel + consumer-side impute cover the
            # gap. (#830)
            try:
                parts.append(_normalize_espn_depth(pd.read_parquet(url), schedules, s))
            except Exception as e:
                skipped.append(s)
                print(f"WARNING: ESPN depth_charts fetch failed for {s} ({e}); skipping")
        if not parts:
            # Don't poison the cache with an empty frame — let the next call
            # retry. Empty-with-columns so the downstream formation filter /
            # merge still run and every row rides the -1 sentinel (a bare
            # pd.DataFrame() would KeyError on the formation column).
            return pd.DataFrame(columns=_DEPTH_CANONICAL_COLS)
        depth = pd.concat(parts, ignore_index=True)
        if skipped:
            # Partial coverage: an ESPN season failed to fetch. Return what we
            # have for THIS call, but do NOT persist a partial frame — the cache
            # key encodes only the requested season range, so a cache-hit on the
            # next call would serve the incomplete frame forever (even after the
            # source recovers) and every player-week in the missing season would
            # ride the -1 sentinel into training. Mirrors load_team_week_stats'
            # #807 guard. (#1215)
            print(
                f"WARNING: depth_charts partial coverage (skipped seasons {skipped}); not caching"
            )
            return depth
        atomic_write_parquet(depth, depth_path)
        return depth

    with ThreadPoolExecutor(max_workers=10) as pool:

        def submit(function, *args, **kwargs):
            # Each concurrent provider must inherit the capture or replay context.
            return pool.submit(copy_context().run, function, *args, **kwargs)

        weekly_f = submit(
            cached,
            "weekly",
            _fetch_weekly,
            ("recent_team", "interceptions", "sacks", "sack_yards", "_weekly_modern_schema_v2"),
        )
        rosters_f = submit(cached, "rosters", _fetch_rosters, ("player_id", "season", "position"))
        weekly_rosters_f = submit(cached, "rosters_weekly", nfl_source.rosters_weekly, index=False)
        schedules_f = submit(
            cached, "schedules", nfl_source.schedules, ("season", "week", "home_team")
        )
        snap_counts_f = submit(
            cached, "snap_counts", _fetch_snap_counts, ("pfr_player_id", "season", "week")
        )
        injuries_f = submit(
            cached, "injuries", nfl_source.injuries, ("gsis_id", "season", "week"), index=False
        )
        redzone_f = submit(reconstruct_redzone_from_pbp, seasons, cache_dir=cache_dir)
        ff_opp_f = submit(load_ff_opportunity, seasons, cache_dir=cache_dir)
        qbr_f = submit(load_qbr_weekly, seasons, cache_dir=cache_dir)
        contracts_f = submit(load_contracts, seasons, cache_dir=cache_dir)

        schedules = schedules_f.result()
        depth_f = submit(_fetch_depth, schedules)
        weekly = weekly_f.result()
        weekly_rosters = weekly_rosters_f.result()
        # Only identity and position enter this merge. Keep distinct weekly
        # aliases and short stints, with seasonal position taking precedence.
        roster_keys = [
            "player_id",
            "season",
            "position",
            "team",
            "pfr_id",
            "espn_id",
            "full_name",
            "player_name",
        ]
        rosters = pd.concat(
            [frame.filter(items=roster_keys) for frame in (rosters_f.result(), weekly_rosters)],
            ignore_index=True,
        ).drop_duplicates()
        snap_counts = snap_counts_f.result()
        injuries = injuries_f.result()
        redzone = redzone_f.result()
        ff_opp = ff_opp_f.result()
        qbr = qbr_f.result()
        contracts = contracts_f.result()
        depth = depth_f.result()

    covered = set(snap_counts["season"].dropna().astype(int)) if "season" in snap_counts else set()
    missing_seasons = sorted(set(seasons) - covered)
    if missing_seasons:
        print(
            f"WARNING: snap-count source has no rows for seasons {missing_seasons}; "
            "snap coverage is unknown, not observed zero participation"
        )

    # --- Merge rosters for position override ---
    invalid_ids = ~valid_player_ids(weekly["player_id"])
    if invalid_ids.any():
        print(f"WARNING: dropping {int(invalid_ids.sum())} statistical rows without player IDs")
        weekly = weekly.loc[~invalid_ids].copy()
    roster_pos = rosters.loc[
        valid_player_ids(rosters["player_id"]), ["player_id", "season", "position"]
    ].drop_duplicates(subset=["player_id", "season"])
    weekly = weekly.merge(
        roster_pos,
        on=["player_id", "season"],
        how="left",
        suffixes=("_weekly", ""),
        validate="many_to_one",
    )
    if "position_weekly" in weekly.columns:
        weekly["position"] = weekly["position"].fillna(weekly["position_weekly"])
        weekly.drop(columns=["position_weekly"], inplace=True)

    # --- Merge snap counts via ID bridge ---
    def merge_player_weeks(frame, other):
        return frame.merge(
            other.rename(columns={"gsis_id": "player_id"}),
            on=["player_id", "season", "week"],
            how="left",
            validate="many_to_one",
        )

    try:
        try:
            ids = load_player_id_bridge(cache_dir)
        except DataReleaseError:
            raise
        except Exception as exc:
            print(f"WARNING: player crosswalk unavailable ({exc}); using roster identities")
            ids = pd.DataFrame()
        snap_counts = bridge_snap_counts(snap_counts, ids, rosters, weekly)
        if {"position", "offense_snaps"}.issubset(snap_counts):
            unresolved = (
                snap_counts["gsis_id"].isna()
                & snap_counts["position"].isin(["QB", "RB", "WR", "TE"])
                & snap_counts["offense_snaps"].gt(0)
            )
            if unresolved.any():
                try:
                    metadata = load_player_metadata(cache_dir)
                except DataReleaseError:
                    raise
                except Exception as exc:
                    print(f"WARNING: NFL name variants unavailable ({exc}); retaining resolved IDs")
                else:
                    snap_counts = bridge_snap_counts(snap_counts, ids, rosters, weekly, metadata)
        weekly = restore_offensive_appearances(
            weekly, snap_counts, roster_pos, weekly_rosters=weekly_rosters
        )
        weekly = _attach_snap_pct(weekly, snap_counts)
    except (DataReleaseError, pd.errors.MergeError):
        raise
    except Exception as e:
        print(f"WARNING: Snap count merge failed ({e}), snap_pct will be NaN")
        if "snap_pct" not in weekly.columns:
            weekly["snap_pct"] = float("nan")

    # 5. Injury reports
    # Wrapped defensively (parallel to the snap-count merge above): a malformed
    # or empty injuries frame (e.g. a season the source has no injury data for,
    # or an upstream schema rename) would otherwise KeyError on the .map/.groupby
    # below. On failure the practice/game status columns still land with their
    # neutral fill defaults so downstream features see "no injury" rather than
    # crashing.
    try:
        practice_map = {
            "Full Participation in Practice": 2,
            "Limited Participation in Practice": 1,
            "Did Not Participate In Practice": 0,
        }
        injuries["practice_status_num"] = injuries["practice_status"].map(practice_map)

        status_map = {"Questionable": 0.5, "Doubtful": 0.1, "Out": 0.0}
        injuries["game_status_num"] = injuries["report_status"].map(status_map).fillna(1.0)

        # Worst practice/game status per player-week (multiple injuries possible)
        inj_agg = (
            injuries.groupby(["gsis_id", "season", "week"])
            .agg(
                practice_status=("practice_status_num", "min"),
                game_status=("game_status_num", "min"),
            )
            .reset_index()
        )

        weekly = merge_player_weeks(weekly, inj_agg)
    except pd.errors.MergeError:
        raise
    except Exception as e:
        print(f"WARNING: Injury merge failed ({e}), injury status will be neutral")
    if "practice_status" not in weekly.columns:
        weekly["practice_status"] = float("nan")
    if "game_status" not in weekly.columns:
        weekly["game_status"] = float("nan")
    weekly["practice_status"] = weekly["practice_status"].fillna(2.0)
    weekly["game_status"] = weekly["game_status"].fillna(1.0)

    # 6. Depth charts (Offense formation, most recent entry per player-week)
    depth_off = depth[depth["formation"] == "Offense"].copy()
    depth_off["depth_team"] = pd.to_numeric(depth_off["depth_team"], errors="coerce")
    # One row per player-week. ``min`` picks the best (lowest) rank a player
    # held that week — order-independent (so deterministic across runs) and
    # meaningful when a player is listed at multiple positions in one week
    # (e.g., starter at TE + third-string FB → rank 1, their primary role).
    depth_agg = (
        depth_off.groupby(["gsis_id", "season", "week"])
        .agg(depth_chart_rank=("depth_team", "min"))
        .reset_index()
    )

    weekly = merge_player_weeks(weekly, depth_agg)
    # Sentinel: depth-chart-absent rows get -1 (clearly out-of-band — legitimate
    # depth ranks are 1+). Previously these were filled with 3 (third string),
    # which conflated "no data" with "third-string player" and biased every
    # downstream feature that uses depth_chart_rank to treat unknown players
    # as buried on the depth chart. Consumers treat -1 as the explicit
    # "unlisted / unavailable depth chart" category. The clip upper bound is loosened to 10 so
    # legitimate deeper ranks survive intact; depth chart rows beyond 10 are
    # exceedingly rare (and almost certainly noise) so they still get capped.
    weekly["depth_chart_rank"] = weekly["depth_chart_rank"].fillna(-1).clip(lower=-1, upper=10)

    # Preserve join order and feature defaults even for absent sources. QBR
    # stays missing so QB prior-season means ignore weeks without a rating.
    game = ["player_id", "season", "week"]
    for source, keys, columns, default in (
        (redzone, [*game, "recent_team"], RZ_PBP_FEATURE_COLUMNS, 0.0),
        (ff_opp, game, FF_OPP_FEATURE_COLUMNS, 0.0),
        (qbr, game, QBR_FEATURE_COLUMNS, None),
        (contracts, ["player_id", "season"], CONTRACT_FEATURE_COLUMNS, 0.0),
    ):
        if not source.empty:
            weekly = weekly.merge(source, on=keys, how="left", validate="many_to_one")
        for col in columns:
            if col not in weekly:
                weekly[col] = float("nan") if default is None else default
            elif default is not None:
                weekly[col] = weekly[col].fillna(default)

    return weekly


def compute_fantasy_points(df: pd.DataFrame, scoring: dict | None = None) -> pd.Series:
    """Compute fantasy points from raw stat columns for a given scoring dict."""
    if scoring is None:
        scoring = SCORING

    fantasy_points = pd.Series(0.0, index=df.index)
    for key, weight in scoring.items():
        if key == "fumbles_lost":
            val = (
                df["sack_fumbles_lost"].fillna(0)
                + df["rushing_fumbles_lost"].fillna(0)
                + df["receiving_fumbles_lost"].fillna(0)
            )
        else:
            val = df[key].fillna(0)
        fantasy_points += val * weight
    return fantasy_points


def compute_all_scoring_formats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute fantasy points for standard, half-PPR, and full PPR formats.

    Adds columns: fantasy_points_standard, fantasy_points_half_ppr, fantasy_points
    """
    # Copy before mutating so ad-hoc callers (REPL/notebooks) don't see their
    # input frame silently gain columns — mirrors the copy-first contract in
    # src/data/preprocessing.py and src/data/split.py.
    df = df.copy()
    df["fantasy_points_standard"] = compute_fantasy_points(df, SCORING_STANDARD)
    df["fantasy_points_half_ppr"] = compute_fantasy_points(df, SCORING_HALF_PPR)
    df["fantasy_points"] = compute_fantasy_points(df, SCORING_PPR)
    return df
