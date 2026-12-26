"""Offline, observed 2026 game outcomes for the published-projection tracker.

Never load a model or run the training feature pipeline here. The historical
splits end in 2025, and training fills would erase missing observation evidence.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import numpy as np
import pandas as pd

from src.data import nfl_source
from src.data.dst_scoring import PBP_COLUMNS, aggregate_dst_scoring_events
from src.data.identity import bridge_snap_counts, schedule_team_code_normalization, valid_player_ids
from src.data.participation import restore_offensive_appearances
from src.data.providers.snapshot import live_provider_sources
from src.k.targets import compute_targets as kicker_targets
from src.shared.aggregate_targets import (
    DST_TARGETS,
    POSITION_TARGET_MAP,
    predictions_to_fantasy_points,
)
from src.shared.comparison_scoring import comparison_actuals, score_actual_components

_FORMATS = ("ppr", "half_ppr", "standard")
_IDENTITY = ["week", "team", "position", "player_id"]
_GAME = ["season", "week", "game_id"]
_TEAMS = schedule_team_code_normalization()


def load_schedule(season: int) -> pd.DataFrame:
    """Keep future REG games for coverage, but identify results by both final scores."""
    with live_provider_sources():
        schedule = nfl_source.schedules([season])
    schedule = schedule.loc[schedule.season.eq(season) & schedule.game_type.eq("REG")].copy()
    for side in ("home_team", "away_team"):
        schedule[side] = schedule[side].replace(_TEAMS)
    if schedule.game_id.isna().any() or schedule.game_id.duplicated().any():
        raise ValueError("Missing or duplicate regular-season game ID")
    # nflverse gives Eastern wall time, including weeks on both sides of DST.
    day = pd.to_datetime(schedule.gameday).dt.strftime("%Y-%m-%d")
    local = pd.to_datetime(day + " " + schedule.gametime, format="%Y-%m-%d %H:%M", errors="coerce")
    schedule["kickoff"] = local.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    schedule["completed"] = schedule[["home_score", "away_score"]].notna().all(axis=1)
    return schedule.sort_values(["week", "kickoff", "game_id"]).reset_index(drop=True)


def _team_games(completed):
    sides = []
    for side, other in (("home", "away"), ("away", "home")):
        sides.append(
            completed[_GAME].assign(
                team=completed[f"{side}_team"],
                opponent_team=completed[f"{other}_team"],
                points_allowed=completed[f"{other}_score"],
            )
        )
    return pd.concat(sides, ignore_index=True)


def _player_results(weekly, snaps, rosters, ids):
    # Recover a missing zero-stat game only when offensive snaps and an actual
    # game in the weekly release establish participation (same as load_raw_data).
    weekly = weekly.loc[valid_player_ids(weekly.player_id)].copy()
    roster_pos = rosters.loc[
        valid_player_ids(rosters.player_id), ["player_id", "season", "position"]
    ].drop_duplicates(["player_id", "season"])
    # Match load_raw_data's offensive position override, including fullbacks
    # listed as RB and two-way players credited to another weekly position.
    weekly = weekly.merge(
        roster_pos, on=["season", "player_id"], how="left", suffixes=("_weekly", "")
    )
    weekly["position"] = weekly["position"].fillna(weekly.pop("position_weekly"))
    bridged = bridge_snap_counts(snaps, ids, rosters, weekly)
    played = restore_offensive_appearances(weekly, bridged, roster_pos)
    played = played.rename(columns={"recent_team": "team"})
    fumbles = ["sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
    played["fumbles_lost"] = played.reindex(columns=fumbles).sum(axis=1, min_count=3)
    results = []
    for position in POSITION_TARGET_MAP:
        frame = played.loc[played.position.eq(position)]
        scored = frame[_IDENTITY].copy()
        for fmt in _FORMATS:
            scored[fmt] = score_actual_components(frame, position, fmt)
        results.append(scored)

    # Modern weekly records contain the total distance of made FGs, including
    # genuine zeroes. As in k.data.load_data, blocked attempts count as misses.
    kicks = played.loc[played.position.eq("K")].copy()
    if not kicks.empty:
        kicks["fg_yards_made"] = kicks["fg_made_distance"]
        for kind in ("fg", "pat"):
            kicks[f"{kind}_missed"] = kicks[f"{kind}_missed"] + kicks[f"{kind}_blocked"]
        targets = kicker_targets(kicks)
        score = comparison_actuals(targets, "K")
        results.append(kicks[_IDENTITY].assign(**dict.fromkeys(_FORMATS, score)))
    return results


def _defense_results(games, teams, pbp):
    # Mirror dst.data.build_data before its training-only fills. Sacks are
    # opponent sacks suffered, not the fractional defensive sack credits.
    stats = teams.copy()
    stats["yards_allowed"] = stats.passing_yards + stats.rushing_yards + stats.sack_yards_lost
    stats["blocks"] = stats.fg_blocked + stats.pat_blocked
    own = stats.rename(columns={"fumble_recovery_opp": "def_fumble_rec"})
    opponent = stats[
        [*_GAME, "team", "sacks_suffered", "passing_interceptions", "yards_allowed", "blocks"]
    ].rename(
        columns={
            "team": "opponent_team",
            "sacks_suffered": "def_sacks",
            "passing_interceptions": "def_ints",
        }
    )
    own_keys = [*_GAME, "team"]
    opp_keys = [*_GAME, "opponent_team"]
    frame = games.merge(
        own[[*own_keys, "def_fumble_rec", "def_fumbles_forced", "def_safeties"]],
        on=own_keys,
        validate="one_to_one",
    ).merge(
        opponent[[*opp_keys, "def_sacks", "def_ints", "yards_allowed", "blocks"]],
        on=opp_keys,
        validate="one_to_one",
    )
    events = aggregate_dst_scoring_events(pbp)
    frame = frame.merge(events, on=["season", "week", "team"], validate="one_to_one")
    frame["def_blocked_kicks"] = frame.blocks + frame.def_punt_blocks
    # The published D/ST totals include scoreboard points allowed. They are
    # unsuitable for cross-provider comparisons that omit that component.
    observed = frame[list(DST_TARGETS)].to_numpy(dtype=float, na_value=np.nan)
    frame = frame.loc[np.isfinite(observed).all(axis=1)]
    raw = {target: frame[target].to_numpy() for target in DST_TARGETS}
    score = predictions_to_fantasy_points("DST", raw)
    return frame[["week", "team"]].assign(
        position="DST", player_id=frame.team, **dict.fromkeys(_FORMATS, score)
    )


def load_actuals(season: int, schedule: pd.DataFrame) -> pd.DataFrame:
    """Score only completed regular-season games represented in the stat feeds.

    Missing player or team results remain absent from this lookup, including
    games where the schedule has updated ahead of the weekly stats or PBP.
    """
    completed = schedule.loc[
        schedule.season.eq(season) & schedule.completed & schedule.game_type.eq("REG")
    ]
    if completed.empty:
        return pd.DataFrame(columns=[*_IDENTITY, *_FORMATS])
    games = _team_games(completed)
    with live_provider_sources(), ThreadPoolExecutor(max_workers=7) as pool:

        def submit(func, *args):
            return pool.submit(copy_context().run, func, *args)

        weekly = submit(nfl_source.weekly_data, [season])
        teams = submit(nfl_source.team_week_stats_release, season)
        pbp = submit(nfl_source.pbp_data, [season], PBP_COLUMNS)
        snaps = submit(nfl_source.snap_counts, [season])
        rosters = submit(nfl_source.rosters, [season])
        weekly_rosters = submit(nfl_source.rosters_weekly, [season])
        ids = submit(nfl_source.player_ids)

    def observed(source):
        frame = source.result()
        return frame.loc[frame.season_type.eq("REG")].merge(
            completed[_GAME], on=_GAME, validate="many_to_one"
        )

    players = observed(weekly)
    players["recent_team"] = players.recent_team.replace(_TEAMS)
    players = players.merge(
        games[[*_GAME, "team"]].rename(columns={"team": "recent_team"}),
        on=[*_GAME, "recent_team"],
        validate="many_to_one",
    )
    roster_data = pd.concat([rosters.result(), weekly_rosters.result()], ignore_index=True)
    results = _player_results(players, snaps.result(), roster_data, ids.result())
    stats = observed(teams)
    stats["team"] = stats.team.replace(_TEAMS)
    results.append(_defense_results(games, stats, observed(pbp)))
    actuals = pd.concat(results, ignore_index=True).dropna(subset=list(_FORMATS))
    if actuals.duplicated(_IDENTITY).any():
        raise ValueError("Duplicate player-week in season actuals")
    return actuals.sort_values(_IDENTITY).reset_index(drop=True)
