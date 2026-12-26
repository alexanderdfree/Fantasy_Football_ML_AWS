"""Offline, observed 2026 game outcomes for the published-projection tracker.

Never load a model or run the training feature pipeline here. The historical
splits end in 2025, and training fills would erase missing observation evidence.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import numpy as np
import pandas as pd

from src.config import SCORING_PPR
from src.data import nfl_source
from src.data.dst_scoring import PBP_COLUMNS, aggregate_dst_scoring_events
from src.data.expert_sources import score_offensive_projections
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
_SLEEPER_COLUMNS = {fmt: f"sleeper_actual_{fmt}" for fmt in _FORMATS}
_IDENTITY = ["week", "team", "position", "player_id"]
_GAME = ["season", "week", "game_id"]
_PLAY_COLUMNS = (*PBP_COLUMNS, "qtr", "desc")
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


def _sleeper_actuals(frame):
    # Published Sleeper points include all nine offensive stats, even rushing
    # yards for a WR. The projection scorer fills sparse forecasts with zero,
    # so pass it only fully observed outcomes, including verified snap-only zeros.
    stats = frame.reindex(columns=list(SCORING_PPR)).apply(pd.to_numeric, errors="coerce")
    complete = np.isfinite(stats.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    observed = stats.loc[complete]
    return pd.DataFrame(
        {
            column: score_offensive_projections(observed, fmt)
            for fmt, column in _SLEEPER_COLUMNS.items()
        },
        index=observed.index,
    )


def _player_results(weekly, rejected, snaps, seasonal, weekly_rosters, ids, *, include_experts):
    weekly = weekly.loc[valid_player_ids(weekly.player_id)].copy()
    weekly_rosters = weekly_rosters.loc[weekly_rosters.game_type.eq("REG")].copy()
    weekly_rosters["team"] = weekly_rosters.team.replace(_TEAMS)
    rosters = pd.concat([seasonal, weekly_rosters], ignore_index=True)
    bridged = bridge_snap_counts(snaps, ids, rosters, weekly)
    # A conflicting stat line isn't a missing stat line. Even genuine snaps
    # cannot turn its unknown outcome into a proven zero.
    if not rejected.empty:
        keys = ["season", "week", "player_id"]
        conflicts = pd.MultiIndex.from_frame(rejected[keys])
        snap_ids = pd.MultiIndex.from_frame(bridged[["season", "week", "gsis_id"]])
        bridged = bridged.loc[~snap_ids.isin(conflicts)]

    # The participation helper needs a season-level list of possible offensive
    # players. Use it only for eligibility, never to assign a game position.
    season_key = ["season", "player_id"]
    candidates = rosters.loc[
        rosters.position.isin(POSITION_TARGET_MAP), [*season_key, "position"]
    ].drop_duplicates(season_key)
    played = restore_offensive_appearances(
        weekly.rename(columns={"position": "stat_position"}), bridged, candidates
    ).rename(columns={"recent_team": "team"})

    # Resolve ordinary and snap-only appearances alike. A later position change
    # must not move a prior result to a different model's scoring components.
    week_key = [*season_key, "week", "team"]
    played = played.merge(
        weekly_rosters[[*week_key, "position"]].drop_duplicates(),
        on=week_key,
        how="left",
        validate="many_to_one",
    ).merge(
        seasonal[[*season_key, "position"]].drop_duplicates(season_key),
        on=season_key,
        how="left",
        validate="many_to_one",
        suffixes=("", "_season"),
    )
    played["position"] = played.position.fillna(played.position_season).fillna(played.stat_position)
    fumbles = ["sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost"]
    played["fumbles_lost"] = played.reindex(columns=fumbles).sum(axis=1, min_count=3)
    results = []
    for position in POSITION_TARGET_MAP:
        frame = played.loc[played.position.eq(position)]
        scored = frame[_IDENTITY].copy()
        for fmt in _FORMATS:
            scored[fmt] = score_actual_components(frame, position, fmt)
        if include_experts:
            scored = scored.join(_sleeper_actuals(frame))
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


def _observed_plays(pbp):
    # Game headers and administrative rows alone are not evidence of zero
    # touchdowns or blocked punts. Require both teams on observable plays and
    # coverage through all four quarters before counting events for this game.
    if not set(_PLAY_COLUMNS).issubset(pbp):
        return pd.DataFrame(columns=_PLAY_COLUMNS)
    # Four quarters can still be a truncated feed. Require the provider's
    # final marker for this matchup, after its last observed play. Sudden
    # death can leave time on the clock, so a zero clock is not a substitute.
    description = pbp.desc.astype("string").str.strip().str.upper().fillna("")
    terminal = pbp.loc[
        description.eq("END GAME") & pbp.play_id.eq(pbp.groupby("game_id").play_id.transform("max"))
    ]
    if "overtime" in terminal:
        terminal = terminal.loc[terminal.overtime.isna() | terminal.qtr.eq(4 + terminal.overtime)]
    indicators = [
        "touchdown",
        "punt_blocked",
        "punt_attempt",
        "kickoff_attempt",
        "field_goal_attempt",
        "extra_point_attempt",
        "two_point_attempt",
    ]
    # Missing event flags on a football play invalidate the game, even when
    # another play covers its quarter. Only discard known administrative rows
    # and explicit no-plays (some nullified kicks retain play_type=kickoff).
    administrative = pbp.play_type.isna() & (
        description.isin(["GAME", "END GAME"])
        | description.str.startswith(
            (
                "END QUARTER ",
                "THE GAME HAS BEEN SUSPENDED.",
                "THE GAME HAS RESUMED.",
                "THE STATUS OF THE GAME CLOCK ",
                "PLAY DID NOT OCCUR ",
            )
        )
    )
    no_play = pbp.play_type.eq("no_play").fillna(False) | description.str.contains(
        " - NO PLAY.", regex=False
    )
    plays = pbp.loc[~administrative & ~no_play]
    valid = (
        plays.play_type.notna()
        & plays.play_id.notna()
        & plays[indicators].isin([0, 1]).all(axis=1)
        & (
            (plays.posteam.eq(plays.home_team) & plays.defteam.eq(plays.away_team))
            | (plays.posteam.eq(plays.away_team) & plays.defteam.eq(plays.home_team))
        )
        & (
            plays.touchdown.eq(0)
            | plays.td_team.eq(plays.home_team)
            | plays.td_team.eq(plays.away_team)
        )
    )
    by_game = plays.groupby("game_id")
    eligible = (
        valid.fillna(False).groupby(plays.game_id).all()
        & by_game.posteam.nunique().eq(2)
        & plays.qtr.where(plays.qtr.isin([1, 2, 3, 4])).groupby(plays.game_id).nunique().eq(4)
        & by_game.qtr.max().eq(terminal.groupby("game_id").qtr.max())
    )
    return plays.loc[plays.game_id.isin(eligible[eligible].index)]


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
    events = aggregate_dst_scoring_events(_observed_plays(pbp))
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


def load_actuals(
    season: int, schedule: pd.DataFrame, *, roster_frames=None, include_experts: bool = False
) -> pd.DataFrame:
    """Score only completed regular-season games represented in the stat feeds.

    Missing player or team results remain absent from this lookup, including
    games where the schedule has updated ahead of the weekly stats or PBP.
    With include_experts, separate Sleeper outcomes are available for complete
    offensive lines only. Missing expert results preserve the model's scores.
    """
    completed = schedule.loc[
        schedule.season.eq(season) & schedule.completed & schedule.game_type.eq("REG")
    ]
    if completed.empty:
        extra = _SLEEPER_COLUMNS.values() if include_experts else ()
        return pd.DataFrame(columns=[*_IDENTITY, *_FORMATS, *extra])
    games = _team_games(completed)
    with live_provider_sources(), ThreadPoolExecutor(max_workers=7) as pool:

        def submit(func, *args):
            return pool.submit(copy_context().run, func, *args)

        weekly = submit(nfl_source.weekly_data, [season])
        teams = submit(nfl_source.team_week_stats_release, season)
        pbp = submit(nfl_source.pbp_data, [season], _PLAY_COLUMNS)
        snaps = submit(nfl_source.snap_counts, [season])
        if roster_frames is None:
            rosters = submit(nfl_source.rosters, [season])
            weekly_rosters = submit(nfl_source.rosters_weekly, [season])
            ids = submit(nfl_source.player_ids)

    # Resolve postgame appearances using the season's weekly records. The
    # current active roster cannot reconstruct traded or released players.
    if roster_frames is None:
        roster_inputs = (rosters.result(), weekly_rosters.result(), ids.result())
    else:
        roster_inputs = tuple(
            roster_frames[name] for name in ("seasonal_rosters", "weekly_rosters", "crosswalk")
        )

    def regular(source):
        frame = source.result()
        return frame.loc[frame.season.eq(season) & frame.season_type.eq("REG")].copy()

    def verified_matchups(source, team):
        rows = regular(source)
        rows[team] = rows[team].replace(_TEAMS)
        keys = [*_GAME, team]
        expected = games.rename(columns={"team": team, "opponent_team": "scheduled_opponent"})
        rows = rows.merge(
            expected[[*keys, "scheduled_opponent"]], on=keys, how="left", validate="many_to_one"
        )
        valid = rows.scheduled_opponent.notna()
        if "opponent_team" in rows:
            opponent = rows.opponent_team.replace(_TEAMS)
            valid &= opponent.isna() | opponent.eq(rows.scheduled_opponent)
        return rows.loc[valid], rows.loc[~valid]

    players, rejected = verified_matchups(weekly, "recent_team")
    snap_key = [*_GAME, "team", "opponent"]
    appearances = snaps.result().copy()
    for column in ("team", "opponent"):
        appearances[column] = appearances[column].replace(_TEAMS)
    appearances = appearances.merge(
        games.rename(columns={"opponent_team": "opponent"})[snap_key],
        on=snap_key,
        validate="many_to_one",
    )
    results = _player_results(
        players, rejected, appearances, *roster_inputs, include_experts=include_experts
    )
    stats, _ = verified_matchups(teams, "team")
    plays = regular(pbp)
    for side in ("home_team", "away_team"):
        plays[side] = plays[side].replace(_TEAMS)
    game_key = [*_GAME, "home_team", "away_team"]
    periods = completed.reindex(columns=[*game_key, "overtime"])
    plays = plays.merge(periods, on=game_key, validate="many_to_one")
    results.append(_defense_results(games, stats, plays))
    actuals = pd.concat(results, ignore_index=True).dropna(subset=list(_FORMATS))
    if actuals.duplicated(_IDENTITY).any():
        raise ValueError("Duplicate player-week in season actuals")
    return actuals.sort_values(_IDENTITY).reset_index(drop=True)
