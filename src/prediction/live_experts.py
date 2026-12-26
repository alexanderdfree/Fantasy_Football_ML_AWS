"""Live-only expert scoring and coverage after joining to the upcoming board."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.contracts.api import EXPERT_SOURCES, POSITIONS, SCORING_FORMATS
from src.contracts.serialization import _pred_col
from src.contracts.upcoming_status import coverage
from src.data import expert_sources, live_snap_counts, nfl_source
from src.shared.aggregate_targets import K_TARGETS, predictions_to_fantasy_points

_KEYS = ["player_id", "season", "week"]


def _kicker_targets(stats: dict) -> dict | None:
    """Sleeper publishes total made yardage and both made/attempted pairs."""
    try:
        yards, fg, attempts, xp, pats = (
            float(stats[key]) for key in ("fgm_yds", "fgm", "fga", "xpm", "xpa")
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if (
        not np.isfinite([yards, fg, attempts, xp, pats]).all()
        or not (0 <= fg <= attempts and 0 <= xp <= pats and yards >= 0)
        or (fg > 0) != (yards > 0)
        or not (attempts or pats)
    ):
        return None
    return {
        "fg_yard_points": yards * 0.1,
        "pat_points": xp,
        "fg_misses": attempts - fg,
        "xp_misses": pats - xp,
    }


def load_live_rotowire(
    seasons, *, weeks, force_refresh, roster, reader=None, player_ids_loader=None
) -> pd.DataFrame:
    """Use one uncached Sleeper request, including kickers, only for live builds.

    Keep historical caches and their scoring policy independent. Restrict this
    request to the selected pregame week. Rank the full provider slate for
    prospective evaluation, but display only matches to the live roster.
    """
    (season,), (week,) = seasons, weeks
    if not force_refresh:
        raise ValueError("Live projections require a fresh provider request")
    positions = (*expert_sources.SLEEPER_FETCH_POSITIONS, "K")
    records = expert_sources.read_projection_url(
        reader or expert_sources._default_sleeper_reader,
        expert_sources._projection_url(season, week, positions),
        f"Sleeper {season} W{week}",
    )
    if not records:
        return pd.DataFrame()
    bridge = live_snap_counts._id_bridge((player_ids_loader or nfl_source.player_ids)())
    regular, kickers = [], []
    for record in records:
        if (
            record.get("company") != "rotowire"
            or record.get("sport") != "nfl"
            or record.get("category") != "proj"
            or record.get("season_type") != "regular"
            or str(record.get("season")) != str(season)
            or str(record.get("week")) != str(week)
        ):
            continue
        pos = (record.get("player") or {}).get("position")
        team = live_snap_counts._team(record.get("team"))
        sid = str(record.get("player_id"))
        stats = record.get("stats") or {}
        if not team or not isinstance(stats, dict):
            continue
        if pos == "DEF":
            if live_snap_counts._team(sid) == team and {"pts_allow", "yds_allow"} <= stats.keys():
                regular.append({**record, "player_id": team})
            continue
        if pos == "K":
            pid = bridge.get(sid)
            if pid is None:
                continue
            targets = _kicker_targets(stats)
            if targets:
                kickers.append(
                    dict(
                        player_id=pid, position=pos, team=team, season=season, week=week, **targets
                    )
                )
        elif any(stats.get(key) for key in expert_sources.SLEEPER_STAT_MAP):
            # An unmapped offensive forecast can still affect the weekly
            # reference cutoff. Only the display join requires a verified ID.
            regular.append({**record, "team": team})
    frame = expert_sources._normalize_sleeper_week(regular, season, week)
    frame["player_id"] = frame["sleeper_player_id"].map(bridge)
    dst = frame["position"].eq("DST")
    frame.loc[dst, "player_id"] = frame.loc[dst, "sleeper_player_id"]
    if kickers:
        frame = pd.concat([frame, pd.DataFrame(kickers)], ignore_index=True)
    active = {(row.player_id, row.position, row.recent_team) for row in roster.itertuples()}
    active.update((team, "DST", team) for team in roster["recent_team"].unique())
    eligible = [(row.player_id, row.position, row.team) in active for row in frame.itertuples()]
    display = frame.loc[eligible].drop_duplicates(_KEYS, keep=False)
    # Keep excluded players, provider affiliations and ambiguous duplicates
    # for the archive's own team and reference-rank checks.
    display.attrs["archive_stats"] = frame.to_dict("records")
    return display


def project_live_kickers(raw: pd.DataFrame, scoring_format: str) -> pd.DataFrame:
    """Keep incomplete kicker rows blank without invoking historical scoring."""
    if not {*_KEYS, "position", *K_TARGETS}.issubset(raw):
        return pd.DataFrame(columns=[*_KEYS, "rotowire_pred_total"])
    kickers = raw[raw["position"].eq("K")].dropna(subset=_KEYS)
    values = kickers[list(K_TARGETS)].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(values).all(axis=1) & values.ge(0).all(axis=1) & values.gt(0).any(axis=1)
    out = kickers.loc[valid, _KEYS].copy()
    out["rotowire_pred_total"] = predictions_to_fantasy_points(
        "K", {name: values.loc[valid, name].to_numpy() for name in K_TARGETS}, scoring_format
    )
    return out


def expert_coverage(results: pd.DataFrame, *, nflcom_enabled: bool, archive_through: int) -> dict:
    """Count finite display values per provider, scoring format and position.

    The denominator is the displayed slate, including backups who may have no
    projection. A missing expert forecast does not affect player eligibility.
    """
    expected = results["position"].value_counts()
    metadata = {}
    for source in EXPERT_SOURCES:
        historical = source == "nflcom" and not nflcom_enabled
        by_format = {}
        total_observed = total_expected = 0
        for fmt in SCORING_FORMATS:
            column = _pred_col(source, fmt)
            matched = results.iloc[:0]
            if column in results:
                matched = results.loc[np.isfinite(pd.to_numeric(results[column], errors="coerce"))]
            observed = matched["position"].value_counts()
            by_position = {}
            for pos in POSITIONS:
                count = int(expected.get(pos, 0))
                valid = int(observed.get(pos, 0))
                if historical or (source, pos) == ("nflcom", "DST"):
                    status = "historical_only" if historical else "unsupported"
                    by_position[pos] = {"observed": 0, "expected": count, "status": status}
                    continue
                by_position[pos] = coverage(valid, count)
                if pos in ("K", "DST") and "recent_team" in results:
                    teams = set(results.loc[results.position.eq(pos), "recent_team"].dropna())
                    covered = set(matched.loc[matched.position.eq(pos), "recent_team"].dropna())
                    by_position[pos]["missing_teams"] = sorted(teams - covered)
                total_observed += valid
                total_expected += count
            by_format[fmt] = by_position
        metadata[source] = {
            "status": "historical_only"
            if historical
            else coverage(total_observed, total_expected)["status"],
            "coverage": by_format,
        }
    metadata["nflcom"]["verified_archive_through_season"] = archive_through
    metadata["rotowire"]["scoring"] = {"K": "project_field_goal_yardage_and_misses"}
    metadata["espn"]["scoring"] = {
        "offense": "espn_ppr_adjusted_for_receptions",
        "K": "project_field_goal_yardage_and_misses",
        "DST": "project_defensive_weights_and_tiers",
    }
    return metadata
