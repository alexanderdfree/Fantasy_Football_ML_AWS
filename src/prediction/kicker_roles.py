"""Display-only guidance for teams with multiple eligible kickers.

Never use fantasy projections, a prior game's inactives or an unofficial
depth chart to remove a player or declare a game-day starter.
"""

from __future__ import annotations

import re

import pandas as pd

from src.data import espn_live
from src.data.roster_identity import name_key, player_id
from src.data.team_depth import fetch_team_depth


def _espn_first(team: str, team_id: str, season: int) -> str | None:
    """Require exactly one explicit, current-season PK1, before any filtering."""
    try:
        charts = espn_live.fetch_depth_charts(season, {team_id: team})
        year, payload, _ = charts[team_id]
        if year != season or payload.get("pageCount") != 1:
            return None
        # The skill-position normalizer intentionally omits kickers. Read
        # the raw PK slot so missing identities cannot promote the backup.
        groups = [
            pos
            for group in payload["items"]
            for key, pos in group["positions"].items()
            if key.lower() in {"k", "pk"}
        ]
        if len(groups) != 1 or groups[0]["position"]["abbreviation"] not in {"K", "PK"}:
            return None
        entries = groups[0]["athletes"]
        if any(type(entry["rank"]) is not int or entry["rank"] <= 0 for entry in entries):
            return None
        first = [entry["athlete"]["$ref"] for entry in entries if entry["rank"] == 1]
        if len(first) == 1:
            match = re.fullmatch(
                rf"https?://sports\.core\.api\.espn\.com/v2/sports/football/leagues/nfl/"
                rf"seasons/{season}/athletes/([1-9]\d*)(?:\?.*)?",
                first[0],
            )
            return match[1] if match else None
    except (AttributeError, KeyError, TypeError, ValueError):
        # Network failures are handled by fetch_depth_charts. A new payload
        # shape also leaves the original ambiguity visible.
        return None
    return None


def resolve_kicker_roles(
    roster: pd.DataFrame,
    *,
    season: int,
    week: int,
    team_id_to_code: dict[str, str],
    schedule_rows: pd.DataFrame,
) -> dict[str, dict]:
    """Describe multiple-K teams after Out and game-day inactive exclusions.

    Each record carries season, week and status. 'listed_first' includes the
    roster player_id and name, ESPN athlete/team IDs and club page provenance
    (source_url, evidence, retrieved_at). 'unresolved' includes a reason.
    Single-K teams have no records and incur no network calls.
    """
    roles = {}
    kickers = roster.loc[roster["position"].eq("K")]
    for team, group in kickers.groupby("recent_team"):
        if len(group) < 2:
            continue
        result = {"status": "unresolved", "season": season, "week": week}
        roles[team] = result
        team_ids = [str(key) for key, code in team_id_to_code.items() if code == team]
        required = {"player_id", "espn_id", "espn_name", "roster_season"}
        if (
            len(team_ids) != 1
            or not team_ids[0].isdigit()
            or not required.issubset(group)
            or not group["roster_season"].eq(season).fillna(False).all()
        ):
            result["reason"] = "unverified_roster"
            continue
        ids = group["player_id"].map(player_id)
        espn_ids = group["espn_id"].map(player_id)
        names = group["espn_name"].fillna("").map(name_key)
        if (
            any(series.nunique() != len(group) for series in (ids, espn_ids, names))
            or names.eq("").any()
            or not espn_ids.str.isdigit().all()
        ):
            result["reason"] = "ambiguous_roster"
            continue
        chart = fetch_team_depth(team, season=season, week=week, schedule_rows=schedule_rows)
        listed = chart.ranks.get("K", []) if chart else []
        first = [name_key(name) for rank, name in listed if rank == 1]
        if (
            len(first) != 1
            or first[0] not in names.values
            or len({name_key(name) for _, name in listed}) != len(listed)
        ):
            result["reason"] = "unverified_club_chart"
            continue
        match = names.eq(first[0])
        espn_id = espn_ids[match].item()
        if _espn_first(team, team_ids[0], season) != espn_id:
            result["reason"] = "uncorroborated_club_chart"
            continue
        result.update(
            status="listed_first",
            player_id=ids[match].item(),
            name=group.loc[match, "espn_name"].item(),
            espn_id=espn_id,
            espn_team_id=team_ids[0],
            source_url=chart.source_url,
            retrieved_at=chart.retrieved_at,
            evidence=chart.evidence,
        )
    return roles
