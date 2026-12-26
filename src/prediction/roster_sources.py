"""Collect a league-wide roster once and bind forecasts to its verified inputs."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from tempfile import TemporaryDirectory

import boto3
import pandas as pd

from src.contracts import upcoming_status
from src.data import espn_live, nfl_source, official_inactives, roster_identity
from src.data.identity import load_player_metadata
from src.data.official_rosters import OfficialRosterVerifier
from src.data.providers.snapshot import live_provider_sources
from src.data.release import live_source_cache
from src.data.source_result import SourceResult

_TEAMS = frozenset(
    [
        "ARI",
        "ATL",
        "BAL",
        "BUF",
        "CAR",
        "CHI",
        "CIN",
        "CLE",
        "DAL",
        "DEN",
        "DET",
        "GB",
        "HOU",
        "IND",
        "JAX",
        "KC",
        "LA",
        "LAC",
        "LV",
        "MIA",
        "MIN",
        "NE",
        "NO",
        "NYG",
        "NYJ",
        "PHI",
        "PIT",
        "SEA",
        "SF",
        "TB",
        "TEN",
        "WAS",
    ]
)
_INJURY_COLUMNS = ["espn_id", "espn_name", "position", "team", "status"]
_DEPTH_COLUMNS = ["team", "espn_id", "position", "depth_rank", "source_season"]


def _teams(payload: dict) -> dict[str, str]:
    """Discover teams independently of this week's games, including byes."""
    entries = payload["sports"][0]["leagues"][0]["teams"]
    teams = {
        str(entry["team"]["id"]): espn_live.espn_to_nflverse_team(entry["team"]["abbreviation"])
        for entry in entries
    }
    if len(entries) != 32 or len(teams) != 32 or set(teams.values()) != _TEAMS:
        raise ValueError("Expected 32 distinct ESPN teams")
    return teams


def _games(schedule: pd.DataFrame) -> list[dict]:
    columns = ["game_id", "home_team", "away_team", "kickoff"]
    return schedule[columns].sort_values("game_id").to_dict("records")


def _directory(teams: dict, payloads: dict) -> pd.DataFrame:
    rows = []
    for tid, code in teams.items():
        payload = payloads[tid]
        if str(payload.get("team", {}).get("id", tid)) != tid:
            raise ValueError(f"ESPN returned the wrong roster for {code}")
        groups = {group["position"] for group in payload["athletes"] if group["items"]}
        if not {"offense", "defense", "specialTeam"} <= groups:
            raise ValueError(f"Missing active roster group for {code}")
        for group in payload["athletes"]:
            for item in group["items"]:
                pos = item["position"]["abbreviation"]
                rows.append(
                    {
                        "team": code,
                        "status": group["position"],
                        "position": "K" if pos == "PK" else pos,
                        "espn_id": espn_live._norm_espn_id(item["id"]),
                        "name": item["displayName"],
                        "birth_date": item.get("dateOfBirth"),
                    }
                )
    frame = pd.DataFrame(rows)
    if frame.empty or set(frame["team"]) != set(teams.values()):
        raise ValueError("Missing team roster")
    if frame["espn_id"].isna().any() or frame["espn_id"].duplicated().any():
        # Mid-trade listings can briefly appear on two teams. Preserve the last
        # complete release until the provider resolves the assignment.
        raise ValueError("Missing or duplicate ESPN roster identity")
    return frame


def _id_maps(crosswalk: pd.DataFrame, weekly: pd.DataFrame, season: int, week: int):
    """Disallow an old or ambiguous crosswalk overriding this week's explicit identity."""
    mapped, aliases = espn_live.player_id_maps(crosswalk)
    ids = crosswalk[["espn_id", "gsis_id"]].dropna()
    counts = ids.groupby(ids["espn_id"].map(espn_live._norm_espn_id))["gsis_id"].nunique()
    for key in counts[counts.gt(1)].index:
        mapped.pop(key, None)
        aliases.pop(key, None)
    current = roster_identity.current_rosters(weekly, season, week)
    if "espn_id" in current:
        for row in current[["espn_id", "player_id"]].dropna().itertuples(index=False):
            key = espn_live._norm_espn_id(row.espn_id)
            if key in mapped and mapped[key] != row.player_id:
                mapped.pop(key)
                aliases.pop(key, None)
    return mapped, aliases


# ESPN uses narrower labels than weekly nflverse rosters for these positions.
_POSITION_GROUP = {
    **dict.fromkeys(("CB", "S", "FS", "SS", "SAF"), "DB"),
    **dict.fromkeys(("DE", "DT", "NT"), "DL"),
    **dict.fromkeys(("OT", "OG", "C", "T", "G", "LT", "RT", "LG", "RG"), "OL"),
    **dict.fromkeys(("ILB", "OLB", "MLB"), "LB"),
    "FB": "RB",
    "HB": "RB",
}


def _directory_ids(directory, weekly, crosswalk, season, week):
    """Fill directory identities only. Never infer eligibility from a weekly ID.

    Require a one-to-one ESPN/GSIS binding across both sources before matching
    this week's team, position and DOB. If a player has conflicting assignments,
    even on a different team, keep the identity unknown.
    """
    current = roster_identity.current_rosters(weekly, season, week)
    if current.empty or not {"espn_id", "birth_date"}.issubset(current):
        return
    current["espn_id"] = current["espn_id"].map(espn_live._norm_espn_id)
    primary = crosswalk[["espn_id", "gsis_id"]].rename(columns={"gsis_id": "player_id"})
    primary["espn_id"] = primary["espn_id"].map(espn_live._norm_espn_id)
    pairs = pd.concat([current[["espn_id", "player_id"]], primary]).dropna().drop_duplicates()
    ambiguous = pairs.duplicated("espn_id", keep=False) | pairs.duplicated("player_id", keep=False)
    current = current.loc[
        current["espn_id"].isin(pairs.loc[~ambiguous, "espn_id"])
        & current["espn_id"].str.fullmatch(r"[1-9]\d*", na=False)
        & ~current["player_id"].isin(directory["player_id"])
    ].copy()
    if current.empty:
        return
    pending = directory.loc[directory["player_id"].isna()].copy()
    for frame in (current, pending):
        frame["birth_date"] = pd.to_datetime(
            frame["birth_date"], utc=True, errors="coerce", format="mixed"
        ).dt.normalize()
        frame["position"] = frame["position"].replace(_POSITION_GROUP)
    keys = ["espn_id", "team", "position", "birth_date"]
    reference = current[[*keys, "player_id"]].drop_duplicates()
    unique = reference.loc[~reference["espn_id"].duplicated(keep=False)].dropna()
    matched = pending[keys].merge(unique, on=keys, validate="one_to_one")
    lookup = matched.set_index("espn_id")["player_id"]
    directory["player_id"] = directory["player_id"].fillna(directory["espn_id"].map(lookup))


def _enrich(directory, active, mapped, depth, injuries, inactives):
    directory["player_id"] = directory["espn_id"].map(mapped)
    if directory["player_id"].dropna().duplicated().any():
        raise ValueError("Conflicting GSIS assignments in league roster")
    directory["modeled_roster_member"] = directory["espn_id"].isin(active["espn_id"])
    role = ["team", "position", "espn_id"]
    rank = depth.groupby(role)["depth_rank"].min()
    directory["depth_rank"] = rank.reindex(pd.MultiIndex.from_frame(directory[role])).to_numpy(
        dtype=float
    )
    # Report the most restrictive designation, including suspensions (vacancy
    # without a medical score). A missing report is never called "healthy".
    worst = {}
    for row in injuries.itertuples(index=False):
        vacancy, score = espn_live._INJURY_STATUS[row.status.lower()]
        priority = 0 if vacancy == "Out" else score if score is not None else 1
        if row.espn_id not in worst or priority < worst[row.espn_id][0]:
            worst[row.espn_id] = (priority, row.status)
    directory["injury_status"] = directory["espn_id"].map({k: v[1] for k, v in worst.items()})
    directory["inactive"] = pd.Series(pd.NA, index=directory.index, dtype="boolean")
    # The NFL article adapter resolves only modeled positions. A missing
    # athlete on an incomplete list is unknown, even for a covered team.
    if inactives.metadata["status"] == "available":
        covered = directory["team"].isin(inactives.metadata["covered_teams"])
        directory.loc[covered & directory["modeled_roster_member"], "inactive"] = False
    directory.loc[directory["player_id"].isin(inactives.inactive_ids), "inactive"] = True


def collect(season: int, week: int) -> tuple[dict[str, pd.DataFrame], dict]:
    """Build a replayable live bundle without opening or changing historical inputs."""
    with live_provider_sources():
        return _collect(season, week)


def _scheduled_metadata(active, teams):
    """Keep omissions on byes or completed games out of forecast quality warnings."""
    source = active.attrs["source_metadata"]
    unresolved = [p for p in source["unresolved_players"] if p["recent_team"] in teams]
    excluded = [p for p in source["verified_exclusions"] if p["team"] in teams]
    scheduled = active.loc[active["recent_team"].isin(teams)]
    return {
        **source,
        "status": "partial" if unresolved else "available",
        "parsed_players": len(scheduled) + len(unresolved) + len(excluded),
        "mapped_players": len(scheduled),
        "recovered_players": int(scheduled["espn_id"].isin(active.attrs["recovered_ids"]).sum()),
        "unresolved_players": unresolved,
        "verified_exclusions": excluded,
        "verified_activations": [p for p in source["verified_activations"] if p["team"] in teams],
        "covered_teams": sorted(teams),
    }


def _collect(season, week):
    as_of = datetime.now(UTC).isoformat()
    slate, schedule = espn_live.fetch_slate(season, week)
    if slate.empty or schedule.empty:
        raise ValueError("Cannot bind a roster release to an empty slate")
    raw = {"teams": espn_live._get_json(f"{espn_live._ESPN_BASE}/teams?limit=100")}
    teams = _teams(raw["teams"])
    scheduled = dict(zip(slate["team_id"], slate["recent_team"], strict=True))
    if not scheduled.items() <= teams.items():
        raise ValueError("Scheduled teams disagree with the ESPN team index")

    def fetch(tid):
        return tid, espn_live._get_json(f"{espn_live._ESPN_BASE}/teams/{tid}/roster")

    raw["rosters"] = dict(espn_live._fetch_teams(teams, fetch))
    directory = _directory(teams, raw["rosters"])
    directory["season"], directory["week"] = season, week
    weekly = nfl_source.rosters_weekly([season])
    seasonal = nfl_source.rosters([season])
    crosswalk = nfl_source.player_ids()
    # Snap reconciliation can need additional name variants even when the ID
    # crosswalk is complete. Capture the loader's exact columns in isolation.
    with TemporaryDirectory(prefix="ff-live-names-") as cache, live_source_cache(cache):
        player_metadata = load_player_metadata(cache)
    # The historical loader treats invalid caches as a request to fetch live.
    # Reject malformed inputs before they can enter an otherwise pinned release.
    required = {"season", "team", "player_id", "position"}
    if (
        not required.issubset(seasonal)
        or not (required | {"week", "status", "game_type"}).issubset(weekly)
        or not {"gsis_id", "display_name", "last_name"}.issubset(player_metadata)
        or player_metadata[["gsis_id", "display_name", "last_name"]].dropna().empty
        or not {"espn_id", "gsis_id", "pfr_id"}.issubset(crosswalk)
        or any(frame.empty or not frame["season"].eq(season).all() for frame in (seasonal, weekly))
    ):
        raise ValueError("Missing or incompatible nflverse roster inputs")
    mapped, aliases = _id_maps(crosswalk, weekly, season, week)
    if not mapped:
        raise ValueError("No usable ESPN player ID crosswalk for the roster release")
    active = espn_live.fetch_active_rosters(
        teams,
        include_kickers=True,
        season=season,
        week=week,
        rosters_df=weekly,
        official_roster_verifier=OfficialRosterVerifier(season, week),
        payloads=raw["rosters"],
        id_maps=(mapped, aliases),
    )
    if active.empty or set(active["recent_team"]) != set(teams.values()):
        raise ValueError("No verified active roster for one or more teams")
    mapped.update(active.attrs["recovered_ids"])
    roster_meta = active.attrs["source_metadata"]
    roster_meta["weekly_reference_available"] = bool(roster_meta["identity_reference_rows"])
    scheduled_meta = _scheduled_metadata(active, set(scheduled.values()))
    active.attrs.clear()
    charts, team_chart_ranks = espn_live.capture_depth_charts(
        season, teams, week=week, roster=active, rosters_df=weekly, id_map=mapped
    )
    depth_fetched_at = datetime.now(UTC).isoformat()
    raw["depth_charts"] = {tid: payload for tid, (_, payload, _) in charts.items()}
    depth = pd.DataFrame(
        [
            (
                teams[tid],
                entry["espn_id"],
                entry["position"],
                float(min(entry["order"], espn_live._MAX_DEPTH_RANK)),
                year,
            )
            for tid, (year, _, entries) in charts.items()
            if year == season
            for entry in entries
        ],
        columns=_DEPTH_COLUMNS,
    )
    depth["player_id"] = depth["espn_id"].map(mapped)
    raw["injuries"] = espn_live._get_json(f"{espn_live._ESPN_BASE}/injuries")
    injury_report = espn_live.fetch_injury_report(
        season, week, scheduled, id_map=mapped, payload=raw["injuries"]
    )
    injuries = pd.DataFrame(espn_live._parse_injuries(raw["injuries"]), columns=_INJURY_COLUMNS)
    injuries["player_id"] = injuries["espn_id"].map(mapped)
    inactives = official_inactives.fetch_official_inactives(
        season,
        week,
        active.loc[active["recent_team"].isin(scheduled.values())],
        scheduled_teams=set(scheduled.values()),
        rosters_df=weekly,
        schedule_rows=schedule,
    )
    _enrich(directory, active, mapped, depth, injuries, inactives)
    missing = int(directory["player_id"].isna().sum())
    _directory_ids(directory, weekly, crosswalk, season, week)
    unresolved = int(directory["player_id"].isna().sum())
    roster_meta["directory_coverage"] = {
        "players": len(directory),
        "weekly_recovered": missing - unresolved,
        "unresolved": unresolved,
    }
    tables = {
        "rosters": directory,
        "players": directory[["espn_id", "player_id", "name", "birth_date", "position"]].copy(),
        "player_ids": pd.DataFrame(sorted(mapped.items()), columns=["espn_id", "player_id"]),
        "weekly_rosters": weekly,
        "seasonal_rosters": seasonal,
        "crosswalk": crosswalk,
        "player_metadata": player_metadata,
        "active_rosters": active,
        "depth_charts": depth,
        "injuries": injuries,
        "inactives": inactives.rows,
    }
    for frame in tables.values():
        frame.attrs.clear()
    period = {"season": season, "week": week}
    sources = {
        "roster": {"provider": "ESPN", **roster_meta, "covered_teams": sorted(teams.values())},
        "scheduled_roster": {"provider": "ESPN", **scheduled_meta},
        "injuries": injury_report.metadata,
        "inactives": inactives.metadata,
        "depth_charts": {
            "provider": "ESPN + team depth charts" if team_chart_ranks else "ESPN",
            "team_chart_ranks": team_chart_ranks,
            "fetched_at": depth_fetched_at,
            "status": upcoming_status.coverage(depth["team"].nunique(), len(teams))["status"],
            "covered_teams": sorted(set(depth["team"])),
            "missing_teams": sorted(set(teams.values()) - set(depth["team"])),
        },
    }
    for table in (
        "weekly_rosters",
        "seasonal_rosters",
        "crosswalk",
        "player_metadata",
        "player_ids",
    ):
        sources[table] = SourceResult.capture(
            tables[table],
            provider="nflverse" if table != "player_ids" else "nflverse + ESPN",
            effective_period=period,
        ).metadata()
    return tables, {
        **period,
        "as_of": as_of,
        "sources": sources,
        "raw": raw,
        "scheduled_teams": sorted(scheduled.values()),
        "games": _games(schedule),
    }


@dataclass
class ForecastRoster:
    active: pd.DataFrame
    weekly: pd.DataFrame
    ids: dict[str, str]
    roster_source: dict
    injuries: espn_live.InjuryReport
    inactives: official_inactives.InactivesReport
    ranks: dict[str, float]
    observed_depth: dict[tuple[str, str, str], float]
    source_times: dict[str, str]
    release_id: str
    as_of: str
    tables: dict[str, pd.DataFrame]
    depth_metadata: dict = field(default_factory=dict)


def _check_weekly_eligibility(active, weekly, season, week):
    """An older release may have accepted a primary ID despite a reserve designation."""
    current = roster_identity.current_rosters(weekly, season, week)
    if current.empty:
        # The live adapter explicitly discloses a wholly unpublished week.
        return
    checked = active.merge(
        current.reindex(columns=["player_id", "team", "position", "status", "espn_id"]),
        on="player_id",
        how="left",
        suffixes=("", "_weekly"),
        validate="one_to_many",
    )
    explicit = checked["espn_id_weekly"].map(espn_live._norm_espn_id)
    eligible = (
        checked["status"].eq("ACT")
        & checked["team"].eq(checked["recent_team"])
        & checked["position_weekly"].eq(checked["position"])
        & (explicit.isna() | explicit.eq(checked["espn_id"]))
    )
    if not eligible.fillna(False).all():
        raise ValueError("Roster release conflicts with current weekly eligibility")


def for_forecast(season, week, slate, schedule, now) -> ForecastRoster | None:
    """Read a single verified release. Active mode never reverts to live calls."""
    mode = os.getenv("FF_ROSTER_MODE", "").strip() or "off"
    if mode in {"off", "shadow"}:
        return None
    if mode != "active":
        raise ValueError("Unknown FF_ROSTER_MODE")
    from src.artifacts.roster_release import load_frames

    bucket = os.getenv("FF_ROSTER_BUCKET") or os.getenv("FF_MODEL_S3_BUCKET")
    if not bucket:
        raise ValueError("Active roster consumption requires an S3 bucket")
    tables, meta = load_frames(
        boto3.client("s3"),
        bucket,
        os.getenv("FF_ROSTER_RELEASE") or None,
        names={
            "active_rosters",
            "weekly_rosters",
            "seasonal_rosters",
            "crosswalk",
            "player_metadata",
            "player_ids",
            "depth_charts",
            "injuries",
            "inactives",
        },
    )
    sources = meta["sources"]
    teams = set(slate["recent_team"])
    if (meta["season"], meta["week"]) != (season, week) or (
        set(meta["scheduled_teams"]) != teams or meta["games"] != _games(schedule)
    ):
        raise ValueError("Roster release does not match the forecast slate")
    injuries = sources["injuries"]
    if (
        injuries["status"] != "available"
        or not teams.issubset(injuries["covered_teams"])
        or (injuries["season"], injuries["week"]) != (season, week)
        or upcoming_status.freshness({"generated_at": meta["as_of"], "sources": sources}, now=now)[
            "status"
        ]
        != "fresh"
    ):
        raise ValueError("Stale or incomplete roster release")
    inactive_meta = sources["inactives"]
    fetched = pd.Timestamp(inactive_meta["fetched_at"])
    deadlines = pd.to_datetime(schedule["kickoff"], utc=True) - pd.Timedelta(minutes=90)
    if ((deadlines > fetched) & (deadlines <= now)).any():
        raise ValueError("Roster release predates a gameday inactive deadline")
    active = tables["active_rosters"]
    active = active.loc[active["recent_team"].isin(teams)].copy()
    bridge = tables["player_ids"].set_index("espn_id")["player_id"]
    if not bridge.index.is_unique:
        raise ValueError("Ambiguous ESPN roster identities")
    ids = bridge.to_dict()
    if set(active["recent_team"]) != teams or not active["espn_id"].map(ids).equals(
        active["player_id"]
    ):
        raise ValueError("Roster identities or scheduled team coverage disagree")
    _check_weekly_eligibility(active, tables["weekly_rosters"], season, week)
    vacancies, statuses = espn_live._injury_features(
        tables["injuries"].to_dict("records"), season, week, ids
    )
    inactive_rows = tables["inactives"]
    # Old releases can contain a prior-season chart. Never let it establish a
    # current role, even if the player is still on the same team.
    depth = tables["depth_charts"]
    role = ["team", "position", "player_id", "espn_id"]
    depth = depth.loc[depth["source_season"].eq(season)].merge(
        active.rename(columns={"recent_team": "team"})[role], on=role, validate="many_to_one"
    )
    # Keep pre-exclusion ranks for the evidence archive. Only projected skill
    # players should contribute to model inputs and coverage measurements.
    observed = depth.groupby(["team", "position", "player_id"])["depth_rank"].min().to_dict()
    out = set(vacancies.loc[vacancies["report_status"].eq("Out"), "gsis_id"])
    inactive_ids = set(inactive_rows["player_id"])
    eligible = active.loc[~active["player_id"].isin(out | inactive_ids)]
    depth_metadata = {"fetched_at": sources["depth_charts"]["fetched_at"]}
    ranks = espn_live.depth_chart_ranks(
        season,
        dict(zip(slate["team_id"], slate["recent_team"], strict=True)),
        observed,
        roster=eligible,
        metadata=depth_metadata,
        team_chart_ranks=sources["depth_charts"].get("team_chart_ranks"),
    )
    return ForecastRoster(
        active,
        tables["weekly_rosters"],
        ids,
        dict(sources["scheduled_roster"]),
        espn_live.InjuryReport(vacancies, statuses, injuries),
        official_inactives.InactivesReport(inactive_ids, inactive_rows, inactive_meta),
        ranks,
        observed,
        {
            "roster": sources["roster"]["fetched_at"],
            "injuries": injuries["fetched_at"],
            "inactives": inactive_meta["fetched_at"],
            "depth": sources["depth_charts"]["fetched_at"],
        },
        meta["release_id"],
        meta["as_of"],
        tables,
        depth_metadata,
    )
