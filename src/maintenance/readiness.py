"""Per-source publication expectations and observed schema/coverage checks."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path

from src.contracts.api import POSITIONS
from src.contracts.upcoming_status import due_inactive_teams, team_kickoffs
from src.maintenance.storage import timestamp

_NIGHTLY = "Nightly after completed games; recheck Thursday for NFL stat corrections"
POLICIES = {
    "player_stats": (
        _NIGHTLY,
        "weekly_[0-9]*.parquet",
        ("player_id", "season", "week", "recent_team"),
    ),
    "team_stats": (_NIGHTLY, "team_stats_*.parquet", ("season", "week", "team")),
    "pbp": (_NIGHTLY, "redzone_pbp_*.parquet", ("player_id", "season", "week")),
    "rosters": (
        "Daily, normally after 07:00 UTC",
        "rosters_[0-9]*.parquet",
        ("player_id", "season", "team"),
    ),
    "weekly_rosters": (
        "Daily, normally after 07:00 UTC",
        "rosters_weekly_*.parquet",
        ("player_id", "season", "week", "team"),
    ),
    "snap_counts": (
        "Provider-dependent; nflverse checks at 00/06/12/18 UTC",
        "snap_counts_*.parquet",
        ("season", "week", "team", "pfr_player_id"),
    ),
    "depth_charts": (
        "Daily, normally after 07:00 UTC; timestamped source since 2025",
        "depth_charts_*.parquet",
        ("gsis_id", "season", "week"),
    ),
    "injuries": (
        "Historical archive; live reports use ESPN/NFL.com below",
        "injuries_*.parquet",
        ("gsis_id", "season", "week"),
    ),
    "qbr": (
        "After completed games; live unqualified appearances may require ESPN recovery",
        "qbr_weekly_*.parquet",
        ("player_id", "season", "week", "qbr_total"),
    ),
    "contracts": (
        "Provider updates following signings; check daily for revisions",
        "contracts_*.parquet",
        ("player_id", "season"),
    ),
    "players": (
        "Provider identity updates; check daily",
        "player_metadata_*.parquet",
        ("gsis_id", "display_name"),
    ),
    "player_ids": (
        "Provider identity crosswalk updates; check daily",
        "player_id_bridge_*.parquet",
        ("gsis_id", "pfr_id"),
    ),
    "opportunity": (
        "Provider-dependent after games; unpublished live seasons remain unavailable",
        "ff_opportunity_*.parquet",
        ("player_id", "season", "week", "pass_yards_gained_exp"),
    ),
    "schedules": (
        "Approximately every five minutes during the season",
        "schedules_*.parquet",
        ("season", "week", "game_type", "home_team", "away_team", "home_score", "away_score"),
    ),
}


def policy(name):
    publication, _, columns = POLICIES[name]
    return {"publication_expectation": publication, "required_archive_columns": list(columns)}


def _team_keys(frame, column):
    # Reuse the production identity bridge's relocation/gamebook normalization.
    from src.data.identity import _TEAM_CODES

    values = frame[["season", "week", column]].dropna().copy()
    values[column] = values[column].replace(_TEAM_CODES)
    return set(values.itertuples(index=False, name=None))


def _unused_player_metadata(raw: Path, bridge: str) -> bool:
    """Trust an omitted name fallback only in a verified, matching release.

    seal_inputs replays the loader with fetches forbidden. If it needed the
    name variants, the metadata parquet had to be in that release. Hydration
    commits the release ID only after verifying every declared file.
    """
    from src.artifacts.storage import content_id, file_digest
    from src.data import release

    try:
        marker = json.loads((raw / ".release.json").read_bytes())
        seal = json.loads((raw.parent / "splits" / release.SEAL_NAME).read_bytes())
        files = seal["files"]
        root = Path(__file__).resolve().parents[2]
        if (
            marker["release_id"] != content_id(seal)
            or seal["schema_version"] != release.SCHEMA_VERSION
            or not isinstance(files, dict)
            or not all(f"splits/{name}" in files for name in release.SPLIT_NAMES)
            or seal["data_producer_sha256"]
            != release.producer_fingerprint(release.data_producer_hashes(root))
        ):
            return False
        identities = {
            name: info
            for name, info in files.items()
            if name.startswith(("raw/player_id_bridge_", "raw/player_metadata_"))
        }
        path = raw / bridge
        return identities == {
            f"raw/{bridge}": {"sha256": file_digest(path), "bytes": path.stat().st_size}
        }
    except (OSError, ValueError, KeyError, TypeError):
        return False


def archive_checks(raw_dir, seasons=None):
    """Inspect the pinned files actually consumed, never infer coverage from mtimes."""
    import pandas as pd
    import pyarrow.parquet as pq

    from src.config import SEASONS
    from src.data.identity import valid_player_ids

    expected_seasons = set(SEASONS if seasons is None else seasons)
    checks, frames = {}, {}
    for name, (_, pattern, required) in POLICIES.items():
        candidates = sorted(Path(raw_dir).glob(pattern))
        item = {**policy(name), "scope": "pinned_historical_archive", "readiness": "blocked"}
        checks[name] = item
        if len(candidates) != 1:
            item["schema"] = {"status": "missing_or_ambiguous", "matching_files": len(candidates)}
            continue
        try:
            file = pq.ParquetFile(candidates[0])
            columns = set(file.schema.names)
            missing = sorted(set(required) - columns)
            item["schema"] = {
                "status": "incompatible" if missing else "valid",
                "missing_columns": missing,
            }
            item["file"] = candidates[0].name
            item["coverage"] = {"rows": file.metadata.num_rows}
            if missing or not file.metadata.num_rows:
                continue
            if name in {"players", "player_ids"}:
                identities = file.read(columns=list(required)).to_pandas()
                if not all(pd.api.types.is_string_dtype(identities[c]) for c in required):
                    item["schema"]["status"] = "incompatible"
                    continue
                usable = valid_player_ids(identities["gsis_id"]) & valid_player_ids(
                    identities[required[1]]
                )
                item["coverage"]["usable_pairs"] = int(usable.sum())
                if not usable.any():
                    continue
            selected = sorted(
                columns
                & {
                    "season",
                    "week",
                    "team",
                    "recent_team",
                    "game_type",
                    "season_type",
                    "home_team",
                    "away_team",
                    "home_score",
                    "away_score",
                }
            )
            frame = file.read(columns=selected).to_pandas()
            frames[name] = frame
            absent = []
            if "season" in frame:
                present = set(pd.to_numeric(frame.season, errors="coerce").dropna().astype(int))
                # 2012 snap counts are explicitly absent upstream (ADR-0026).
                required_years = expected_seasons - ({2012} if name == "snap_counts" else set())
                absent = sorted(required_years - present)
                item["coverage"].update(
                    seasons_present=sorted(present), missing_required_seasons=absent
                )
                if "week" in frame and present:
                    latest = frame[frame.season == max(present)]
                    item["coverage"]["latest_observed_week"] = (
                        int(latest.week.max()) if latest.week.notna().any() else None
                    )
            item["readiness"] = "blocked" if absent else "ready"
        except Exception as error:
            item["schema"] = {"status": "unreadable", "error": str(error)[:200]}
    players = checks["players"]
    bridge = checks["player_ids"]
    if (
        players["schema"].get("matching_files") == 0
        and bridge["readiness"] == "ready"
        and _unused_player_metadata(Path(raw_dir), bridge["file"])
    ):
        players["schema"] = {"status": "not_needed", "matching_files": 0}
        players["readiness"] = "not_needed"
        players["reason"] = "Pinned release replay did not require fallback player names"
    schedule = frames.get("schedules")
    if schedule is not None:
        played = schedule[
            schedule.game_type.eq("REG") & schedule.home_score.notna() & schedule.away_score.notna()
        ]
        expected_games = _team_keys(played, "home_team") | _team_keys(played, "away_team")
        for name, team in [("player_stats", "recent_team"), ("team_stats", "team")]:
            frame = frames.get(name)
            if frame is None:
                continue
            if "season_type" in frame:
                frame = frame[frame.season_type.eq("REG")]
            missing_games = expected_games - _team_keys(frame, team)
            checks[name]["coverage"].update(
                expected_team_games=len(expected_games),
                missing_team_games=len(missing_games),
                missing_game_sample=[list(k) for k in sorted(missing_games)[:8]],
            )
            if missing_games:
                checks[name]["readiness"] = "blocked"
    return checks


def _team_list(value):
    return isinstance(value, list) and all(isinstance(team, str) and team for team in value)


def _count(value):
    return type(value) is int and value >= 0


def _inactive_check(source, teams, kickoffs, now):
    """Recheck the deadline even if no lists were due when the builder ran."""
    due = due_inactive_teams(kickoffs, now) & teams
    status = source.get("status")
    valid = (
        status in ("available", "partial", "unavailable", "not_needed", "not_posted")
        and _team_list(source.get("covered_teams"))
        and _team_list(source.get("missing_teams", []))
    )
    missing = set(due)
    if valid:
        missing.difference_update(source["covered_teams"])
        missing.update(source.get("missing_teams", []))
    unknown = teams - kickoffs.keys()
    if not valid or status == "unavailable":
        state = "unavailable"
    elif missing or unknown or status == "partial":
        state = "partial"
    elif not due:
        state = "not_needed"
    else:
        state = "ready"
    return {
        "publication_expectation": "Official inactive lists for each team 90 minutes before kickoff",
        "required": False,
        "schema": {"status": "valid" if valid else "incompatible"},
        "coverage": {
            "due_teams": sorted(due),
            "missing_teams": sorted(missing),
            "unknown_kickoff_teams": sorted(unknown),
        },
        "readiness": state,
    }


def _context_check(name, source, teams, season):
    """Use the builder's projected-player denominator, not the entire OTC feed."""
    status = source.get("status")
    if name == "depth":
        expectation = "Current-season depth ranks for projected skill players"
        missing_teams = source.get("missing_teams", [])
        valid = _team_list(missing_teams) and _team_list(source.get("covered_teams"))
        if valid:
            missing_teams = sorted(set(missing_teams) | (teams - set(source["covered_teams"])))
        coverage = {
            "missing_teams": missing_teams,
            "mapped_players": source.get("mapped_players"),
            "missing_players": source.get("missing_players"),
        }
        valid = valid and _count(coverage["mapped_players"])
        current = source.get("season") == season
    else:
        expectation = "Current-season contracts for projected skill players"
        coverage = source.get("coverage")
        coverage = coverage if isinstance(coverage, dict) else {}
        valid = _count(coverage.get("projected_players"))
        period = source.get("effective_period")
        current = isinstance(period, dict) and period.get("season") == season
    valid = (
        valid
        and _count(coverage.get("missing_players"))
        and status in ("available", "partial", "empty", "unavailable")
    )
    if not valid or not current or status in ("unavailable", "empty"):
        state = "unavailable"
    elif (
        coverage["missing_players"]
        or coverage.get("missing_teams")
        or (name == "depth" and status == "partial")
    ):
        state = "partial"
    else:
        state = "ready"
    return {
        "publication_expectation": expectation,
        "required": False,
        "schema": {"status": "valid" if valid else "incompatible"},
        "coverage": {**coverage, "wrong_season": not current},
        "readiness": state,
    }


def live_checks(payload, *, now=None):
    """Validate fetched feed metadata and expert rows from this actual inference run."""
    now = now or datetime.now(UTC)
    if payload.get("available") is False and payload.get("reason") == "offseason":
        return {
            name: {"readiness": "not_needed", "reason": "verified_offseason"}
            for name in (
                "roster",
                "injuries",
                "depth",
                "contracts",
                "inactives",
                "practice",
                "weather",
                "qbr",
                "snap_counts",
                "opportunity",
                "redzone",
                "espn",
                "rotowire",
                "nflcom",
            )
        }
    sources = payload.get("sources", {})
    rows = payload.get("scoring", {}).get("ppr", [])
    raw_teams = (sources.get("roster") or {}).get("covered_teams", [])
    kickoffs = team_kickoffs(payload)
    teams = set(raw_teams) if _team_list(raw_teams) else set()
    teams.update(kickoffs)
    teams.update(r["team"] for r in rows if isinstance(r.get("team"), str) and r["team"])
    checks = {
        name: _context_check(name, sources.get(name) or {}, teams, payload.get("season"))
        for name in ("depth", "contracts")
    }
    checks["inactives"] = _inactive_check(sources.get("inactives") or {}, teams, kickoffs, now)
    for name, expectation, fields, critical in [
        (
            "roster",
            "Current active roster for every scheduled team",
            ("covered_teams", "fetched_at"),
            True,
        ),
        (
            "injuries",
            "Current week, every scheduled team, source age <= four hours",
            ("covered_teams", "source_updated_at", "season", "week"),
            True,
        ),
        (
            "practice",
            "Game-relative official practice reports; missing reports remain unknown",
            ("known_players", "unknown_players"),
            False,
        ),
        (
            "weather",
            "Current kickoff forecast or verified covered venue",
            ("coverage", "games"),
            False,
        ),
    ]:
        source = sources.get(name) or {}
        missing = [f for f in fields if f not in source]
        item = {
            "publication_expectation": expectation,
            "schema": {"status": "incompatible" if missing else "valid", "missing_fields": missing},
            "coverage": {},
            "readiness": "ready",
            "required": critical,
        }
        checks[name] = item
        if missing:
            item["readiness"] = "blocked" if critical else "unavailable"
            continue
        if name in {"roster", "injuries"}:
            valid = _team_list(source["covered_teams"])
        elif name == "practice":
            valid = all(_count(source[k]) for k in fields) and _team_list(
                source.get("invalid_teams", [])
            )
        else:
            valid = (
                isinstance(source["coverage"], dict)
                and type(source["games"]) is int
                and source["games"] >= 0
                and all(type(v) is int and v >= 0 for v in source["coverage"].values())
            )
        if not valid:
            item["schema"]["status"] = "incompatible"
            item["readiness"] = "blocked" if critical else "unavailable"
            continue
        if name in {"roster", "injuries"}:
            missing_teams = teams - set(source["covered_teams"])
            item["coverage"] = {
                "expected_teams": len(teams),
                "observed_teams": len(source["covered_teams"]),
                "missing_teams": sorted(missing_teams),
            }
            try:
                age = (
                    now
                    - timestamp(source["source_updated_at" if name == "injuries" else "fetched_at"])
                ).total_seconds()
            except (ValueError, TypeError, AttributeError):
                item["schema"]["status"] = "incompatible"
                item["readiness"] = "blocked"
                continue
            item["age_seconds"] = max(0, int(age))
            if name == "roster":
                unresolved = source.get("unresolved_players", [])
                verified = source.get("weekly_reference_available")
                item["coverage"].update(
                    weekly_reference_available=verified,
                    unresolved_players=len(unresolved) if isinstance(unresolved, list) else None,
                )
                if verified is not True or unresolved != [] or source.get("status") == "partial":
                    item["readiness"] = "partial"
            else:
                unmapped = source.get("unmapped_players", 0)
                item["coverage"]["unmapped_players"] = unmapped
                if unmapped or not _count(unmapped):
                    item["readiness"] = "partial"
            if (
                missing_teams
                or not teams
                or not -300 <= age <= 4 * 3600
                or source.get("status") in ("unavailable", "empty")
            ):
                item["readiness"] = "blocked"
            if name == "injuries" and any(source[k] != payload.get(k) for k in ("season", "week")):
                item["readiness"] = "blocked"
                item["coverage"]["wrong_slate"] = True
        elif name == "practice":
            item["coverage"] = {k: source[k] for k in fields}
            item["coverage"]["invalid_teams"] = source.get("invalid_teams", [])
            if source["unknown_players"] or source.get("invalid_teams"):
                item["readiness"] = "partial"
        else:
            item["coverage"] = {"expected_games": source["games"], "by_status": source["coverage"]}
            good = sum(source["coverage"].get(k, 0) for k in ("forecast", "covered_venue"))
            item["readiness"] = "partial" if good < source["games"] else "ready"
    history = sources.get("history", {})
    for name, key in [
        ("qbr", "qbr"),
        ("snap_counts", "snap_counts"),
        ("opportunity", "ff_opportunity"),
        ("redzone", "redzone"),
    ]:
        coverage = history.get("coverage", {}).get(key)
        item = {
            "publication_expectation": "After provider publishes completed-game data",
            "required": False,
            "schema": {
                "status": "not_needed" if not history.get("completed_games") else "unavailable"
            },
            "coverage": coverage or {},
            "readiness": "not_needed" if not history.get("completed_games") else "unavailable",
        }
        if coverage:
            valid = isinstance(coverage, dict) and all(
                _count(coverage.get(k)) for k in ("expected", "observed")
            )
            if valid and name == "redzone":
                valid = (
                    coverage["observed"] <= coverage["expected"] == history.get("completed_games")
                )
            item["schema"] = {"status": "valid" if valid else "incompatible"}
            if valid:
                if not coverage["expected"]:
                    item["readiness"] = "not_needed"
                else:
                    item["readiness"] = (
                        "ready"
                        if coverage["observed"] >= coverage["expected"]
                        else "upstream_pending"
                    )
        checks[name] = item
    for name in ("espn", "rotowire", "nflcom"):
        provider = sources.get("experts", {}).get(name, {})
        historical = name == "nflcom" and provider.get("status") == "historical_only"
        supported = set(POSITIONS)
        if name == "nflcom":
            supported.discard("DST")
        eligible = [] if historical else [r for r in rows if r.get("position") in supported]
        observed = [
            r
            for r in eligible
            if type(r.get(name + "_pred")) in (int, float) and math.isfinite(r[name + "_pred"])
        ]
        invalid_rows = any(
            r.get(name + "_pred") is not None
            and (
                type(r[name + "_pred"]) not in (int, float) or not math.isfinite(r[name + "_pred"])
            )
            for r in eligible
        )
        positions = sorted({r["position"] for r in observed})
        missing_positions = sorted({r["position"] for r in eligible} - set(positions))
        # A team can roster two kickers. Only one of them needs a forecast.
        missing_teams = {}
        for pos in ("K", "DST"):
            expected = {r["team"] for r in eligible if r["position"] == pos and r.get("team")}
            covered = {r["team"] for r in observed if r["position"] == pos and r.get("team")}
            if expected - covered:
                missing_teams[pos] = sorted(expected - covered)
        valid = isinstance(provider.get("status"), str) and not invalid_rows
        checks[name] = {
            "publication_expectation": "Current pregame projections, provider-dependent updates",
            "required": False,
            "schema": {"status": "valid" if valid else "incompatible"},
            "coverage": {
                "eligible_roster_rows": len(eligible),
                "projected_rows": len(observed),
                "positions": positions,
                "missing_positions": missing_positions,
                "missing_teams": missing_teams,
            },
            "readiness": "not_needed"
            if historical
            else "unavailable"
            if not valid or not observed or provider.get("status") in ("unavailable", "empty")
            else "partial"
            if missing_positions or missing_teams
            else "ready",
        }
        if historical:
            checks[name]["archive_through_season"] = provider.get("verified_archive_through_season")
    return checks


def complete_report(index_report, raw_dir, *, payload=None, seasons=None):
    archive = archive_checks(raw_dir, seasons)
    live = live_checks(payload) if payload is not None else {}
    blocked = any(c["readiness"] == "blocked" for c in (*archive.values(), *live.values()))
    degraded = any(c["readiness"] not in {"ready", "not_needed"} for c in live.values())
    return {
        **index_report,
        "archive_checks": archive,
        "live_checks": live,
        "readiness": "blocked" if blocked else "degraded" if degraded else "ready",
        "coverage_note": "Archive schema/seasons/completed-team-game coverage and this run's live/expert inputs are checked separately from upstream revision age.",
    }
