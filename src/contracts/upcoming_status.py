"""Freshness and source coverage for precomputed upcoming-week artifacts."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime, timedelta

MAX_ARTIFACT_AGE_SECONDS = 4 * 3600  # Warning threshold; stale rows stay available.


def freshness(payload: dict, *, now: datetime | None = None) -> dict:
    """Evaluate generation time at read time, never the S3 download timestamp."""
    now = now or datetime.now(UTC)
    age = None
    reason = None
    timestamps = [payload.get("generated_at")]
    if "inputs_fetched_at" in payload:
        timestamps.append(payload["inputs_fetched_at"])
    injury = (payload.get("sources") or {}).get("injuries") or {}
    if injury.get("status") == "available":
        timestamps.append(injury.get("source_updated_at"))
    for value in timestamps:
        try:
            timestamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            if timestamp.tzinfo is None:
                raise ValueError("timestamp requires a timezone")
            elapsed = int((now - timestamp).total_seconds())
            age = max(age, elapsed) if age is not None else elapsed
            if elapsed < -300:
                reason = "invalid_timestamp"
        except (TypeError, ValueError, OverflowError):
            reason = "missing_timestamp"
    if reason is None and age is not None and age > MAX_ARTIFACT_AGE_SECONDS:
        reason = "refresh_overdue"
    status = "stale" if reason else "fresh"
    if payload.get("available") is False:
        status = "unavailable"
    return {
        "status": status,
        "age_seconds": max(0, age) if age is not None else None,
        "max_age_seconds": MAX_ARTIFACT_AGE_SECONDS,
        "reason": reason or payload.get("reason"),
    }


def coverage(observed: int, expected: int) -> dict:
    """An existing file or one matched row does not establish complete coverage."""
    status = (
        "not_needed"
        if not expected
        else "unavailable"
        if not observed
        else "partial"
        if observed < expected
        else "available"
    )
    return {"status": status, "observed": int(observed), "expected": int(expected)}


def _weather_matchup(game: dict) -> str:
    # The schedule join preserves nflverse's season_week_away_home game ID.
    parts = str(game.get("game_id")).split("_")
    if len(parts) == 4 and parts[0].isdigit() and parts[1].isdigit():
        return f"{parts[2]} at {parts[3]}"
    return game.get("venue") or ""


def data_quality(sources: dict) -> dict:
    """User-facing disclosure, separate from artifact age and model availability."""
    if not sources:
        return {
            "status": "unknown",
            "issues": [
                {
                    "source": "coverage",
                    "message": "Source coverage is not recorded for this update.",
                }
            ],
        }
    issues = []
    roster = sources.get("roster") or {}
    if roster.get("weekly_reference_available") is False:
        issues.append(
            {
                "source": "weekly_roster",
                "message": "The weekly roster could not confirm reserve and inactive statuses.",
            }
        )
    unresolved = roster.get("unresolved_players") or []
    if unresolved:
        issues.append(
            {
                "source": "roster",
                "message": f"Some roster players are omitted because their identity or active eligibility could not be verified ({len(unresolved)} affected).",
            }
        )
    injuries = sources.get("injuries") or {}
    if injuries.get("status") != "available":
        issues.append(
            {
                "source": "injuries",
                "message": "Injury-report freshness has not been verified for this update.",
            }
        )
    if unmapped := injuries.get("unmapped_players"):
        issues.append(
            {
                "source": "injuries",
                "message": f"Injury reports for {unmapped} {'player' if unmapped == 1 else 'players'} could not be matched to player IDs.",
            }
        )
    depth = sources.get("depth") or {}
    if (
        depth.get("missing_players")
        or depth.get("missing_teams")
        or depth.get("status") == "unavailable"
    ):
        teams = ", ".join(depth.get("missing_teams") or [])
        missing = depth.get("missing_players")
        issues.append(
            {
                "source": "depth",
                "message": "Current depth chart coverage is incomplete."
                + (f" Missing teams include {teams}." if teams else "")
                + (
                    " One projected player lacks a verified current rank."
                    if missing == 1
                    else f" {missing} projected players lack a verified current rank."
                    if missing
                    else ""
                ),
            }
        )
    contracts = sources.get("contracts") or {}
    missing = (contracts.get("coverage") or {}).get("missing_players")
    if missing or contracts.get("status") in {"unavailable", "empty"}:
        issues.append(
            {
                "source": "contracts",
                "message": f"Current contract information is incomplete for {missing} projected {'player' if missing == 1 else 'players'}."
                if missing
                else "Current contract information is unavailable.",
            }
        )
    inactives = sources.get("inactives") or {}
    if inactives.get("status") in {"partial", "unavailable"} or inactives.get("missing_teams"):
        issues.append(
            {
                "source": "inactives",
                "message": "Some gameday inactive lists could not be verified. Projections may include late scratches.",
            }
        )
    history = sources.get("history") or {}
    labels = {
        "snap_counts": "Snap counts",
        "ff_opportunity": "Expected-opportunity statistics",
        "qbr": "Quarterback ratings",
        "redzone": "Red-zone statistics",
    }
    if history.get("completed_games", 0) and "coverage" not in history:
        issues.append(
            {
                "source": "history",
                "message": "Detailed coverage of recent game history is not recorded for this update.",
            }
        )
    for name, value in history.get("coverage", {}).items():
        if value["status"] not in ("available", "not_needed"):
            unit = "games" if name == "redzone" else "player-games"
            issues.append(
                {
                    "source": name,
                    "message": f"{labels.get(name, name)} cover {value['observed']} of {value['expected']} completed {unit}. Missing history uses the model's existing defaults.",
                }
            )
    practice = sources.get("practice") or {}
    practice_messages = []
    if invalid := practice.get("invalid_teams"):
        practice_messages.append(
            f"Official practice tables could not be verified for {', '.join(invalid)}."
        )
    if unknown := practice.get("unknown_players"):
        practice_messages.append(
            f"Practice participation is unknown for {unknown} players. Projections use the training average."
        )
    if practice_messages:
        issues.append({"source": "practice", "message": " ".join(practice_messages)})
    weather = sources.get("weather") or {}
    missing_weather = sum(
        count
        for name, count in weather.get("coverage", {}).items()
        if name not in ("forecast", "covered_venue")
    )
    if missing_weather:
        matchups = [
            _weather_matchup(game)
            for game in weather.get("by_game", [])
            if game.get("weather") == "unavailable"
        ]
        affected = (
            ", ".join(matchups)
            if len(matchups) == missing_weather and all(matchups)
            else (f"{missing_weather} {'game' if missing_weather == 1 else 'games'}")
        )
        issues.append(
            {
                "source": "weather",
                "message": f"Weather or roof status is uncertain for {affected}. Missing weather uses the model's existing defaults.",
            }
        )
    metadata = sources.get("player_metadata") or {}
    if metadata.get("missing_players", 0):
        issues.append(
            {
                "source": "player_metadata",
                "message": f"Age or rookie information is unavailable for {metadata['missing_players']} players.",
            }
        )
    for name, label in (("espn", "ESPN"), ("rotowire", "RotoWire"), ("nflcom", "NFL.com")):
        expert = (sources.get("experts") or {}).get(name, {})
        if expert.get("status") == "historical_only":
            continue
        # Providers need not project every backup. Flag a supported position
        # with no usable scores, without counting deliberate exclusions.
        missing_positions = sorted(
            {
                pos
                for positions in expert.get("coverage", {}).values()
                for pos, counts in positions.items()
                if counts.get("status") == "unavailable" and counts.get("expected")
            }
        )
        if expert.get("status") in {"unavailable", "empty"} or missing_positions:
            positions = f" for {', '.join(missing_positions)}" if missing_positions else ""
            issues.append(
                {"source": name, "message": f"{label} projections are unavailable{positions}."}
            )
    return {"status": "degraded" if issues else "complete", "issues": issues}


def team_kickoffs(payload: dict) -> dict[str, datetime]:
    """Resolve team kickoffs for explicit schedules and older weather records."""
    games = payload.get("games")
    legacy = games is None
    if legacy:
        # Older builds recorded canonical nflverse matchup IDs with kickoff
        # weather. Require both year and week to agree before using that ID.
        games = (payload.get("source_status") or {}).get("weather") or (
            (payload.get("sources") or {}).get("weather") or {}
        ).get("by_game")
    kickoffs = {}
    ambiguous = set()
    for game in games if isinstance(games, list) else ():
        if not isinstance(game, dict):
            continue
        if legacy:
            parts = str(game.get("game_id")).split("_")
            if len(parts) != 4 or parts[:2] != [
                str(payload.get("season")),
                str(payload.get("week")).zfill(2),
            ]:
                continue
            away, home = parts[2:]
        else:
            away, home = game.get("away_team"), game.get("home_team")
        if not all(isinstance(team, str) and team for team in (away, home)) or away == home:
            continue
        try:
            kickoff = datetime.fromisoformat(str(game.get("kickoff")).replace("Z", "+00:00"))
        except ValueError:
            continue
        if kickoff.tzinfo is None:
            continue
        for team in (home, away):
            if team in kickoffs:
                ambiguous.add(team)
            kickoffs[team] = kickoff
    return {team: start for team, start in kickoffs.items() if team not in ambiguous}


def due_inactive_teams(kickoffs: dict[str, datetime], now: datetime) -> set[str]:
    """Teams whose official lists are due for a game that has yet to start."""
    deadline = now + timedelta(minutes=90)
    return {team for team, kickoff in kickoffs.items() if now < kickoff <= deadline}


def apply_gameday_status(payload: dict, *, now: datetime | None = None) -> None:
    """Update a private response copy without changing the published forecast.

    An artifact can be younger than four hours and still predate the inactive
    deadline or kickoff. Leave unverifiable games visible with a warning.
    """
    now = now or datetime.now(UTC)
    sources = payload.get("sources") or {}
    payload["freshness"] = freshness(payload, now=now)
    quality = payload.get("data_quality") or {}
    # Keep producer-only warnings (including those from newer builders), but
    # re-evaluate recorded metadata for older snapshots during a rollout.
    if sources:
        recomputed = data_quality(sources)
        known = {issue["source"] for issue in recomputed["issues"]}
        extra = [issue for issue in quality.get("issues", []) if issue.get("source") not in known]
        quality = recomputed
        if extra:
            quality["status"] = "degraded"
            quality["issues"].extend(extra)
    payload["data_quality"] = quality or data_quality({})
    if not payload.get("available"):
        return
    kickoffs = team_kickoffs(payload)
    scoring = payload.get("scoring") or {}
    teams = {row["team"] for row in scoring.get("ppr", []) if row.get("team")}
    started = {team for team in teams if team in kickoffs and kickoffs[team] <= now}
    remaining = teams - started
    due = due_inactive_teams(kickoffs, now) & remaining
    inactives = sources.get("inactives") or {}
    reported = inactives.get("covered_teams")
    covered = (
        {team for team in reported if isinstance(team, str)}
        if isinstance(reported, list)
        else set()
    )
    missing = sorted(due - covered)
    payload["gameday"] = {
        "missing_inactive_teams": missing,
        "started_teams": sorted(started),
        "all_started": bool(teams and not remaining),
    }
    if started:
        for fmt, rows in scoring.items():
            scoring[fmt] = [row for row in rows if row.get("team") not in started]
        if "positions" in payload:
            available = {row["position"] for row in scoring["ppr"]}
            payload["positions"] = [pos for pos in payload["positions"] if pos in available]

    original = quality.get("issues", [])
    issues = list(original)
    # A list that was missing at publication is no longer due once its
    # game starts. Keep warnings that cannot be attributed to a known game.
    recorded_missing = inactives.get("missing_teams")
    if missing or (
        recorded_missing
        and set(recorded_missing) <= started
        and not inactives.get("unmatched_names")
        and not inactives.get("errors")
    ):
        issues = [issue for issue in issues if issue.get("source") != "inactives"]
    if missing:
        issues.append(
            {
                "source": "inactives",
                "message": f"Official inactive lists are due but unverified for {', '.join(missing)}. Projections may include late scratches.",
            }
        )
    if remaining - kickoffs.keys():
        issues.append(
            {
                "source": "kickoff",
                "message": "Some kickoff times could not be verified. Those games may have started or have overdue inactive lists.",
            }
        )
    status = payload.get("source_status") or {}
    if started:
        for key in ("missing_kicker_teams", "multiple_kicker_teams"):
            if isinstance(status.get(key), list):
                status[key] = [team for team in status[key] if team not in started]
    multiple = status.get("multiple_kicker_teams")
    if not isinstance(multiple, list):
        # The original board already contains active K rows, even before the
        # builder began recording an explicit role warning.
        counts = Counter(
            row.get("team") for row in scoring.get("ppr", []) if row.get("position") == "K"
        )
        multiple = [team for team, count in counts.items() if count > 1]
    multiple = sorted(team for team in remaining if team in multiple)
    if multiple:
        issues.append(
            {
                "source": "kicker_role",
                "message": f"Multiple kickers are eligible for {', '.join(multiple)}. The starting role is uncertain.",
            }
        )
    if issues != original:
        payload["data_quality"] = {"status": "degraded" if issues else "complete", "issues": issues}
