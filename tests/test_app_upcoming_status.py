"""Freshness is tied to generation time; missing inputs remain visible to clients."""

import json
import os
from datetime import UTC, datetime, timedelta

import pytest

from src.artifacts import upcoming
from src.contracts import upcoming_status
from src.contracts.api import SCORING_FORMATS, validate_response
from src.prediction import upcoming as upcoming_week

pytestmark = pytest.mark.unit
NOW = datetime(2026, 9, 10, 12, tzinfo=UTC)


@pytest.mark.parametrize("age_seconds", [0, 3600, 14400])
def test_fresh_artifact_including_maximum_age_boundary(age_seconds):
    result = upcoming_status.freshness(
        {"available": True, "generated_at": (NOW - timedelta(seconds=age_seconds)).isoformat()},
        now=NOW,
    )
    assert result == {
        "status": "fresh",
        "age_seconds": age_seconds,
        "max_age_seconds": 14400,
        "reason": None,
    }


@pytest.mark.parametrize("timestamp", [None, "", "not-a-date", "2026-09-10T12:00:00"])
def test_missing_or_corrupt_generation_time_is_never_fresh(timestamp):
    result = upcoming_status.freshness({"available": True, "generated_at": timestamp}, now=NOW)
    assert result["status"] == "stale"
    assert result["age_seconds"] is None
    assert result["reason"] == "missing_timestamp"


def test_artifact_from_future_is_unverified_not_fresh():
    result = upcoming_status.freshness(
        {"available": True, "generated_at": (NOW + timedelta(hours=1)).isoformat()}, now=NOW
    )
    assert result["status"] == "stale"
    assert result["reason"] == "invalid_timestamp"


def test_generation_does_not_reset_older_input_age():
    result = upcoming_status.freshness(
        {
            "available": True,
            "generated_at": (NOW - timedelta(hours=3, minutes=45)).isoformat(),
            "inputs_fetched_at": (NOW - timedelta(hours=4, minutes=5)).isoformat(),
        },
        now=NOW,
    )
    assert result["status"] == "stale"
    assert result["reason"] == "refresh_overdue"
    assert result["age_seconds"] == 14700


def test_injury_source_age_survives_fetch_and_artifact_generation():
    result = upcoming_status.freshness(
        {
            "available": True,
            "generated_at": (NOW - timedelta(hours=3)).isoformat(),
            "inputs_fetched_at": (NOW - timedelta(hours=3, minutes=1)).isoformat(),
            "sources": {
                "injuries": {
                    "status": "available",
                    "source_updated_at": (NOW - timedelta(hours=7)).isoformat(),
                }
            },
        },
        now=NOW,
    )
    assert result["status"] == "stale"
    assert result["age_seconds"] == 7 * 3600


@pytest.mark.parametrize(
    "timestamp", [None, "invalid", "2026-09-10T11:00:00", "2026-09-10T13:00:00Z"]
)
def test_invalid_present_input_timestamp_is_not_hidden_by_recent_generation(timestamp):
    result = upcoming_status.freshness(
        {"available": True, "generated_at": NOW.isoformat(), "inputs_fetched_at": timestamp},
        now=NOW,
    )
    assert result["status"] == "stale"
    assert result["reason"] in {"missing_timestamp", "invalid_timestamp"}


def test_offseason_is_unavailable_and_still_retains_age():
    result = upcoming_status.freshness(
        {"available": False, "reason": "offseason", "generated_at": NOW.isoformat()}, now=NOW
    )
    assert result["status"] == "unavailable"
    assert result["age_seconds"] == 0
    assert result["reason"] == "offseason"


def test_redownloaded_old_artifact_stays_stale_and_preserves_predictions(client, monkeypatch):
    payload = {
        "available": True,
        "generated_at": "2026-08-01T00:00:00+00:00",
        "season": 2026,
        "week": 1,
        "scoring": {"ppr": [{"player_id": "00-1", "name": "Last good player", "nn_pred": 15.5}]},
    }
    upcoming_week._write_artifact(payload)
    path = upcoming._artifact_path()
    os.utime(path, None)  # Equivalent to just downloading the same old S3 object.
    monkeypatch.setattr(
        upcoming_week.core,
        "_ensure_base_data",
        lambda: pytest.fail("Serving must not build features"),
    )
    response = client.get("/api/upcoming_week")
    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-cache"
    body = response.get_json()
    assert body["freshness"]["status"] == "stale"
    assert body["freshness"]["reason"] == "refresh_overdue"
    assert body["data_quality"]["status"] == "unknown"
    assert body["generated_at"] == payload["generated_at"]
    assert body["scoring"] == payload["scoring"]
    with open(path) as stream:
        assert json.load(stream) == payload  # Read-time status never rewrites the artifact.


@pytest.mark.parametrize("contents", ["not json", "null", "[]"])
def test_unreadable_or_nonobject_artifact_returns_warming(client, contents):
    path = upcoming._artifact_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        stream.write(contents)
    response = client.get("/api/upcoming_week")
    assert response.status_code == 503
    assert response.get_json()["status"] == "warming"


@pytest.mark.parametrize(
    ("observed", "expected", "status"),
    [(0, 0, "not_needed"), (0, 10, "unavailable"), (1, 10, "partial"), (10, 10, "available")],
)
def test_history_coverage_requires_expected_player_games(observed, expected, status):
    assert upcoming_status.coverage(observed, expected) == {
        "observed": observed,
        "expected": expected,
        "status": status,
    }


def test_complete_coverage_and_no_games_yet_are_positive_controls():
    sources = {
        "injuries": {"status": "available"},
        "history": {
            "completed_games": 2,
            "coverage": {
                "snap_counts": {"status": "available", "observed": 10, "expected": 10},
                "ff_opportunity": {"status": "available", "observed": 10, "expected": 10},
                "qbr": {"status": "available", "observed": 2, "expected": 2},
            },
        },
        "practice": {"unknown_players": 0},
        "weather": {"coverage": {"forecast": 1, "covered_venue": 1}},
        "player_metadata": {"missing_players": 0},
    }
    assert upcoming_status.data_quality(sources) == {"status": "complete", "issues": []}
    sources["history"] = {
        "completed_games": 0,
        "coverage": {"snap_counts": {"status": "not_needed", "observed": 0, "expected": 0}},
    }
    assert upcoming_status.data_quality(sources)["status"] == "complete"


def test_missing_input_families_are_disclosed_independently():
    result = upcoming_status.data_quality(
        {
            "injuries": {"status": "unavailable"},
            "history": {
                "completed_games": 1,
                "coverage": {
                    "snap_counts": {"status": "partial", "observed": 2, "expected": 12},
                    "ff_opportunity": {"status": "unavailable", "observed": 0, "expected": 12},
                    "qbr": {"status": "unavailable", "observed": 0, "expected": 2},
                },
            },
            "practice": {"unknown_players": 4},
            "weather": {"coverage": {"forecast": 1, "unavailable": 1}},
            "player_metadata": {"missing_players": 3},
        }
    )
    assert result["status"] == "degraded"
    assert {issue["source"] for issue in result["issues"]} == {
        "injuries",
        "snap_counts",
        "ff_opportunity",
        "qbr",
        "practice",
        "weather",
        "player_metadata",
    }
    assert all(issue["message"] for issue in result["issues"])


def test_legacy_history_without_coverage_is_not_called_complete():
    result = upcoming_status.data_quality(
        {"injuries": {"status": "available"}, "history": {"completed_games": 2}}
    )
    assert result["status"] == "degraded"
    assert "history" in {issue["source"] for issue in result["issues"]}


@pytest.mark.parametrize(
    ("inactives", "expected"),
    [
        ({"status": "not_needed"}, "complete"),
        ({"status": "not_posted", "missing_teams": []}, "complete"),
        ({"status": "not_posted", "missing_teams": ["SEA"]}, "degraded"),
        ({"status": "partial"}, "degraded"),
        ({"status": "unavailable"}, "degraded"),
        ({"status": "available"}, "complete"),
    ],
)
def test_inactives_coverage_is_reported_independently_of_injuries(inactives, expected):
    result = upcoming_status.data_quality(
        {"injuries": {"status": "available"}, "inactives": inactives}
    )
    assert result["status"] == expected
    if expected == "degraded":
        assert [issue["source"] for issue in result["issues"]] == ["inactives"]


def _slate():
    now = NOW.isoformat()
    return {
        "available": True,
        "season": 2026,
        "week": 1,
        "generated_at": now,
        "sources": {
            "injuries": {"status": "available", "source_updated_at": now},
            "inactives": {"status": "not_posted", "covered_teams": [], "missing_teams": []},
        },
        "data_quality": {"status": "complete", "issues": []},
        "games": [
            {
                "home_team": "NE",
                "away_team": "BUF",
                "kickoff": (NOW + timedelta(minutes=100)).isoformat(),
            },
            {
                "home_team": "KC",
                "away_team": "LV",
                "kickoff": (NOW + timedelta(minutes=300)).isoformat(),
            },
        ],
        "positions": ["QB", "K"],
        "scoring": {
            fmt: [
                {"player_id": team, "team": team, "position": "K" if team == "KC" else "QB"}
                for team in ("NE", "BUF", "KC", "LV")
            ]
            for fmt in SCORING_FORMATS
        },
    }


def test_read_clock_exposes_newly_due_lists_on_a_fresh_artifact():
    payload = _slate()
    upcoming_status.apply_gameday_status(payload, now=NOW + timedelta(minutes=9, seconds=59))
    assert payload["data_quality"]["status"] == "complete"
    assert not payload["gameday"]["missing_inactive_teams"]

    payload = _slate()
    payload["sources"]["inactives"]["covered_teams"] = ["NE"]
    upcoming_status.apply_gameday_status(payload, now=NOW + timedelta(minutes=10))
    assert payload["freshness"]["status"] == "fresh"
    assert payload["data_quality"]["status"] == "degraded"
    assert payload["gameday"]["missing_inactive_teams"] == ["BUF"]
    assert "BUF" in payload["data_quality"]["issues"][0]["message"]
    assert len(payload["scoring"]["ppr"]) == 4


def test_kickoff_excludes_only_started_games_and_preserves_canonical_file(client):
    payload = _slate()
    clock = datetime.now(UTC)
    payload["games"][0]["kickoff"] = (clock - timedelta(minutes=2)).isoformat()
    payload["games"][1]["kickoff"] = (clock + timedelta(minutes=20)).isoformat()
    payload["sources"]["inactives"]["covered_teams"] = ["KC", "LV"]
    payload["source_status"] = {"multiple_kicker_teams": ["KC", "NE"]}
    upcoming_week._write_artifact(payload)
    body = client.get("/api/upcoming_week").get_json()
    validate_response("/api/upcoming_week", body)
    assert body["gameday"] == {
        "started_teams": ["BUF", "NE"],
        "missing_inactive_teams": [],
        "all_started": False,
    }
    for rows in body["scoring"].values():
        assert [row["team"] for row in rows] == ["KC", "LV"]
    (issue,) = body["data_quality"]["issues"]
    assert issue["source"] == "kicker_role"
    assert "KC" in issue["message"] and "NE" not in issue["message"]
    assert upcoming.read_cached_artifact() == payload


def test_started_games_no_longer_raise_live_team_warnings():
    payload = _slate()
    payload["sources"]["inactives"].update(status="partial", missing_teams=["NE", "BUF"])
    payload["source_status"] = {
        "missing_kicker_teams": ["NE", "LV"],
        "multiple_kicker_teams": ["BUF"],
    }
    upcoming_status.apply_gameday_status(payload, now=NOW + timedelta(minutes=100))
    assert payload["gameday"]["missing_inactive_teams"] == []
    assert payload["data_quality"] == {"status": "complete", "issues": []}
    assert payload["source_status"]["missing_kicker_teams"] == ["LV"]
    assert payload["source_status"]["multiple_kicker_teams"] == []
    assert payload["sources"]["inactives"]["missing_teams"] == ["NE", "BUF"]

    # An unmatched name may still be relevant to the remaining game.
    payload = _slate()
    payload["sources"]["inactives"].update(
        status="partial", missing_teams=["NE"], unmatched_names=["Unknown"]
    )
    upcoming_status.apply_gameday_status(payload, now=NOW + timedelta(minutes=100))
    assert payload["data_quality"]["issues"][0]["source"] == "inactives"


def test_last_kickoff_is_not_mistaken_for_offseason():
    payload = _slate()
    upcoming_status.apply_gameday_status(payload, now=NOW + timedelta(minutes=300))
    validate_response("/api/upcoming_week", payload)
    assert payload["available"] and payload["gameday"]["all_started"]
    assert payload["positions"] == []
    assert all(not rows for rows in payload["scoring"].values())


def test_legacy_weather_ids_must_match_slate_and_kickoff_must_have_timezone():
    payload = _slate()
    del payload["games"]
    payload["source_status"] = {
        "weather": [
            {"game_id": "2026_01_BUF_NE", "kickoff": NOW.isoformat()},
            {"game_id": "2025_01_LV_KC", "kickoff": NOW.isoformat()},
            {"game_id": "2026_01_LV_KC", "kickoff": NOW.replace(tzinfo=None).isoformat()},
        ]
    }
    upcoming_status.apply_gameday_status(payload, now=NOW)
    assert payload["gameday"]["started_teams"] == ["BUF", "NE"]
    assert [row["team"] for row in payload["scoring"]["ppr"]] == ["KC", "LV"]
    assert payload["data_quality"]["issues"][0]["source"] == "kickoff"


def test_multiple_kicker_roles_can_be_detected_from_legacy_rows():
    payload = _slate()
    for rows in payload["scoring"].values():
        rows.append({"team": "KC", "player_id": "backup", "position": "K"})
    upcoming_status.apply_gameday_status(payload, now=NOW)
    (issue,) = payload["data_quality"]["issues"]
    assert issue["source"] == "kicker_role"
    assert "KC" in issue["message"]


def test_practice_and_roof_issues_identify_matchups_even_for_older_publications():
    payload = _slate()
    payload["sources"].update(
        {
            "practice": {"invalid_teams": ["ARI"], "unknown_players": 4},
            "weather": {
                "coverage": {"unknown_roof": 1, "covered_venue": 1},
                "by_game": [
                    {"game_id": "2026_01_JAX_DAL", "roof": "unknown", "weather": "unavailable"},
                    {"game_id": "2026_01_CIN_IND", "roof": "closed", "weather": "indoor"},
                ],
            },
        }
    )
    upcoming_status.apply_gameday_status(payload, now=NOW)
    messages = {issue["source"]: issue["message"] for issue in payload["data_quality"]["issues"]}
    assert "ARI" in messages["practice"] and "4 players" in messages["practice"]
    assert "JAX at DAL" in messages["weather"] and "IND" not in messages["weather"]


def test_player_history_identifies_its_own_season(client_with_data):
    body = client_with_data.get("/api/player/QB000").get_json()
    assert body["season"] == 2025


def test_source_quality_reports_projected_gaps_without_flagging_optional_backups():
    sources = {
        "injuries": {"status": "available", "unmapped_players": 1},
        "roster": {"weekly_reference_available": False},
        "depth": {"missing_teams": ["NE"], "missing_players": 3},
        "contracts": {"coverage": {"missing_players": 4}},
        "history": {"coverage": {"redzone": upcoming_status.coverage(1, 2)}},
        "experts": {
            "espn": {
                "status": "partial",
                "coverage": {
                    "ppr": {
                        "QB": upcoming_status.coverage(1, 2),
                        "DST": upcoming_status.coverage(0, 2),
                    }
                },
            },
            "rotowire": {
                "status": "partial",
                "coverage": {
                    "ppr": {
                        "K": {"status": "unsupported", "expected": 2},
                        "WR": upcoming_status.coverage(3, 7),
                    }
                },
            },
            "nflcom": {"status": "historical_only"},
        },
    }
    quality = upcoming_status.data_quality(sources)
    messages = {entry["source"]: entry["message"] for entry in quality["issues"]}
    assert messages.keys() == {"depth", "weekly_roster", "contracts", "redzone", "injuries", "espn"}
    assert "DST" in messages["espn"] and "QB" not in messages["espn"]
    assert "1 of 2 completed games" in messages["redzone"]


def _role_slate():
    payload = _slate()
    for rows in payload["scoring"].values():
        next(row for row in rows if row["team"] == "KC")["name"] = "First Kicker"
        rows.append({"team": "KC", "player_id": "backup", "position": "K", "name": "Second Kicker"})
    payload["sources"]["kicker_roles"] = {
        "KC": {
            "season": 2026,
            "week": 1,
            "player_id": "KC",
            "name": "First Kicker",
            "status": "listed_first",
            "source_url": "https://www.chiefs.com/team/depth-chart",
            "evidence": "Undated chart with current matchup",
            "espn_id": "1",
            "retrieved_at": NOW.isoformat(),
        }
    }
    return payload


def test_corroborated_kicker_role_is_an_advisory_across_scoring_formats():
    payload = _role_slate()
    payload["sources"]["contracts"] = {"coverage": {"deferred_players": 2, "missing_players": 1}}
    upcoming_status.apply_gameday_status(payload, now=NOW)
    assert [item["source"] for item in payload["data_quality"]["issues"]] == ["contracts"]
    explanation, role = payload["data_quality"]["notes"]
    assert "2 rookie contracts" in explanation["message"]
    assert role["team"] == "KC" and "First Kicker" in role["message"]
    assert role["retrieved_at"] == NOW.isoformat()
    for rows in payload["scoring"].values():
        assert [row["player_id"] for row in rows if row["team"] == "KC"] == ["KC", "backup"]
    upcoming_status.apply_gameday_status(payload, now=NOW + timedelta(hours=5))
    assert payload["data_quality"]["notes"] == [explanation]


@pytest.mark.parametrize(
    "mismatch",
    [
        {"season": 2025},
        {"week": 2},
        {"player_id": "other"},
        {"name": "Other"},
        {"status": "unresolved"},
        {"source_url": None},
        {"evidence": None},
        {"retrieved_at": (NOW - timedelta(hours=5)).isoformat()},
    ],
)
def test_weak_kicker_guidance_never_clears_warning(mismatch):
    payload = _role_slate()
    payload["sources"]["kicker_roles"]["KC"].update(mismatch)
    upcoming_status.apply_gameday_status(payload, now=NOW)
    (issue,) = payload["data_quality"]["issues"]
    assert issue["source"] == "kicker_role" and "notes" not in payload["data_quality"]


def test_inconsistent_scoring_format_cannot_confirm_role():
    payload = _role_slate()
    payload["scoring"]["standard"].pop()
    upcoming_status.apply_gameday_status(payload, now=NOW)
    assert payload["data_quality"]["issues"][0]["source"] == "kicker_role"


def test_only_a_matched_pending_event_gets_the_specific_weather_disclosure():
    payload = _slate()
    event = {**payload["games"][0], "season": 2026, "week": 1}
    check = {
        "status": "pending",
        "effective_event": event,
        "retrieved_at": NOW.isoformat(),
        "url": "https://stadium.example/event",
        "source_html_sha256": "a" * 64,
    }
    game = {
        "game_id": "2026_01_BUF_NE",
        "weather": "unavailable",
        "roof": "unknown",
        "kickoff": event["kickoff"],
        "roof_check": check,
    }
    payload["sources"]["weather"] = {
        "coverage": {"unknown_roof": 1, "partial_or_unavailable": 1},
        "by_game": [game, {"game_id": "2026_01_LV_KC", "weather": "unavailable"}],
    }
    upcoming_status.apply_gameday_status(payload, now=NOW)
    pending, issue = payload["data_quality"]["issues"]
    assert pending["kind"] == "pending" and pending["source_url"] == check["url"]
    assert "BUF at NE" in pending["message"] and "defaults" in pending["message"]
    assert "LV at KC" in issue["message"] and "BUF" not in issue["message"]
    assert payload["data_quality"]["status"] == "degraded"
    upcoming_status.apply_gameday_status(payload, now=NOW + timedelta(minutes=100))
    assert payload["data_quality"]["issues"] == [issue]
    check["effective_event"]["week"] = 2
    (issue,) = upcoming_status.data_quality(payload["sources"])["issues"]
    assert "kind" not in issue and "BUF at NE" in issue["message"]
