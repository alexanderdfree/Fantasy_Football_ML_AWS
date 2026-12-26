"""Exercise publication boundaries with real injury parsing and artifact writes."""

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src.artifacts import snapshot_runtime, upcoming
from src.contracts.serialization import _pred_col
from src.data import espn_live
from src.prediction import upcoming as live

pytestmark = pytest.mark.unit
TEAMS = {"12": "KC", "24": "LAC"}


def injury_payload(*, items=None, now=None):
    now = now or datetime.now(UTC)
    return {
        "status": "success",
        "season": {"year": 2026},
        "timestamp": now.isoformat(),
        "injuries": [
            {"id": "12", "injuries": items or []},
            {"id": "24", "injuries": []},
        ],
    }


def injury_item(espn_id="10", status="Out", position="RB"):
    return {
        "status": status,
        "athlete": {
            "headshot": {
                "href": f"https://a.espncdn.com/i/headshots/nfl/players/full/{espn_id}.png"
            },
            "displayName": f"Player {espn_id}",
            "team": {"abbreviation": "KC"},
            "position": {"abbreviation": position},
        },
    }


@pytest.fixture
def builder_boundary(monkeypatch, tmp_path):
    """Stop only heavy inference/source boundaries; retain publication logic."""
    real_week_detector = espn_live.next_unplayed_week
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "unit-test-no-network")
    monkeypatch.setattr(live, "_last_signature", "last-good-signature")
    good = {"available": True, "generated_at": "2026-09-09T12:00:00Z", "scoring": {"ppr": []}}
    live._write_artifact(good)
    uploads = Mock(return_value=True)
    monkeypatch.setattr(live, "upload_artifact_to_s3", uploads)
    monkeypatch.setattr(espn_live, "next_unplayed_week", lambda *args: (2026, 1))
    slate = pd.DataFrame(
        {
            "team_id": ["12", "24"],
            "recent_team": ["KC", "LAC"],
            "opponent_team": ["LAC", "KC"],
            "is_home": [1, 0],
            "spread_line": [3.0, -3.0],
            "total_line": [46.0, 46.0],
        }
    )
    schedule = pd.DataFrame(
        {
            "game_id": ["2026_01_LAC_KC"],
            "season": [2026],
            "week": [1],
            "home_team": ["KC"],
            "away_team": ["LAC"],
        }
    )
    roster = pd.DataFrame(
        {
            "player_id": ["00-out", "00-qb", "00-rb", "00-wr", "00-te", "00-k"],
            "position": ["RB", "QB", "RB", "WR", "TE", "K"],
            "recent_team": ["KC", "KC", "KC", "LAC", "LAC", "KC"],
            "espn_name": ["Ruled out", "QB", "RB", "WR", "TE", "K"],
        }
    )
    monkeypatch.setattr(espn_live, "fetch_slate", lambda *args: (slate, schedule))
    monkeypatch.setattr(espn_live, "fetch_active_rosters", lambda *args, **kwargs: roster)
    weather = {"by_game": {}, "coverage": {"forecast": 1}}
    monkeypatch.setattr(
        live.live_schedule, "fetch_schedule_context", lambda *args: (schedule, weather)
    )
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", lambda: {"10": "00-out", "11": "00-rb"})
    build = Mock(side_effect=AssertionError("Unverified injuries reached feature building"))
    monkeypatch.setattr(live, "build_upcoming_week_frame", build)
    return SimpleNamespace(
        good=good,
        uploads=uploads,
        build=build,
        roster=roster,
        schedule=schedule,
        detect_week=real_week_detector,
    )


@pytest.mark.parametrize("upload_ok", [True, False])
def test_verified_offseason_is_published_and_failed_upload_does_not_commit_signature(
    builder_boundary, monkeypatch, upload_ok
):
    monkeypatch.setattr(espn_live, "next_unplayed_week", lambda *args: None)
    builder_boundary.uploads.return_value = upload_ok
    if upload_ok:
        result = live.refresh_upcoming_week_cache(force=True)
        assert result["available"] is False
        assert result["reason"] == "offseason"
        assert live._last_signature == "offseason"
    else:
        with pytest.raises(RuntimeError, match="S3 upload failed"):
            live.refresh_upcoming_week_cache(force=True)
        assert live._last_signature == "last-good-signature"
    builder_boundary.uploads.assert_called_once_with()
    assert upcoming.read_cached_artifact()["reason"] == "offseason"
    builder_boundary.build.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    [
        "outage",
        "wrong_season",
        "unsuccessful",
        "missing_timestamp",
        "stale",
        "future",
        "missing_team",
        "malformed_blocks",
        "unknown_status",
        "missing_athlete",
    ],
)
def test_unverified_injury_report_aborts_before_replacing_or_publishing(
    builder_boundary, monkeypatch, fault
):
    payload = injury_payload()
    if fault == "wrong_season":
        payload["season"]["year"] = 2025
    elif fault == "unsuccessful":
        payload["status"] = "error"
    elif fault == "missing_timestamp":
        payload.pop("timestamp")
    elif fault == "stale":
        payload["timestamp"] = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    elif fault == "future":
        payload["timestamp"] = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    elif fault == "missing_team":
        payload["injuries"].pop()
    elif fault == "malformed_blocks":
        payload["injuries"][0]["injuries"] = None
    elif fault == "unknown_status":
        payload["injuries"][0]["injuries"] = [injury_item(status="Pending evaluation")]
    elif fault == "missing_athlete":
        payload["injuries"][0]["injuries"] = [{"status": "Out", "athlete": {}}]
    request = (
        Mock(side_effect=ConnectionError("offline"))
        if fault == "outage"
        else Mock(return_value=payload)
    )
    monkeypatch.setattr(espn_live, "_get_json", request)
    # Fail if validation tries downstream downloads before rejecting bad inputs.
    monkeypatch.setattr(
        live.nfl_source,
        "rosters_weekly",
        Mock(side_effect=AssertionError("Unverified injuries reached enrichment")),
    )
    with pytest.raises((ConnectionError, ValueError)):
        live.refresh_upcoming_week_cache(force=True)
    assert upcoming.read_cached_artifact() == builder_boundary.good
    assert live._last_signature == "last-good-signature"
    builder_boundary.uploads.assert_not_called()
    builder_boundary.build.assert_not_called()
    request.assert_called_once()


@pytest.mark.parametrize(
    "payload", [{}, {"error": "unavailable"}, {"events": None}, {"events": [{}]}]
)
def test_malformed_scoreboard_never_publishes_false_offseason(
    builder_boundary, monkeypatch, payload
):
    monkeypatch.setattr(espn_live, "next_unplayed_week", builder_boundary.detect_week)
    monkeypatch.setattr(espn_live, "_get_json", lambda *args: payload)
    with pytest.raises(espn_live.EspnUnreachableError):
        live.refresh_upcoming_week_cache(force=True)
    assert upcoming.read_cached_artifact() == builder_boundary.good
    builder_boundary.uploads.assert_not_called()


def test_well_formed_empty_scoreboards_publish_verified_offseason(builder_boundary, monkeypatch):
    monkeypatch.setattr(espn_live, "next_unplayed_week", builder_boundary.detect_week)
    monkeypatch.setattr(espn_live, "_get_json", lambda *args: {"events": []})
    result = live.refresh_upcoming_week_cache(force=True)
    assert result["available"] is False
    assert result["reason"] == "offseason"
    builder_boundary.uploads.assert_called_once()


@pytest.mark.parametrize(
    "invalid", [None, "missing_status", "missing_id", "wrong_week", "wrong_season"]
)
def test_scoreboard_requires_game_status_identity_and_requested_week(monkeypatch, invalid):
    payload = {
        "season": {"year": 2026},
        "week": {"number": 1},
        "events": [
            {
                "id": "401872656",
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_SCHEDULED"}},
                        "competitors": [
                            {"homeAway": "home", "team": {"id": "12", "abbreviation": "KC"}},
                            {"homeAway": "away", "team": {"id": "24", "abbreviation": "LAC"}},
                        ],
                    }
                ],
            }
        ],
    }
    comp = payload["events"][0]["competitions"][0]
    if invalid == "missing_status":
        comp.pop("status")
    elif invalid == "missing_id":
        comp["competitors"][0]["team"].pop("id")
    elif invalid == "wrong_week":
        payload["week"]["number"] = 2
    elif invalid == "wrong_season":
        payload["season"]["year"] = 2025
    monkeypatch.setattr(espn_live, "_get_json", lambda *args: payload)
    if invalid:
        with pytest.raises(ValueError):
            espn_live.fetch_games(2026, 1, raise_on_error=True)
    else:
        games = espn_live.fetch_games(2026, 1, raise_on_error=True)
        assert len(games) == 1 and games[0]["is_scheduled"]


def test_valid_empty_team_reports_are_verified_healthy_not_outages(monkeypatch):
    now = datetime(2026, 9, 10, 12, tzinfo=UTC)
    request = Mock(return_value=injury_payload(now=now))
    monkeypatch.setattr(espn_live, "_get_json", request)
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", lambda: {})
    result = espn_live.fetch_injury_report(2026, 1, TEAMS, now=now)
    assert result.injuries.empty
    assert result.statuses == {}
    assert result.metadata["status"] == "available"
    assert result.metadata["covered_teams"] == ["KC", "LAC"]
    assert result.metadata["reported_players"] == 0
    request.assert_called_once()


def test_partial_scheduled_team_roster_preserves_last_good_publication(
    builder_boundary, monkeypatch
):
    partial = builder_boundary.roster.loc[builder_boundary.roster.recent_team.eq("KC")]
    monkeypatch.setattr(espn_live, "fetch_active_rosters", lambda *args, **kwargs: partial)
    with pytest.raises(RuntimeError, match="missing scheduled teams.*LAC"):
        live.refresh_upcoming_week_cache(force=True)
    assert upcoming.read_cached_artifact() == builder_boundary.good
    builder_boundary.uploads.assert_not_called()
    builder_boundary.build.assert_not_called()


def test_one_injury_snapshot_drives_out_exclusion_and_status_in_published_six_positions(
    builder_boundary, monkeypatch
):
    builder_boundary.roster.attrs["source_metadata"] = {
        "status": "partial",
        "recovered_players": 1,
        "unresolved_players": [
            {"espn_name": "Exempt Player", "reason": "eligibility_unconfirmed:EXE"}
        ],
    }
    payload = injury_payload(items=[injury_item(), injury_item("11", "Questionable")])
    request = Mock(return_value=payload)
    monkeypatch.setattr(espn_live, "_get_json", request)
    monkeypatch.setattr(live.nfl_source, "rosters_weekly", lambda *args: pd.DataFrame())
    active_roster = Mock(return_value=builder_boundary.roster)
    monkeypatch.setattr(espn_live, "fetch_active_rosters", active_roster)
    monkeypatch.setattr(espn_live, "fetch_depth_chart_ranks", lambda *args, **kwargs: {})
    practice = Mock(return_value=SimpleNamespace(values={}, metadata={"unknown_players": 0}))
    monkeypatch.setattr(
        live.practice_reports,
        "fetch_practice_report",
        practice,
    )
    monkeypatch.setattr(
        live.live_sources,
        "fetch_contract_result",
        lambda *args: live.live_sources.SourceResult.capture(
            pd.DataFrame(columns=live.live_sources.CONTRACT_FEATURE_COLUMNS),
            provider="nflverse OTC contracts",
            effective_period={"season": 2026},
            value_kind="derived",
        ),
    )
    monkeypatch.setattr(
        live, "_fetch_upcoming_expert_frames", lambda *args, **kwargs: (None, None, None)
    )
    monkeypatch.setattr(live.core, "_ensure_base_data", lambda: None)
    monkeypatch.setattr(live.core, "_compute_models_fingerprint", lambda: "test-models")
    monkeypatch.setattr(snapshot_runtime, "_degraded_positions", lambda: [])
    monkeypatch.setattr(live.app_pkg.current_state(), "cache", {"k_kicks_df": pd.DataFrame()})
    special = SimpleNamespace(digest="special", source_status={})
    monkeypatch.setattr(
        live.upcoming_special_teams, "prepare_special_teams", lambda *args, **kwargs: special
    )
    seen = {}

    def build(season, week, slate, roster, **kwargs):
        seen["roster"] = roster.copy()
        seen["injuries"] = kwargs["injuries_df"].copy()
        seen["statuses"] = deepcopy(kwargs["game_status_map"])
        frame = roster.copy()
        frame.attrs["live_history_sources"] = {"completed_games": 0, "coverage": {}}
        return frame

    monkeypatch.setattr(live, "build_upcoming_week_frame", build)

    def infer(frame, roster, slate, season, week, **kwargs):
        seen["inference_roster"] = roster.copy()
        result = pd.concat(
            [
                roster,
                pd.DataFrame(
                    [
                        {
                            "player_id": "KC",
                            "position": "DST",
                            "recent_team": "KC",
                            "espn_name": "Kansas City",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        result["season"] = season
        result["week"] = week
        result["player_display_name"] = result["espn_name"]
        for scoring in ("ppr", "half_ppr", "standard"):
            for model in ("ridge", "nn", "attn_nn", "lgbm"):
                result[_pred_col(model, scoring)] = 12.5
        return result

    monkeypatch.setattr(live, "run_upcoming_inference", infer)
    monkeypatch.setattr(
        live.roster_meta,
        "attach_age_and_rookie",
        lambda results, **kwargs: results.assign(age=25, is_rookie=False),
    )
    result = live.refresh_upcoming_week_cache(force=True)
    assert "00-out" in set(practice.call_args.kwargs["identity_roster"]["player_id"])
    assert "00-out" not in set(practice.call_args.args[2]["player_id"])
    assert (
        practice.call_args.kwargs["official_roster_verifier"]
        is (active_roster.call_args.kwargs["official_roster_verifier"])
    )
    pd.testing.assert_frame_equal(
        practice.call_args.kwargs["schedule_rows"], builder_boundary.schedule
    )
    assert "00-out" not in set(seen["roster"]["player_id"])
    assert "00-out" not in set(seen["inference_roster"]["player_id"])
    assert seen["injuries"].set_index("gsis_id").loc["00-out", "report_status"] == "Out"
    assert seen["statuses"] == {"00-out": 0.0, "00-rb": 0.5}
    assert {row["position"] for row in result["scoring"]["ppr"]} == {
        "QB",
        "RB",
        "WR",
        "TE",
        "K",
        "DST",
    }
    assert "00-out" not in {row["player_id"] for row in result["scoring"]["ppr"]}
    assert result["sources"]["injuries"]["source_updated_at"] == payload["timestamp"]
    assert result["sources"]["injuries"]["reported_players"] == 2
    assert result["sources"]["roster"]["status"] == "partial"
    assert result["sources"]["roster"]["recovered_players"] == 1
    assert result["sources"]["roster"]["injury_excluded_players"] == 1
    assert result["sources"]["roster"]["unresolved_players"][0]["espn_name"] == "Exempt Player"
    assert any(issue["source"] == "roster" for issue in result["data_quality"]["issues"])
    assert upcoming.read_cached_artifact() == result
    assert live._last_signature == result["input_signature"]
    builder_boundary.uploads.assert_called_once_with()
    request.assert_called_once()


def test_gameday_inactives_exclude_projected_player_and_stamp_ina_for_inheritance(
    builder_boundary, monkeypatch
):
    builder_boundary.roster = pd.concat(
        [
            builder_boundary.roster,
            pd.DataFrame(
                [
                    {
                        "player_id": "00-ina",
                        "position": "RB",
                        "recent_team": "KC",
                        "espn_name": "Gameday Scratch",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    payload = injury_payload(items=[injury_item()])
    monkeypatch.setattr(espn_live, "_get_json", lambda *args: payload)
    monkeypatch.setattr(live.nfl_source, "rosters_weekly", lambda *args: pd.DataFrame())
    monkeypatch.setattr(
        espn_live, "fetch_active_rosters", lambda *args, **kwargs: builder_boundary.roster
    )
    monkeypatch.setattr(espn_live, "fetch_depth_chart_ranks", lambda *args, **kwargs: {})
    ina_rows = pd.DataFrame(
        [
            {
                "player_id": "00-ina",
                "position": "RB",
                "team": "KC",
                "season": 2026,
                "week": 1,
                "status": "INA",
            }
        ]
    )
    inactives_meta = {
        "status": "available",
        "inactive_players": 1,
        "covered_teams": ["KC"],
        "source_result": {
            "status": "available",
            "content_id": "inact-1",
            "coverage": {"inactive_players": 1},
        },
    }
    monkeypatch.setattr(
        live.official_inactives,
        "fetch_official_inactives",
        lambda *args, **kwargs: SimpleNamespace(
            inactive_ids={"00-ina"}, rows=ina_rows, metadata=inactives_meta
        ),
    )
    monkeypatch.setattr(
        live.practice_reports,
        "fetch_practice_report",
        lambda *args, **kwargs: SimpleNamespace(values={}, metadata={"unknown_players": 0}),
    )
    monkeypatch.setattr(
        live.live_sources,
        "fetch_contract_features",
        lambda *args: pd.DataFrame(columns=live.live_sources.CONTRACT_FEATURE_COLUMNS),
    )
    monkeypatch.setattr(
        live, "_fetch_upcoming_expert_frames", lambda *args, **kwargs: (None, None, None)
    )
    monkeypatch.setattr(live.core, "_ensure_base_data", lambda: None)
    monkeypatch.setattr(live.core, "_compute_models_fingerprint", lambda: "test-models")
    monkeypatch.setattr(live.core, "_degraded_positions", lambda: [])
    monkeypatch.setattr(live.app_pkg.current_state(), "cache", {"k_kicks_df": pd.DataFrame()})
    monkeypatch.setattr(
        live.upcoming_special_teams,
        "prepare_special_teams",
        lambda *args, **kwargs: SimpleNamespace(digest="special", source_status={}),
    )
    seen = {}

    def build(season, week, slate, roster, **kwargs):
        seen["roster"] = roster.copy()
        seen["inactive_rows"] = kwargs["inactive_rows"].copy()
        seen["availability"] = live._availability_rosters(
            season, week, roster, kwargs["rosters_df"], inactive_rows=kwargs["inactive_rows"]
        )
        frame = roster.copy()
        frame.attrs["live_history_sources"] = {"completed_games": 0, "coverage": {}}
        return frame

    monkeypatch.setattr(live, "build_upcoming_week_frame", build)

    def infer(frame, roster, slate, season, week, **kwargs):
        result = pd.concat(
            [
                roster,
                pd.DataFrame(
                    [
                        {
                            "player_id": "KC",
                            "position": "DST",
                            "recent_team": "KC",
                            "espn_name": "Kansas City",
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
        result["season"] = season
        result["week"] = week
        result["player_display_name"] = result["espn_name"]
        for scoring in ("ppr", "half_ppr", "standard"):
            for model in ("ridge", "nn", "attn_nn", "lgbm"):
                result[_pred_col(model, scoring)] = 12.5
        return result

    monkeypatch.setattr(live, "run_upcoming_inference", infer)
    monkeypatch.setattr(
        live.roster_meta,
        "attach_age_and_rookie",
        lambda results, **kwargs: results.assign(age=25, is_rookie=False),
    )

    result = live.refresh_upcoming_week_cache(force=True)
    assert "00-ina" not in set(seen["roster"]["player_id"])
    assert "00-ina" not in {row["player_id"] for row in result["scoring"]["ppr"]}
    avail = seen["availability"].set_index("player_id")
    assert avail.loc["00-ina", "status"] == "INA"
    assert avail.loc["00-rb", "status"] == "ACT"
    assert result["sources"]["roster"]["gameday_inactive_excluded_players"] == 1
    assert result["sources"]["inactives"] == inactives_meta
