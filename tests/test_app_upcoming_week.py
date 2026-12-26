"""Tests for the upcoming-week subsystem (src/prediction/upcoming.py).

Component-level tests (skeleton assembly, schedule-cache augmentation,
serialization, signature, artifact round-trip) plus the ``/api/upcoming_week``
route. The heavy ``build_features`` / inference path is exercised by the local
end-to-end check, not here — these stay fast and network-free.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.artifacts import snapshot_runtime, upcoming
from src.contracts.serialization import _pred_col
from src.data import espn_live
from src.prediction import upcoming as upcoming_week
from src.shared import weather_features


@pytest.mark.unit
def test_build_skeleton_joins_matchup_and_stamps_week():
    roster = pd.DataFrame(
        {
            "player_id": ["00-1", "00-2", "00-3"],
            "position": ["WR", "RB", "QB"],
            "recent_team": ["SEA", "SEA", "NE"],
            "espn_name": ["A", "B", "C"],
        }
    )
    slate = pd.DataFrame(
        {
            "recent_team": ["SEA", "NE"],
            "opponent_team": ["NE", "SEA"],
            "is_home": [1, 0],
        }
    )
    history_cols = ["player_id", "season", "week", "recent_team", "position", "fantasy_points"]
    skel = upcoming_week._build_skeleton(2026, 1, slate, roster, history_cols)

    assert len(skel) == 3
    assert set(skel["season"]) == {2026}
    assert set(skel["week"]) == {1}
    assert set(skel["season_type"]) == {"REG"}
    sea_wr = skel[skel["player_id"] == "00-1"].iloc[0]
    assert sea_wr["opponent_team"] == "NE"
    assert sea_wr["is_home"] == 1
    ne_qb = skel[skel["player_id"] == "00-3"].iloc[0]
    assert ne_qb["opponent_team"] == "SEA"
    assert ne_qb["is_home"] == 0
    # History-only columns exist (NaN) so the concat with history isn't ragged.
    assert "fantasy_points" in skel.columns


@pytest.mark.unit
def test_augment_schedules_cache_merges_and_resets(monkeypatch, tmp_path):
    sched_path = tmp_path / "schedules.parquet"
    existing = pd.DataFrame(
        {
            "game_id": ["2025_01_DAL_PHI"],
            "season": [2025],
            "week": [1],
            "game_type": ["REG"],
            "home_team": ["PHI"],
            "away_team": ["DAL"],
            "home_score": [24],
            "away_score": [20],
            "spread_line": [8.5],
            "total_line": [47.5],
        }
    )
    existing.to_parquet(sched_path)
    monkeypatch.setattr(upcoming_week, "_schedules_path", lambda: str(sched_path))
    weather_features._schedule_cache = "STALE"

    new_rows = pd.DataFrame(
        {
            "game_id": ["2026_01_NE_SEA"],
            "season": [2026],
            "week": [1],
            "game_type": ["REG"],
            "home_team": ["SEA"],
            "away_team": ["NE"],
            "home_score": [pd.NA],
            "away_score": [pd.NA],
            "spread_line": [3.5],
            "total_line": [44.5],
        }
    )
    upcoming_week._augment_schedules_cache(new_rows)

    merged = pd.read_parquet(sched_path)
    assert set(merged["season"]) == {2025, 2026}
    assert (merged["game_id"] == "2026_01_NE_SEA").sum() == 1
    # The module schedule cache was invalidated so consumers re-read the file.
    assert weather_features._schedule_cache is None


@pytest.mark.unit
def test_augment_schedules_cache_dedupes_on_game_id(monkeypatch, tmp_path):
    sched_path = tmp_path / "schedules.parquet"
    base_cols = {
        "game_id": ["2026_01_NE_SEA"],
        "season": [2026],
        "week": [1],
        "game_type": ["REG"],
        "home_team": ["SEA"],
        "away_team": ["NE"],
        "home_score": [pd.NA],
        "away_score": [pd.NA],
        "spread_line": [3.5],
        "total_line": [44.5],
    }
    pd.DataFrame(base_cols).to_parquet(sched_path)
    monkeypatch.setattr(upcoming_week, "_schedules_path", lambda: str(sched_path))

    updated = pd.DataFrame({**base_cols, "spread_line": [2.5], "total_line": [45.5]})
    upcoming_week._augment_schedules_cache(updated)

    merged = pd.read_parquet(sched_path)
    assert len(merged) == 1  # replaced, not duplicated
    assert float(merged.iloc[0]["spread_line"]) == 2.5


@pytest.mark.unit
def test_results_to_upcoming_rows_shape_and_null_actual():
    cols = {
        "player_id": ["00-1"],
        "player_display_name": ["Star WR"],
        "position": ["WR"],
        "recent_team": ["SEA"],
        "opponent_team": ["NE"],
        "is_home": [1],
        "spread_line": [3.5],
        "total_line": [44.5],
        "implied_team_total": [24.0],
        "headshot_url": ["http://x/1.png"],
    }
    df = pd.DataFrame(cols)
    for prefix in ("ridge", "nn", "attn_nn", "lgbm"):
        df[_pred_col(prefix, "ppr")] = 15.5

    rows = upcoming_week._results_to_upcoming_rows(df, "ppr")
    assert len(rows) == 1
    r = rows[0]
    assert r["name"] == "Star WR"
    assert r["opponent"] == "NE"
    assert r["is_home"] == 1
    assert r["implied_team_total"] == 24.0
    assert r["actual"] is None  # no games played yet
    assert r["attn_nn_pred"] == 15.5
    assert r["headshot"] == "http://x/1.png"


@pytest.mark.unit
def test_fill_current_week_context_carries_forward_and_defaults():
    # History: a veteran with a known depth_chart_rank; a rookie absent here.
    history = pd.DataFrame(
        {
            "player_id": ["vet", "vet"],
            "season": [2025, 2025],
            "week": [1, 17],
            "depth_chart_rank": [1.0, 1.0],
            "contract_guaranteed": [110.0, 110.0],
        }
    )
    slice_df = pd.DataFrame(
        {
            "player_id": ["vet", "rookie"],
            "depth_chart_rank": [np.nan, np.nan],
            "contract_guaranteed": [np.nan, np.nan],
            "game_status": [np.nan, np.nan],
            "practice_status": [np.nan, np.nan],
        }
    )
    out = upcoming_week._fill_current_week_context(slice_df, history)
    vet = out[out["player_id"] == "vet"].iloc[0]
    rook = out[out["player_id"] == "rookie"].iloc[0]
    # An old starter assignment cannot establish this season's depth.
    assert vet["depth_chart_rank"] == -1.0
    assert vet["contract_guaranteed"] == 110.0
    # Rookie (no history): default is the -1 training sentinel (build_position_features
    # remaps it to the train-mean of real ranks — the neutral no-data value), not 3
    # (which would standardize as a real rank-3, a train/serve mismatch, #1270).
    assert rook["depth_chart_rank"] == -1.0
    # Missing practice reports remain unknown until fitted-mean imputation.
    assert set(out["game_status"]) == {1.0}
    assert out["practice_status"].isna().all()
    assert out["_practice_status_missing"].all()


@pytest.mark.unit
def test_fill_current_week_context_live_signals_win():
    # 'vet' carried a stale rank-1 forward (a 2024 spot start), but the live depth
    # chart now lists him a backup; 'backup' has no history (would default to 3)
    # but the live chart makes him a starter; 'healthy' has neither.
    history = pd.DataFrame(
        {
            "player_id": ["vet"],
            "season": [2024],
            "week": [3],
            "depth_chart_rank": [1.0],
            "contract_guaranteed": [110.0],
        }
    )
    slice_df = pd.DataFrame(
        {
            "player_id": ["vet", "backup", "healthy"],
            "depth_chart_rank": [np.nan, np.nan, np.nan],
            "contract_guaranteed": [np.nan, np.nan, np.nan],
            "game_status": [np.nan, np.nan, np.nan],
            "practice_status": [np.nan, np.nan, np.nan],
        }
    )
    depth = {"vet": 2.0, "backup": 1.0}
    gstat = {"vet": 0.5}  # vet is Questionable
    out = upcoming_week._fill_current_week_context(slice_df, history, depth, gstat)
    vet = out[out["player_id"] == "vet"].iloc[0]
    backup = out[out["player_id"] == "backup"].iloc[0]
    healthy = out[out["player_id"] == "healthy"].iloc[0]
    # Precedence: live ESPN rank wins over the stale carry-forward AND the default.
    assert vet["depth_chart_rank"] == 2.0  # live (2) beats carried 1.0
    assert backup["depth_chart_rank"] == 1.0  # live (1) beats default -1.0
    assert healthy["depth_chart_rank"] == -1.0  # no live, no history -> -1 sentinel (#1270)
    assert vet["contract_guaranteed"] == 110.0  # contracts still carry forward
    # Live injury game_status overrides the healthy default; others stay default.
    assert vet["game_status"] == 0.5
    assert healthy["game_status"] == 1.0
    # practice_status is never filled from ESPN -> always the default.
    assert out["practice_status"].isna().all()


@pytest.mark.unit
def test_fill_current_week_context_practice_and_contracts():
    # vet: in history (carry-forward source) AND in the live contract derive;
    # carryonly: history only; fresh: neither.
    history = pd.DataFrame(
        {
            "player_id": ["vet", "carryonly"],
            "season": [2024, 2024],
            "week": [3, 3],
            "contract_apy_cap_pct": [0.05, 0.07],
            "contract_guaranteed": [10.0, 20.0],
            "contract_years_remaining": [1.0, 2.0],
            "contract_age": [3.0, 2.0],
        }
    )
    slice_df = pd.DataFrame(
        {
            "player_id": ["vet", "carryonly", "fresh"],
            "contract_apy_cap_pct": [np.nan, np.nan, np.nan],
            "contract_guaranteed": [np.nan, np.nan, np.nan],
            "contract_years_remaining": [np.nan, np.nan, np.nan],
            "contract_age": [np.nan, np.nan, np.nan],
            "game_status": [np.nan, np.nan, np.nan],
            "practice_status": [np.nan, np.nan, np.nan],
        }
    )
    contract_features = pd.DataFrame(
        {
            "contract_apy_cap_pct": [0.20],
            "contract_guaranteed": [99.0],
            "contract_years_remaining": [4.0],
            "contract_age": [1.0],
        },
        index=pd.Index(["vet"], name="player_id"),
    )
    out = upcoming_week._fill_current_week_context(
        slice_df,
        history,
        practice_status_map={"vet": 1.0},
        contract_features=contract_features,
    )
    vet = out[out["player_id"] == "vet"].iloc[0]
    carryonly = out[out["player_id"] == "carryonly"].iloc[0]
    fresh = out[out["player_id"] == "fresh"].iloc[0]
    # Live contract derive beats the carried-forward value.
    assert vet["contract_apy_cap_pct"] == 0.20
    assert vet["contract_age"] == 1.0
    # No live contract → carry-forward from history.
    assert carryonly["contract_apy_cap_pct"] == 0.07
    # Neither live nor history → stays NaN (no contract default; build fills it).
    assert pd.isna(fresh["contract_apy_cap_pct"])
    # Live practice_status overrides the default; others stay healthy.
    assert vet["practice_status"] == 1.0
    assert pd.isna(carryonly["practice_status"])
    assert pd.isna(fresh["practice_status"])


@pytest.mark.unit
def test_input_signature_changes_with_lines():
    slate = pd.DataFrame(
        {
            "recent_team": ["SEA", "NE"],
            "opponent_team": ["NE", "SEA"],
            "is_home": [1, 0],
            "spread_line": [3.5, -3.5],
            "total_line": [44.5, 44.5],
        }
    )
    roster = pd.DataFrame({"player_id": ["00-1", "00-2"]})
    sig1 = upcoming_week._input_signature(2026, 1, slate, roster)
    sig2 = upcoming_week._input_signature(2026, 1, slate, roster)
    assert sig1 == sig2  # stable for identical inputs
    moved = slate.copy()
    moved.loc[0, "spread_line"] = 6.5
    assert upcoming_week._input_signature(2026, 1, moved, roster) != sig1
    rescheduled = slate.assign(game_id="1", kickoff="2026-09-12T17:00:00Z")
    assert upcoming_week._input_signature(2026, 1, rescheduled, roster) != (
        upcoming_week._input_signature(
            2026, 1, rescheduled.assign(kickoff="2026-09-12T20:00:00Z"), roster
        )
    )


@pytest.mark.unit
def test_input_signature_binds_contract_fields_player_assignments_and_source_status():
    slate = pd.DataFrame(
        {
            "recent_team": ["SEA"],
            "opponent_team": ["NE"],
            "is_home": [1],
            "spread_line": [3.5],
            "total_line": [44.5],
        }
    )
    roster = pd.DataFrame({"player_id": ["A", "B"]})
    contracts = pd.DataFrame(
        {"contract_apy_cap_pct": [0.1, 0.2], "contract_guaranteed": [1.0, 2.0]}, index=["A", "B"]
    )
    base = upcoming_week._input_signature(2026, 1, slate, roster, contract_features=contracts)
    redistributed = contracts.copy()
    redistributed["contract_apy_cap_pct"] = [0.2, 0.1]
    assert (
        upcoming_week._input_signature(2026, 1, slate, roster, contract_features=redistributed)
        != base
    )
    updated = contracts.copy()
    updated["contract_guaranteed"] = [1.0, 3.0]
    assert upcoming_week._input_signature(2026, 1, slate, roster, contract_features=updated) != base
    assert (
        upcoming_week._input_signature(
            2026, 1, slate, roster, contract_features=contracts, source_digest="unavailable"
        )
        != base
    )


@pytest.mark.unit
def test_input_signature_changes_with_reserve_inactive_roster():
    # #1277: a RES/INA move (which resizes the inheritance vacancy out-set) must
    # invalidate the cache, else a stale artifact ships with the wrong out-set.
    slate = pd.DataFrame(
        {
            "recent_team": ["SEA"],
            "opponent_team": ["NE"],
            "is_home": [1],
            "spread_line": [3.5],
            "total_line": [44.5],
        }
    )
    roster = pd.DataFrame({"player_id": ["00-1", "00-2"]})
    base = upcoming_week._input_signature(2026, 1, slate, roster)
    rosters = pd.DataFrame(
        {
            "player_id": ["00-9"],
            "status": ["RES"],
            "position": ["RB"],
            "season": [2026],
            "team": ["SEA"],
            "week": [1],
        }
    )
    with_ir = upcoming_week._input_signature(2026, 1, slate, roster, rosters_df=rosters)
    assert with_ir != base  # a reserve/inactive player changes the signature
    # ACT (not sidelined) players do not size a vacancy → no signature change.
    active = rosters.assign(status=["ACT"])
    assert upcoming_week._input_signature(2026, 1, slate, roster, rosters_df=active) == base


@pytest.mark.unit
def test_write_then_read_artifact_roundtrip(monkeypatch, tmp_path):
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    payload = {"available": True, "season": 2026, "week": 1, "scoring": {"ppr": []}}
    upcoming_week._write_artifact(payload)
    got = upcoming.read_cached_artifact()
    assert got == payload


@pytest.mark.unit
def test_read_cached_artifact_missing_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    assert upcoming.read_cached_artifact() is None


@pytest.mark.unit
def test_s3_artifact_key_under_predictions_cache(monkeypatch):
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "models")
    assert upcoming._s3_artifact_key() == "models/predictions_cache/upcoming_week.json"


@pytest.mark.unit
def test_s3_sync_and_upload_noop_without_bucket(monkeypatch, tmp_path):
    # No FF_MODEL_S3_BUCKET → both are best-effort no-ops (False), no boto3 call.
    monkeypatch.delenv("FF_MODEL_S3_BUCKET", raising=False)
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    assert upcoming.sync_artifact_from_s3() is False
    assert upcoming_week.upload_artifact_to_s3() is False


@pytest.mark.unit
def test_download_poller_disabled_at_zero_interval():
    assert upcoming.start_artifact_download_poller(interval_s=0) is None


def _espn_raw_frame():
    return pd.DataFrame(
        {
            "player_id": ["00-WR", "00-QB"],
            "position": ["WR", "QB"],
            "season": [2026, 2026],
            "week": [1, 1],
            "espn_ppr_total": [19.97, 19.23],
            "espn_receptions": [7.0, 0.0],
        }
    )


@pytest.mark.unit
def test_espn_points_for_format_reception_identity():
    """ESPN appliedTotal is PPR; standard/half derive by removing the reception
    weight — exact (verified vs ESPN's standard stock league), and a no-catch
    QB is identical across formats."""
    raw = _espn_raw_frame()
    ppr = upcoming_week._espn_points_for_format(raw, "ppr").set_index("player_id")
    half = upcoming_week._espn_points_for_format(raw, "half_ppr").set_index("player_id")
    std = upcoming_week._espn_points_for_format(raw, "standard").set_index("player_id")
    assert ppr.loc["00-WR", "espn_pred_total"] == pytest.approx(19.97)
    assert half.loc["00-WR", "espn_pred_total"] == pytest.approx(16.47)
    assert std.loc["00-WR", "espn_pred_total"] == pytest.approx(12.97)
    for frame in (ppr, half, std):
        assert frame.loc["00-QB", "espn_pred_total"] == pytest.approx(19.23)


@pytest.mark.unit
def test_apply_upcoming_experts_joins_espn():
    results = pd.DataFrame(
        {
            "player_id": ["00-WR", "00-QB", "00-NOPROJ"],
            "season": [2026, 2026, 2026],
            "week": [1, 1, 1],
        }
    )
    upcoming_week._apply_upcoming_experts(results, None, None, _espn_raw_frame())
    col_ppr = _pred_col("espn", "ppr")
    col_std = _pred_col("espn", "standard")
    by_id = results.set_index("player_id")
    assert by_id.loc["00-WR", col_ppr] == pytest.approx(19.97)
    assert by_id.loc["00-WR", col_std] == pytest.approx(12.97)
    assert by_id.loc["00-QB", col_ppr] == pytest.approx(19.23)
    # No ESPN projection for that player -> stays null (renders "--").
    assert pd.isna(by_id.loc["00-NOPROJ", col_ppr])
    # The other sources were absent -> their columns exist and stay null.
    assert pd.isna(by_id.loc["00-WR", _pred_col("nflcom", "ppr")])


@pytest.mark.unit
def test_apply_upcoming_experts_espn_failure_degrades_to_null(capsys):
    # A malformed ESPN frame (missing espn_receptions) must degrade to null
    # columns with a logged warning, never break the artifact build.
    results = pd.DataFrame({"player_id": ["00-WR"], "season": [2026], "week": [1]})
    bad = pd.DataFrame({"player_id": ["00-WR"], "season": [2026], "week": [1]})
    upcoming_week._apply_upcoming_experts(results, None, None, bad)
    assert results[_pred_col("espn", "ppr")].isna().all()
    assert "ESPN ppr projection failed" in capsys.readouterr().out


@pytest.mark.unit
def test_expert_digest_covers_espn():
    base = upcoming_week._expert_digest(None, None, None)
    assert "espn:none" in base
    with_espn = upcoming_week._expert_digest(None, None, _espn_raw_frame())
    assert with_espn != base
    moved = _espn_raw_frame()
    moved.loc[0, "espn_ppr_total"] = 25.0
    assert upcoming_week._expert_digest(None, None, moved) != with_espn
    reassigned = _espn_raw_frame()
    reassigned.loc[0, "player_id"] = "00-different"
    assert upcoming_week._expert_digest(None, None, reassigned) != with_espn


@pytest.mark.unit
def test_results_to_upcoming_rows_includes_espn_pred():
    df = pd.DataFrame(
        {
            "player_id": ["00-1"],
            "player_display_name": ["Star WR"],
            "position": ["WR"],
            "recent_team": ["SEA"],
            "opponent_team": ["NE"],
            "is_home": [1],
            "spread_line": [3.5],
            "total_line": [44.5],
            "implied_team_total": [24.0],
            "headshot_url": [""],
            _pred_col("espn", "ppr"): [19.97],
        }
    )
    rows = upcoming_week._results_to_upcoming_rows(df, "ppr")
    assert rows[0]["espn_pred"] == pytest.approx(19.97)
    # A frame without the column (older shapes) serializes null, not a KeyError.
    rows_no_espn = upcoming_week._results_to_upcoming_rows(
        df.drop(columns=[_pred_col("espn", "ppr")]), "ppr"
    )
    assert rows_no_espn[0]["espn_pred"] is None


@pytest.mark.unit
def test_refresh_propagates_unreachable_and_keeps_artifact(monkeypatch, tmp_path):
    """2026-08 incident pin: an ESPN outage must propagate loudly out of the
    refresh, NOT overwrite the (possibly last-good) artifact with an
    'offseason' unavailable payload."""
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    good = {"available": True, "season": 2026, "week": 1}
    upcoming_week._write_artifact(good)

    def boom(season):
        raise espn_live.EspnUnreachableError("all scoreboard probes failed")

    monkeypatch.setattr(upcoming_week.espn_live, "next_unplayed_week", boom)
    with pytest.raises(espn_live.EspnUnreachableError):
        upcoming_week.refresh_upcoming_week_cache()
    assert upcoming.read_cached_artifact() == good


@pytest.mark.unit
def test_slow_refresh_observes_inactives_published_during_roster_fetch(monkeypatch, tmp_path):
    """The first inputs predate the 90-minute window but the scratch is now public."""
    from datetime import UTC, datetime
    from types import SimpleNamespace

    source = upcoming_week.official_inactives
    observed = datetime(2026, 12, 27, 16, 24, tzinfo=UTC)
    clock = SimpleNamespace(now=lambda tz: observed)
    monkeypatch.setattr(upcoming_week, "datetime", clock)
    monkeypatch.setattr(source, "datetime", clock)
    monkeypatch.setattr(upcoming_week, "CACHE_DIR", str(tmp_path))
    slate = pd.DataFrame({"team_id": ["26", "14"], "recent_team": ["SEA", "LA"]})
    schedule = pd.DataFrame(
        {"home_team": ["SEA"], "away_team": ["LA"], "kickoff": ["2026-12-27T18:00:00Z"]}
    )
    monkeypatch.setattr(espn_live, "next_unplayed_week", lambda *a: (2026, 16))
    monkeypatch.setattr(espn_live, "fetch_slate", lambda *a: (slate, schedule))
    monkeypatch.setattr(
        upcoming_week.live_schedule, "fetch_schedule_context", lambda *a: (schedule, {})
    )
    monkeypatch.setattr(source.nfl_source, "rosters_weekly", lambda *a: pd.DataFrame())
    monkeypatch.setattr(
        espn_live, "espn_to_gsis_map", lambda: {"10": "00-scratch", "11": "00-active"}
    )

    def fetch_roster(*args, **kwargs):
        nonlocal observed
        observed = datetime(2026, 12, 27, 16, 31, tzinfo=UTC)
        return pd.DataFrame(
            {
                "player_id": ["00-scratch", "00-active"],
                "recent_team": ["SEA", "LA"],
                "position": ["RB", "RB"],
                "espn_name": ["Late Scratch", "Still Active"],
            }
        )

    monkeypatch.setattr(espn_live, "fetch_active_rosters", fetch_roster)
    report = SimpleNamespace(
        injuries=pd.DataFrame(columns=["report_status", "gsis_id"]), statuses={}
    )
    monkeypatch.setattr(espn_live, "fetch_injury_report", lambda *a, **kw: report)
    teams = pd.DataFrame({"team_abbr": ["SEA", "LA"], "team_nick": ["Seahawks", "Rams"]})
    monkeypatch.setattr(source.nfl_source, "teams", lambda: teams)
    url = "https://www.nfl.com/news/week-16-sunday-inactives"
    article = json.dumps(
        {
            "@type": "NewsArticle",
            "headline": "Week 16 Sunday inactives",
            "datePublished": "2026-12-27T16:30:00Z",
            "articleBody": "SEAHAWKS\nRB Late Scratch\nRAMS\nCB Test Defender",
        }
    )
    pages = {
        source.INACTIVES_INDEX_URL: (f'<a href="{url}">Inactives</a>', "a" * 64),
        url: (f'<script type="application/ld+json">{article}</script>', "b" * 64),
    }
    monkeypatch.setattr(source, "_read_html", pages.__getitem__)
    monkeypatch.setattr(espn_live, "fetch_depth_chart_ranks", lambda *a, **kw: {})

    class ReachedPractice(Exception):
        pass

    def check_remaining_roster(season, week, roster, **kwargs):
        assert roster["player_id"].tolist() == ["00-active"]
        raise ReachedPractice

    monkeypatch.setattr(
        upcoming_week.practice_reports, "fetch_practice_report", check_remaining_roster
    )
    with pytest.raises(ReachedPractice):
        upcoming_week.refresh_upcoming_week_cache()


@pytest.mark.unit
def test_publish_artifact_raises_when_configured_upload_fails(monkeypatch, tmp_path):
    """A configured bucket requires a successful upload."""
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "some-bucket")
    monkeypatch.setattr(upcoming_week, "upload_artifact_to_s3", lambda: False)
    with pytest.raises(RuntimeError):
        upcoming_week._publish_artifact({"available": True})
    # The local artifact WAS written — the upload, not the build, failed.
    assert upcoming.read_cached_artifact() == {"available": True}


@pytest.mark.unit
def test_publish_artifact_best_effort_without_bucket(monkeypatch, tmp_path):
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("FF_MODEL_S3_BUCKET", raising=False)
    upcoming_week._publish_artifact({"available": True})
    assert upcoming.read_cached_artifact() == {"available": True}


@pytest.mark.unit
def test_main_fails_loudly_on_non_offseason_unavailable(monkeypatch):
    monkeypatch.setattr(
        upcoming_week,
        "refresh_upcoming_week_cache",
        lambda: {"available": False, "reason": "no_slate"},
    )
    with pytest.raises(SystemExit):
        upcoming_week.main()


@pytest.mark.unit
def test_main_fails_loudly_when_no_artifact(monkeypatch):
    monkeypatch.setattr(upcoming_week, "refresh_upcoming_week_cache", lambda: None)
    with pytest.raises(SystemExit):
        upcoming_week.main()


@pytest.mark.unit
def test_main_green_on_verified_offseason_and_on_success(monkeypatch):
    monkeypatch.setattr(
        upcoming_week,
        "refresh_upcoming_week_cache",
        lambda: {"available": False, "reason": "offseason"},
    )
    upcoming_week.main()  # verified offseason
    monkeypatch.setattr(
        upcoming_week,
        "refresh_upcoming_week_cache",
        lambda: {"available": True, "season": 2026, "week": 1},
    )
    upcoming_week.main()  # normal success: green


@pytest.mark.integration
def test_route_503_when_artifact_absent(client):
    """No primed artifact (fresh tmp cache dir) -> 503 warming."""
    resp = client.get("/api/upcoming_week")
    assert resp.status_code == 503
    assert resp.get_json()["status"] == "warming"


@pytest.mark.integration
def test_route_serves_artifact_when_present(client, app_module, tmp_path):
    # app_module redirects snapshot_runtime._PREDICTIONS_CACHE_DIR to tmp; write there.
    payload = {
        "available": True,
        "season": 2026,
        "week": 1,
        "week_label": "Week 1 · 2026",
        "scoring": {"ppr": [{"player_id": "00-1", "name": "Star WR"}]},
    }
    path = upcoming._artifact_path()
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f)

    resp = client.get("/api/upcoming_week")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["available"] is True
    assert body["week"] == 1


@pytest.mark.integration
def test_route_serves_offseason_unavailable(client):
    payload = {"available": False, "reason": "offseason"}
    path = upcoming._artifact_path()
    import os

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f)

    resp = client.get("/api/upcoming_week")
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["available"] is False
    assert body["reason"] == "offseason"


@pytest.mark.unit
def test_run_upcoming_inference_passes_season_context_and_slices_week(monkeypatch):
    """#1411 regression: the models must see season-to-date rows, the artifact only week W.

    A one-week frame makes ``core._apply_position_models`` rebuild every
    within-season lookback (attention history, L3 rollups, QB
    season_starts_to_date) from a single row per player — a Week-1 cold start
    every mid-season week.
    """
    frame = pd.DataFrame(
        {
            "player_id": ["00-1"] * 4,
            "position": ["RB"] * 4,
            "recent_team": ["SEA"] * 4,
            "season": [2026] * 4,
            "week": [1, 2, 3, 4],
            "_is_upcoming": [False, False, False, True],
            "opponent_team": ["NE", "SF", "LA", "ARI"],
            "is_home": [1, 0, 1, 0],
        }
    )
    roster = pd.DataFrame({"player_id": ["00-1"], "espn_name": ["A"], "espn_id": ["10"]})
    slate = pd.DataFrame({"recent_team": ["SEA"], "spread_line": [3.5], "total_line": [44.5]})

    tiny = pd.DataFrame({"player_id": ["old"], "season": [2024], "week": [1]})
    captured = {}
    sentinel_prefix = upcoming_week._MODEL_PRED_PREFIXES[0]

    def fake_apply(train, val, test, pos, results, *, upcoming):
        assert upcoming
        captured[pos] = test.copy()
        results.loc[test.index, f"{sentinel_prefix}_pred_ppr"] = 7.0

    monkeypatch.setattr(upcoming_week.core, "_apply_position_models", fake_apply)

    out = upcoming_week.run_upcoming_inference(
        frame, roster, slate, 2026, 4, splits={"RB": (tiny, tiny, tiny)}
    )

    # The models received the full season-to-date frame (weeks 1..W)...
    assert set(captured["RB"]["week"]) == {1, 2, 3, 4}
    # ...but only the upcoming week is returned for serialization.
    assert len(out) == 1
    assert set(out["week"]) == {4}
    row = out.iloc[0]
    assert float(row[f"{sentinel_prefix}_pred_ppr"]) == 7.0
    assert row["player_display_name"] == "A"
    assert float(row["spread_line"]) == 3.5


@pytest.mark.unit
def test_live_inference_retains_only_the_model_ids_used_for_this_pass(monkeypatch):
    from types import SimpleNamespace

    from src.prediction import frames

    tiny = pd.DataFrame({"season": [2025]})
    frame = pd.DataFrame(
        [
            {
                "player_id": "00-1",
                "season": 2026,
                "week": 1,
                "position": "RB",
                "recent_team": "SEA",
                "opponent_team": "NE",
                "is_home": 1,
                "_is_upcoming": True,
                "player_display_name": "Player",
                "headshot_url": "",
                "implied_team_total": 22.0,
            }
        ]
    )
    slate = pd.DataFrame({"recent_team": ["SEA"], "spread_line": [0.0], "total_line": [44.0]})
    bundle = {"ridge": "a" * 64}
    prediction = SimpleNamespace(
        totals={"ridge": {fmt: np.array([4.0]) for fmt in upcoming_week._VALID_SCORING}},
        errors={},
        frame=frame,
        bundle_ids=bundle,
        bundles={},
        raw={},
    )
    monkeypatch.setattr(frames, "predict_position", lambda *args, **kw: prediction)
    results = upcoming_week.run_upcoming_inference(
        frame, frame, slate, 2026, 1, splits={"RB": (tiny, tiny, tiny)}
    )
    assert results.attrs["model_bundle_ids"] == {"RB": bundle}


@pytest.mark.unit
def test_special_teams_inference_receives_both_live_history_sources(monkeypatch):
    from src.prediction.upcoming_special_teams import SpecialTeamsFrames

    def frame(pos, pid):
        return pd.DataFrame(
            {
                "player_id": [pid, pid],
                "position": [pos, pos],
                "recent_team": ["SEA", "SEA"],
                "season": [2026, 2026],
                "week": [1, 2],
                "opponent_team": ["NE", "SF"],
                "player_display_name": [pid, pid],
            }
        )

    k, dst = frame("K", "K1"), frame("DST", "SEA")
    k["_schedule_merged"] = True
    k["_team_box_score_merged"] = True
    kicks = pd.DataFrame({"season": [2026], "week": [1], "kick_distance": [51]})
    weekly = pd.DataFrame({"season": [2026], "week": [1], "passing_yards": [321]})
    bundle = SpecialTeamsFrames(
        pd.concat([k.assign(season=2024), k], ignore_index=True),
        pd.concat([dst.assign(season=2024), dst], ignore_index=True),
        kicks,
        weekly,
        pd.DataFrame(),
        {},
        "changed",
    )
    splits = {
        "K": (k.assign(season=2023), k.assign(season=2024), k),
        "DST": (dst.assign(season=2023), dst.assign(season=2024), dst),
    }
    calls = []

    def apply(train, val, test, pos, results, **kwargs):
        calls.append(pos)
        assert set(test.position) == {pos}  # both special filters are identities
        assert set(test.season) == {2026}  # fitted seasons already enter through train/val
        assert set(test.week) == {1, 2}
        if pos == "DST":
            assert "_schedule_merged" not in test
            assert "_team_box_score_merged" not in test
        assert kwargs["kick_history"] is kicks
        assert kwargs["opponent_weekly"] is weekly
        results.loc[test.index, _pred_col("ridge", "ppr")] = 8.25

    monkeypatch.setattr(upcoming_week.core, "_apply_position_models", apply)
    roster = pd.DataFrame({"player_id": ["K1"], "espn_name": ["Live K"], "espn_id": ["1"]})
    slate = pd.DataFrame({"recent_team": ["SEA"], "spread_line": [3.5], "total_line": [45]})
    result = upcoming_week.run_upcoming_inference(
        k.iloc[:0], roster, slate, 2026, 2, splits=splits, special_teams=bundle
    )
    assert calls == ["K", "DST"]
    assert len(result) == 2 and set(result.week) == {2}
    assert result[_pred_col("ridge", "ppr")].eq(8.25).all()
    assert result.player_display_name.tolist() == ["Live K", "SEA"]


@pytest.mark.unit
def test_schedule_augmentation_handles_release_id_dtype_drift(monkeypatch, tmp_path):
    path = tmp_path / "schedules.parquet"
    existing = pd.DataFrame(
        {
            "game_id": ["old"],
            "old_game_id": [2025010100],
            "season": [2025],
            "week": [1],
            "game_type": ["REG"],
            "home_team": ["SEA"],
            "away_team": ["NE"],
        }
    )
    existing.to_parquet(path)
    monkeypatch.setattr(upcoming_week, "_schedules_path", lambda: str(path))
    new = existing.assign(game_id="new", old_game_id="2026010100", season=2026)
    upcoming_week._augment_schedules_cache(new)
    result = pd.read_parquet(path)
    assert result.old_game_id.tolist() == [2025010100, 2026010100]


@pytest.mark.unit
def test_artifact_carries_source_freshness_and_weather_gaps(monkeypatch):
    monkeypatch.setattr(snapshot_runtime, "_degraded_positions", lambda: [])
    status = {"history_before_week": 2, "weather": [{"game_id": "g", "weather": "unknown_roof"}]}
    artifact = upcoming_week._build_artifact(2026, 2, pd.DataFrame(), source_status=status)
    assert set(artifact["positions"]) == {"QB", "RB", "WR", "TE", "K", "DST"}
    assert artifact["source_status"] == status


@pytest.mark.unit
@pytest.mark.parametrize("captured", [False, True])
def test_refresh_scopes_live_schedules_without_relaxing_historical_replay(
    monkeypatch, tmp_path, captured
):
    from src.data.providers import snapshot
    from src.data.release import DataReleaseError
    from src.training.context import RunContext, use_context

    cache = tmp_path / "live/raw"
    cache.mkdir(parents=True)
    history = cache / "historical.parquet"
    history.write_bytes(b"historical inputs remain unchanged")
    if captured:
        (cache / "provider_sources").mkdir()
    monkeypatch.setenv("FF_DATA_RELEASE", "a" * 64)
    monkeypatch.setattr(upcoming_week, "CACHE_DIR", str(cache))
    monkeypatch.setattr(snapshot, "_missing", set())
    monkeypatch.setattr(upcoming_week.espn_live, "next_unplayed_week", lambda season: (2026, 1))
    live_rows = pd.DataFrame({"season": [2026], "week": [1]})
    monkeypatch.setattr(
        upcoming_week.espn_live,
        "fetch_slate",
        lambda *args: (pd.DataFrame({"recent_team": ["SEA"], "team_id": ["26"]}), live_rows),
    )
    fetched = []

    @snapshot.snapshot_source
    def schedules(seasons):
        fetched.append(seasons)
        assert snapshot.provider_replay_mode() is None
        return pd.DataFrame({"season": seasons})

    class ReachedLiveSchedule(Exception):
        pass

    def enriched(live, provider):
        pd.testing.assert_frame_equal(live, live_rows)
        assert provider["season"].tolist() == [2026]
        raise ReachedLiveSchedule

    monkeypatch.setattr(upcoming_week.nfl_source, "schedules", schedules)
    monkeypatch.setattr(upcoming_week.live_schedule, "enrich_schedule_rows", enriched)
    error = snapshot.SourceUnavailable if captured else DataReleaseError
    context = RunContext(tmp_path / "outputs", tmp_path / "data", raw_root=cache)
    with use_context(context):
        with pytest.raises(error):
            schedules([2026])
        assert not fetched
        with pytest.raises(ReachedLiveSchedule):
            upcoming_week.refresh_upcoming_week_cache()
        assert fetched == [[2026]]
        assert snapshot.provider_replay_mode() == ("captured" if captured else "derived_only")
        with pytest.raises(error):
            schedules([2026])
    assert history.read_bytes() == b"historical inputs remain unchanged"


@pytest.mark.unit
def test_build_upcoming_week_frame_keeps_season_to_date_reg_rows(monkeypatch):
    """The built frame = current-season completed REG weeks + context-filled week W."""
    history = pd.DataFrame(
        {
            "player_id": ["00-1"] * 4,
            "season": [2026, 2026, 2026, 2025],
            "week": [1, 2, 3, 12],
            "season_type": ["REG"] * 4,
            "recent_team": ["SEA"] * 4,
            "position": ["RB"] * 4,
            "game_status": [1.0] * 4,
            "fantasy_points": [10.0, 12.0, 14.0, 9.0],
        }
    )
    roster = pd.DataFrame({"player_id": ["00-1"], "position": ["RB"], "recent_team": ["SEA"]})
    slate = pd.DataFrame({"recent_team": ["SEA"], "opponent_team": ["NE"], "is_home": [1]})

    monkeypatch.setattr(upcoming_week, "_load_history", lambda *args, **kwargs: history)
    monkeypatch.setattr(
        upcoming_week,
        "build_features",
        lambda combined, injuries_df=None, rosters_df=None, **kwargs: combined,
    )

    out = upcoming_week.build_upcoming_week_frame(2026, 4, slate, roster, schedules=pd.DataFrame())

    ctx = out[out["week"] < 4]
    # Keep the held-out year too: downstream career/debut features need it.
    assert len(out[out["season"].eq(2025)]) == 1
    assert sorted(ctx["week"]) == [1, 2, 3]
    assert set(ctx["season"]) == {2026}
    # Prior-week rows pass through untouched by the context fill.
    assert ctx["fantasy_points"].tolist() == [10.0, 12.0, 14.0]
    # The synthetic week-W row is present, context-filled with defaults.
    wk = out[out["week"] == 4]
    assert len(wk) == 1
    assert wk.iloc[0]["season_type"] == "REG"
    assert float(wk.iloc[0]["game_status"]) == 1.0  # NaN -> healthy default
    # Disjoint original indices are preserved (prediction writes are by index).
    assert out.index.is_unique


@pytest.mark.unit
def test_build_upcoming_week_frame_ignores_same_week_completed_games_without_box_scores(
    monkeypatch, tmp_path
):
    """Early-window games in week W get scores before nightly player stats land;
    build_upcoming_week_frame must require stats strictly for week < W."""
    archived = pd.DataFrame(
        {
            "player_id": ["00-old"],
            "season": [2025],
            "week": [1],
            "season_type": ["REG"],
            "recent_team": ["SEA"],
            "position": ["RB"],
        }
    )
    current = pd.DataFrame(
        {
            "player_id": ["00-1", "00-2"],
            "season": [2026, 2026],
            "week": [15, 15],
            "season_type": ["REG", "REG"],
            "recent_team": ["SEA", "NE"],
            "position": ["RB", "RB"],
            "attempts": [0, 0],
            "carries": [10, 8],
            "targets": [2, 1],
            "snap_pct": [0.7, 0.6],
            "qbr_total": [None, None],
            "pts_added": [None, None],
        }
    )
    schedules = pd.DataFrame(
        [
            {
                "season": 2026,
                "week": 15,
                "game_type": "REG",
                "game_id": "2026_15_NE_SEA",
                "home_team": "SEA",
                "away_team": "NE",
                "home_score": 21,
                "away_score": 14,
            },
            {
                # Completed Thursday/Christmas game in target week 16 with no
                # nightly box score rows yet in `current`.
                "season": 2026,
                "week": 16,
                "game_type": "REG",
                "game_id": "2026_16_BUF_DEN",
                "home_team": "DEN",
                "away_team": "BUF",
                "home_score": 20,
                "away_score": 24,
            },
            {
                "season": 2026,
                "week": 16,
                "game_type": "REG",
                "game_id": "2026_16_NE_SEA",
                "home_team": "SEA",
                "away_team": "NE",
                "home_score": None,
                "away_score": None,
            },
        ]
    )
    teams = current.rename(columns={"recent_team": "team"})[
        ["season", "week", "team"]
    ].drop_duplicates()
    monkeypatch.setattr(upcoming_week, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        upcoming_week,
        "load_raw_data",
        lambda years, **kwargs: (
            archived.copy() if years == upcoming_week.SEASONS else current.copy()
        ),
    )
    monkeypatch.setattr(upcoming_week, "load_team_week_stats", lambda *a, **k: teams.copy())
    monkeypatch.setattr(upcoming_week, "preprocess", lambda df: df.copy())
    monkeypatch.setattr(
        upcoming_week.nfl_source,
        "snap_counts",
        lambda *a: pd.DataFrame(columns=["pfr_player_id", "season", "week", "offense_pct"]),
    )
    monkeypatch.setattr(
        upcoming_week.live_snap_counts, "recover_snap_counts", lambda frame, *a: (frame, {})
    )
    monkeypatch.setattr(upcoming_week.live_qbr, "recover_qbr", lambda frame, *a: (frame, {}))
    monkeypatch.setattr(upcoming_week, "_merge_live_team_stats", lambda *a: None)
    monkeypatch.setattr(
        upcoming_week,
        "build_features",
        lambda combined, injuries_df=None, rosters_df=None, **kwargs: combined,
    )

    roster = pd.DataFrame({"player_id": ["00-1"], "position": ["RB"], "recent_team": ["SEA"]})
    slate = pd.DataFrame({"recent_team": ["SEA"], "opponent_team": ["NE"], "is_home": [1]})

    out = upcoming_week.build_upcoming_week_frame(2026, 16, slate, roster, schedules=schedules)
    assert sorted(out.loc[out["season"].eq(2026) & ~out["_is_upcoming"], "week"].unique()) == [15]
    assert out.loc[out["_is_upcoming"], "week"].tolist() == [16]

    # A missing strictly-prior week (week 15) must still fail loud.
    monkeypatch.setattr(upcoming_week, "load_raw_data", lambda *a, **k: current.iloc[:0].copy())
    with pytest.raises(RuntimeError, match="not available yet"):
        upcoming_week.build_upcoming_week_frame(2026, 16, slate, roster, schedules=schedules)
