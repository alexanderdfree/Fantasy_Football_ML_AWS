"""Forecast archives bind the exact published slate, not a later recomputation."""

import hashlib
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.artifacts import forecast_archive as archive
from src.artifacts.storage import canonical_bytes
from src.maintenance import control, storage, worker
from src.prediction import forecast_evidence, upcoming
from src.shared.comparison_scoring import scoring_components
from tests.artifacts.storage import MemoryS3 as S3
from tests.maintenance.test_contracts import forecast

pytestmark = pytest.mark.unit


def _capture(*, team="NYJ", provider_team=None):
    payload = forecast()
    payload.update(input_signature="inputs", positions=["WR"], season=2027)
    roster = pd.DataFrame(
        [
            {"player_id": player, "position": "WR", "recent_team": team}
            for player in ("active", "out", "unknown")
        ]
    )
    results = roster.iloc[[0, 2]].copy()
    for target in scoring_components("WR"):
        results["pred_lgbm_" + target] = 1.24678
    results["depth_chart_rank"] = 1
    for fmt in payload["scoring"]:
        payload["scoring"][fmt] = [
            dict(player_id=p, position="WR", name=p, team=team, lgbm_pred=1.23)
            for p in ("active", "unknown")
        ]
    raw = pd.DataFrame(
        [
            {
                "season": 2027,
                "week": 1,
                "player_id": p,
                "position": "WR",
                **dict.fromkeys(scoring_components("WR"), 2.0),
            }
            for p in ("active", "unknown")
        ]
    )
    prior = raw.assign(
        season=2026, sack_fumbles_lost=0.0, receiving_fumbles_lost=0.0, rushing_fumbles_lost=0.0
    )
    espn = pd.DataFrame()
    espn.attrs["archive_stats"] = raw.to_dict("records")
    if provider_team is not None:
        raw["team"] = [provider_team, team]
    return forecast_evidence.capture(
        payload,
        results,
        slate=pd.DataFrame(
            [dict(recent_team=team, opponent_team="BUF", kickoff="2027-09-12T17:00:00Z")]
        ),
        roster=roster,
        live_depth={
            (team, "WR", "active"): 2,
            (team, "WR", "out"): 1,
            ("BUF", "WR", "unknown"): 1,
            (team, "TE", "unknown"): 1,
        },
        history=prior,
        special=None,
        experts={"rotowire": raw, "espn": espn},
        model_metadata={
            "WR": {
                "lgbm": {
                    "bundle_id": "wr-v1",
                    "provenance": {"fit_through": 2025, "validation_through": 2026},
                }
            }
        },
        source_times=dict.fromkeys(archive.SOURCE_CLOCKS, payload["generated_at"]),
    )


def test_raw_context_uses_live_depth_and_pre_exclusion_roster():
    snapshot = _capture()
    archived = {row["player_id"]: row for row in snapshot["players"]}
    assert archived["active"]["stats"]["lgbm"]["receiving_yards"] == 1.24678
    assert archived["active"]["weekly_depth_starters"] is False
    assert archived["active"]["weekly_reference_top24"] is True
    assert archived["active"]["elite_top24"] is True
    assert archived["active"]["stats"]["espn"] == archived["active"]["stats"]["rotowire"]
    assert archived["unknown"]["weekly_depth_starters"] is None
    assert archived["out"]["weekly_depth_starters"] is True
    assert archived["out"]["eligible"] is False
    assert not archived["out"]["stats"]
    assert snapshot["models"]["WR"]["fit_through"] == 2025
    assert snapshot["models"]["WR"]["validation_through"] == 2026
    assert snapshot["models"]["WR"]["bundle_ids"] == {"lgbm": "wr-v1"}
    assert snapshot["models"]["WR"]["served_model"] == "lgbm"
    snapshot["models"]["WR"]["bundle_ids"]["lgbm"] = "wr-v2"
    with pytest.raises(ValueError, match="disagree"):
        archive.verify_pair(snapshot, snapshot["forecast"])


def test_stale_expert_roster_cannot_transfer_forecast_to_another_game():
    snapshot = _capture(provider_team=" wsh ")
    rows = {row["player_id"]: row for row in snapshot["players"]}
    traded = rows["active"]
    assert traded["team"] == "NYJ"
    assert traded["expert_teams"] == {"rotowire": "WAS"}
    assert set(traded["stats"]) == {"espn", "lgbm"}
    assert traded["weekly_reference_top24"] is None
    assert rows["unknown"]["weekly_reference_top24"] is True
    assert "rotowire" in rows["unknown"]["stats"]


@pytest.mark.parametrize(("team", "alias"), [("LA", "LAR"), ("WAS", "WSH"), ("JAX", "JAC")])
def test_normalized_expert_team_preserves_matching_forecast(team, alias):
    snapshot = _capture(team=team, provider_team=alias)
    player = next(p for p in snapshot["players"] if p["player_id"] == "active")
    assert player["expert_teams"]["rotowire"] == team
    assert player["stats"]["rotowire"]["receptions"] == 2.0
    assert player["weekly_reference_top24"] is True


def test_change_in_live_code_invalidates_unchanged_weights(monkeypatch):
    before = _capture()
    monkeypatch.setattr(forecast_evidence, "source_identity", lambda position: "changed-code")
    after = _capture()
    assert before["models"]["WR"]["bundle_ids"] == after["models"]["WR"]["bundle_ids"]
    assert before["policy_id"] != after["policy_id"]


def test_reference_uses_full_expert_slate_and_ignores_placeholders():
    rows = [
        dict(
            position="K",
            player_id=str(i),
            season=2027,
            week=1,
            fg_yard_points=i,
            fg_misses=0,
            xp_misses=0,
            pat_points=0,
        )
        for i in range(27)
    ]
    frame = pd.DataFrame()
    frame.attrs["archive_stats"] = rows
    original = upcoming._expert_digest(None, None, frame)
    _, reference = forecast_evidence._expert_stats({"espn": frame}, 2027, 1)
    assert reference["K"] == {str(i) for i in range(3, 27)}
    rows[1]["fg_yard_points"], rows[2]["fg_yard_points"] = 2, 1
    assert original != upcoming._expert_digest(None, None, frame)
    rows.append(rows[1])
    projections, reference = forecast_evidence._expert_stats({"espn": frame}, 2027, 1)
    assert "K" not in reference and ("K", "1") not in projections


def test_exact_raw_model_inputs_are_kept_only_for_live_archive(monkeypatch):
    from src.prediction import forward, frames, historical

    raw = {t: np.asarray([1.24678]) for t in scoring_components("WR")}
    frame = pd.DataFrame(raw)
    meta = {"provenance": {"fit_through": 2025, "validation_through": 2026}}
    descriptor = SimpleNamespace(bundle_id="wr-1", serving_metadata=lambda: meta)
    monkeypatch.setattr(historical.app_pkg.current_state(), "cache", {})
    monkeypatch.setattr(forward, "live_spec", lambda pos, spec: {**spec, "model_dir": "forward"})
    monkeypatch.setattr(
        frames,
        "predict_position",
        lambda *a, **kw: SimpleNamespace(
            frame=frame,
            raw={"lgbm": raw},
            totals={},
            details={},
            errors={},
            bundle_ids={"lgbm": descriptor.bundle_id},
            bundles={"lgbm": descriptor},
        ),
    )
    for live in (False, True):
        result = pd.DataFrame({"player_id": ["active"]})
        if live:
            result.attrs["archive_models"] = {}
            for key in (
                "position_details",
                "model_metadata",
                "model_bundle_ids",
                "position_load_errors",
            ):
                historical.app_pkg.current_cache()[key] = {"WR": "historical"}
        historical._apply_position_models(frame, frame, frame, "WR", result, upcoming=live)
        if live:
            for key in (
                "position_details",
                "model_metadata",
                "model_bundle_ids",
                "position_load_errors",
            ):
                assert historical.app_pkg.current_cache()[key] == {"WR": "historical"}
            assert result.attrs["archive_models"]["WR"]["lgbm"]["provenance"] == meta["provenance"]
            assert result.iloc[0]["pred_lgbm_receptions"] == 1.24678
        else:
            assert result.iloc[0]["pred_lgbm_receptions"] == 1.25


def test_forward_campaign_and_kickoff_invalidate_live_signature(monkeypatch):
    monkeypatch.setattr(upcoming.core, "_compute_models_fingerprint", lambda: "same")
    monkeypatch.delenv("FF_FORWARD_MANIFEST", raising=False)
    slate = pd.DataFrame([dict(recent_team="NYJ", kickoff="2027-09-12T17:00:00Z")])
    roster = pd.DataFrame([dict(player_id="x")])
    baseline = upcoming._input_signature(2027, 1, slate, roster)
    moved = slate.assign(kickoff="2027-09-12T20:00:00Z")
    assert baseline != upcoming._input_signature(2027, 1, moved, roster)
    monkeypatch.setattr(upcoming, "forward_identity", lambda: "new-weights")
    assert baseline != upcoming._input_signature(2027, 1, slate, roster)


def test_historical_replay_is_never_certified_live():
    snapshot = _capture()
    snapshot["historical_replay"] = True
    s3 = S3()
    key = archive.archive_publication(snapshot, bucket="bucket", s3=s3)
    assert json.loads(s3.objects[key])["evidence_kind"] == "historical_replay"


def test_local_forecasts_cannot_masquerade_as_live(tmp_path, monkeypatch):
    snapshot = _capture()
    monkeypatch.setattr(archive, "datetime", SimpleNamespace(now=lambda _: now))
    now = datetime.now(UTC)
    path = Path(archive.archive_publication(snapshot, directory=tmp_path))
    assert json.loads(path.read_bytes())["evidence_kind"] == "local_snapshot"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == path.stem
    assert Path(archive.archive_publication(snapshot, directory=tmp_path)) == path
    path.write_text("collision")
    with pytest.raises(RuntimeError, match="Conflicting"):
        archive.archive_publication(snapshot, directory=tmp_path)


def test_archive_requires_successful_upload_and_surfaces_write_failure(monkeypatch, tmp_path):
    snapshot = _capture()
    monkeypatch.setattr(upcoming.snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "bucket")
    calls = []

    def fail(*args, **kwargs):
        calls.append("archive")
        raise RuntimeError("archive failure")

    monkeypatch.setattr(archive, "archive_publication", fail)
    monkeypatch.setattr(upcoming, "upload_artifact_to_s3", lambda: False)
    with pytest.raises(RuntimeError, match="upload failed"):
        upcoming._publish_artifact(snapshot["forecast"], evidence=snapshot)
    assert not calls
    monkeypatch.setattr(upcoming, "upload_artifact_to_s3", lambda: True)
    with pytest.raises(RuntimeError, match="archive failure"):
        upcoming._publish_artifact(snapshot["forecast"], evidence=snapshot)
    assert calls == ["archive"]


def test_active_maintenance_pairs_staged_inputs_with_exact_publication(tmp_path, monkeypatch):
    from src.data import release
    from src.maintenance import readiness

    s3 = S3()
    snapshot = _capture()
    monkeypatch.setattr(release, "download_release", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "hydrate_models", lambda *a: None)
    monkeypatch.setattr(worker, "validate_forecast", lambda *a: None)
    monkeypatch.setattr(readiness, "live_checks", lambda payload: {})
    monkeypatch.setattr(
        upcoming.snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path / "data/serving_cache")
    )
    request = {"run_id": "e" * 64, "source_sha": "sha", "models": {}, "data_release": "data-id"}

    def run(command, *, env, check):
        assert env["FF_STAGE_FORECAST_EVIDENCE"] == "1" and not env["FF_MODEL_S3_BUCKET"]
        monkeypatch.setenv("FF_STAGE_FORECAST_EVIDENCE", "1")
        monkeypatch.setenv("FF_MODEL_S3_BUCKET", "")
        upcoming._publish_artifact(snapshot["forecast"], evidence=snapshot)

    result = worker.produce_forecast(s3, "bucket", request, root=tmp_path, run=run)
    result.update(run_id=request["run_id"], request=request)
    assert all(key.startswith("maintenance/") for key in s3.writes)
    mismatched = deepcopy(result)
    different = deepcopy(snapshot)
    different["forecast"]["input_signature"] = "another"
    mismatched["forecast_evidence"] = worker._record(
        s3,
        "bucket",
        request["run_id"],
        "wrong.json",
        canonical_bytes(different),
        "application/json",
    )
    with pytest.raises(ValueError, match="disagree"):
        control.publish_forecast(s3, "bucket", mismatched)
    assert all(key.startswith("maintenance/") for key in s3.writes)
    receipt = control.publish_forecast(s3, "bucket", result)
    key = receipt["forecast_archive"]
    public_key = "models/predictions_cache/upcoming_week.json"
    assert key.startswith("models/predictions_cache/forecast_archive/season=2027/week=01/")
    assert s3.writes[-2:] == [public_key, key]
    body = s3.objects[key]
    document = json.loads(body)
    assert document["evidence_kind"] == "observed_live_snapshot"
    assert document["forecast"] == json.loads(s3.objects[public_key])
    assert document["forecast"]["maintenance"]["run_id"] == request["run_id"]
    assert storage.timestamp(document["forecast_available_at"]) >= storage.timestamp(
        snapshot["observed_at"]
    )
    archive._put_once(s3, "bucket", key, body)
    with pytest.raises(RuntimeError, match="Conflicting"):
        archive._put_once(s3, "bucket", key, b"substituted")
    assert s3.objects[key] == body
