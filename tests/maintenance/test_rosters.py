"""Exercise the optional roster phase through the worker and controller boundaries."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from src.artifacts import roster_release
from src.artifacts.storage import put_json
from src.data import release
from src.maintenance import control, storage, worker
from src.prediction import publish_rosters
from tests.maintenance.test_activation import system
from tests.maintenance.test_contracts import Dynamo, forecast
from tests.test_data_release import producer  # noqa: F401

pytestmark = pytest.mark.unit


@pytest.fixture
def run(system, monkeypatch, tmp_path):
    s3, ecs, settings, metadata, *_ = system
    settings["roster_mode"] = "active"
    (tmp_path / "maintenance-image.json").write_text(json.dumps(metadata))

    def collect(client, bucket, *, shadow):
        files = {k: b"fixture" for k in roster_release._FILES}
        files["metadata.json"] = json.dumps(
            {
                "missing_player_ids": 25,
                "sources": {"roster": {"unresolved_players": [{}, {}]}},
            }
        ).encode()
        return roster_release.stage(
            client,
            bucket,
            files,
            season=2026,
            week=3,
            as_of=storage.now_iso(),
            previous=None,
            shadow=shadow,
        )

    monkeypatch.setattr(publish_rosters, "stage_current", collect)
    event = {"kind": "inference", "execution_id": "forecast", "request": {"check_sources": False}}

    def begin(**kwargs):
        response = control.begin(s3, ecs, settings, {**event, **kwargs}, metadata)
        if "skipped" in response:
            return response
        return storage.get_json(s3, "bucket", response["request_key"])[0]

    def stage(request):
        return worker.execute(
            s3, Dynamo(), bucket="bucket", table="table", request=request, root=tmp_path
        )

    return s3, ecs, settings, begin, stage


def test_publish_before_model_resolution_and_pin_for_retries(run, tmp_path, monkeypatch):
    s3, ecs, settings, begin, stage = run
    request = begin()
    assert request["kind"] == "roster" and "models" not in request
    result = stage(request)
    assert stage(request) == result
    assert roster_release.current_manifest(s3, "bucket") is None
    receipt = control.finish(s3, Dynamo(), ecs, settings, request["run_id"])
    assert control.verify(s3, ecs, settings, request["run_id"])["verified_at"]
    assert receipt["roster_release_id"] == result["roster_release_id"]
    assert not receipt["roster_only"]

    def fail_models(*args):
        raise RuntimeError("models")

    with monkeypatch.context() as patch:
        patch.setattr(control, "model_pins", fail_models)
        with pytest.raises(RuntimeError, match="models"):
            begin()
    published = roster_release.current_manifest(s3, "bucket")
    assert published["release_id"] == result["roster_release_id"]
    inference = begin()
    assert inference["kind"] == "inference"
    assert inference["roster_release_id"] == published["release_id"]
    assert begin(request={"resume_run_id": request["run_id"]}) == inference
    assert begin(request={"resume_run_id": inference["run_id"]}) == inference

    def wrong_forecast(command, env, check):
        assert env["FF_STAGE_FORECAST_EVIDENCE"] == "1"
        assert env["FF_MODEL_S3_BUCKET"] == ""
        assert env["FF_ROSTER_MODE"] == "active"
        assert env["FF_ROSTER_BUCKET"] == "bucket"
        assert env["FF_ROSTER_RELEASE"] == published["release_id"]
        path = tmp_path / "data/serving_cache/upcoming_week.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({**forecast(), "roster_release_id": "other"}))

    monkeypatch.setattr(release, "download_release", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "hydrate_models", lambda *args: None)
    with pytest.raises(ValueError, match="pinned roster"):
        worker.produce_forecast(s3, "bucket", inference, root=tmp_path, run=wrong_forecast)


@pytest.mark.parametrize("stack,mode", [("shadow", "active"), ("active", "shadow")])
def test_shadow_never_promotes_or_interferes_with_active_forecasts(run, stack, mode):
    s3, ecs, settings, begin, stage = run
    settings.update(mode=stack, roster_mode=mode)
    if stack == "active":
        assert begin()["kind"] == "inference"
    request = begin(request={"roster_only": True})
    assert request["roster_mode"] == "shadow"
    stage(request)
    receipt = control.finish(s3, Dynamo(), ecs, settings, request["run_id"])
    assert receipt["mode"] == "shadow" and receipt["roster_only"]
    control.verify(s3, ecs, settings, request["run_id"])
    assert "maintenance/shadow/roster.json" in s3.objects
    assert "maintenance/status/roster.json" not in s3.objects
    assert any(k.startswith("maintenance/shadow/football/") for k in s3.objects)
    assert not any(k.startswith("football/") for k in s3.objects)


@pytest.mark.parametrize("verified", [False, True])
def test_resume_cannot_start_inference_on_an_unverified_or_superseded_roster(run, verified):
    s3, ecs, settings, begin, stage = run
    request = begin()
    stage(request)
    run_id = request["run_id"]
    receipt = control.finish(s3, Dynamo(), ecs, settings, run_id)
    retry = {"resume_run_id": run_id}
    # A lost Verify invocation must repeat the roster phase, not start inference.
    assert begin(request=retry) == request
    if verified:
        control.verify(s3, ecs, settings, run_id)
    replacement = roster_release.stage(
        s3,
        "bucket",
        {k: b"next" for k in roster_release._FILES},
        season=2026,
        week=3,
        as_of=storage.now_iso(),
        previous=receipt["roster_release_id"],
    )
    roster_release.promote(s3, "bucket", replacement)
    if verified:
        with pytest.raises(RuntimeError, match="superseded"):
            begin(request=retry)
    else:
        with pytest.raises(RuntimeError, match="superseded"):
            control.verify(s3, ecs, settings, run_id)
        assert begin(request=retry) == request
    assert storage.run_key(request["inference_id"], "request.json") not in s3.objects


def test_rehearsal_mode_is_rechecked_before_and_after_roster_verification(run):
    s3, ecs, settings, begin, stage = run
    settings["mode"] = "shadow"
    arguments = {"expected_mode": "shadow", "check_sources": True}
    request = begin(request=arguments)
    stage(request)
    control.finish(s3, Dynamo(), ecs, settings, request["run_id"])
    control.verify(s3, ecs, settings, request["run_id"])
    settings["mode"] = "active"
    with pytest.raises(ValueError, match="mode changed"):
        begin(request=arguments)
    settings["mode"] = "shadow"
    assert begin(request=arguments)["kind"] == "inference"


@pytest.mark.parametrize("change", [{"mode": "active"}, {"roster_mode": "off"}])
def test_ordinary_handoff_cannot_cross_a_cutover(run, change):
    s3, ecs, settings, begin, stage = run
    settings["mode"] = "shadow"
    request = begin()
    stage(request)
    control.finish(s3, Dynamo(), ecs, settings, request["run_id"])
    control.verify(s3, ecs, settings, request["run_id"])
    settings.update(change)
    with pytest.raises(ValueError, match="Saved run"):
        begin(request={"resume_run_id": request["run_id"]})
    assert storage.run_key(request["inference_id"], "request.json") not in s3.objects


def test_disabled_or_changed_mode_cannot_publish_candidates(run):
    s3, ecs, settings, begin, stage = run
    request = begin()
    stage(request)
    settings["roster_mode"] = "off"
    with pytest.raises(ValueError, match="enabled roster"):
        begin(request={"roster_only": True})
    with pytest.raises(ValueError, match="mode changed"):
        control.finish(s3, Dynamo(), ecs, settings, request["run_id"])
    assert roster_release.current_manifest(s3, "bucket") is None


def test_extra_worker_starts_only_near_kickoff_or_when_due_for_refresh(run, monkeypatch):
    _, _, _, begin, _ = run
    trigger = {"game_day": True, "roster_only": True}
    assert begin(request=trigger)["kind"] == "roster"  # No current release
    now = datetime.now(UTC)
    metadata = {
        "as_of": now.isoformat(),
        "games": [{"kickoff": (now + timedelta(hours=3)).isoformat()}],
    }
    monkeypatch.setattr(roster_release, "load_metadata", lambda *args: metadata)
    assert "skipped" in begin(execution_id="extra", request=trigger)
    assert begin(execution_id="scheduled")["kind"] == "roster"
    assert begin(execution_id="manual", request={"roster_only": True})["kind"] == "roster"
    metadata["as_of"] = (now - timedelta(hours=5)).isoformat()
    assert begin(execution_id="stale", request=trigger)["kind"] == "roster"
    metadata["as_of"] = now.isoformat()
    metadata["games"].append({"kickoff": (now + timedelta(minutes=90)).isoformat()})
    assert begin(execution_id="gameday", request=trigger)["kind"] == "roster"


def test_verified_offseason_does_not_replace_roster(run, monkeypatch):
    s3, ecs, settings, begin, stage = run
    monkeypatch.setattr(publish_rosters, "stage_current", lambda *a, **k: None)
    request = begin()
    stage(request)
    control.finish(s3, Dynamo(), ecs, settings, request["run_id"])
    control.verify(s3, ecs, settings, request["run_id"])
    assert begin()["roster_release_id"] is None
    assert roster_release.CURRENT not in s3.writes
    trigger = {"game_day": True, "roster_only": True}
    assert "skipped" in begin(execution_id="extra", request=trigger)
    key = "maintenance/status/roster.json"
    receipt, _ = storage.get_json(s3, "bucket", key)
    receipt["published_at"] = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    put_json(s3, "bucket", key, receipt)
    assert begin(execution_id="expired", request=trigger)["kind"] == "roster"


def test_watchdog_checks_roster_age_independently_from_forecast(run):
    s3, ecs, settings, begin, stage = run
    request = begin()
    stage(request)
    control.finish(s3, Dynamo(), ecs, settings, request["run_id"])
    now = datetime.now(UTC)
    stamp = now.isoformat()
    put_json(
        s3,
        "bucket",
        "maintenance/status/source-check.json",
        {"checked_at": stamp, "status": "complete"},
    )
    put_json(s3, "bucket", "maintenance/status/weekly.json", {"verified_at": stamp})
    payload = {
        **forecast(),
        "inputs_fetched_at": stamp,
        "freshness": {"status": "fresh"},
        "roster_release_id": "some",
    }
    healthy = control.watchdog(s3, settings, fetcher=lambda _: payload, now=now)
    assert healthy["ok"]
    assert healthy["roster_counts"] == {"RosterMissingPlayerIds": 25, "RosterUnresolvedActive": 2}
    now += timedelta(hours=5)
    payload["inputs_fetched_at"] = now.isoformat()
    result = control.watchdog(s3, settings, fetcher=lambda _: payload, now=now)
    assert result["problems"] == ["Roster release missing or overdue"]
    payload.update(available=False, reason="offseason")
    assert control.watchdog(s3, settings, fetcher=lambda _: payload, now=now)["ok"]
