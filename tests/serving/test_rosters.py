"""The directory is an independent, read-only projection of a verified release."""

import json
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.artifacts import roster_release, snapshot_runtime
from src.contracts.api import validate_response
from src.serving import rosters
from src.serving.app import create_app

pytestmark = pytest.mark.unit
FIXTURE = Path(__file__).resolve().parents[2] / "ios/Tests/Fixtures/rosters.json"


def make_app(monkeypatch, mode, bucket="test"):
    monkeypatch.setenv("FF_ROSTER_MODE", mode)
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", bucket)
    return create_app(config={"TESTING": True, "ALLOW_RUNTIME_INFERENCE": False})


@pytest.mark.parametrize(("mode", "bucket"), [("off", "test"), ("shadow", "test"), ("active", "")])
def test_hidden_when_disabled(monkeypatch, mode, bucket):
    application = make_app(monkeypatch, mode, bucket)
    remote = Mock()
    monkeypatch.setattr(rosters.boto3, "client", remote)
    cache = application.extensions["ffp_rosters"]
    cache.start(threading.Event())
    cache.refresh()
    client = application.test_client()
    assert b'data-rosters="disabled"' in client.get("/").data
    assert not client.get("/api/contract").json.get("rosters_enabled")
    response = client.get("/api/rosters")
    assert response.status_code == 503
    validate_response("/api/rosters", response.json, response.status_code)
    remote.assert_not_called()


def test_roster_serves_verified_release_and_keeps_last_good(monkeypatch):
    directory = json.loads(FIXTURE.read_text())
    validate_response("/api/rosters", directory)
    directory.pop("refresh_failed")
    directory.pop("stale")
    directory["as_of"] = (datetime.now(UTC) - timedelta(hours=5)).isoformat()
    application = make_app(monkeypatch, "active")
    client = application.test_client()
    assert b'data-rosters="enabled"' in client.get("/").data
    assert client.get("/api/contract").json["rosters_enabled"]
    monkeypatch.setattr(
        snapshot_runtime,
        "_discard_invalidated_generation",
        lambda: pytest.fail("roster requests must not access prediction snapshots"),
    )
    cache = application.extensions["ffp_rosters"]
    s3 = object()
    monkeypatch.setattr(rosters.boto3, "client", lambda *a, **kw: s3)
    read = Mock(
        side_effect=[
            RuntimeError("private failure"),
            directory,
            ValueError("bad checksum"),
            dict(directory, players=[{"espn_id": "123"}]),
            None,
            dict(directory, as_of=datetime.now(UTC).isoformat(), release_id="new"),
        ]
    )
    monkeypatch.setattr(roster_release, "load_directory", read)

    cache.refresh()
    unavailable = client.get("/api/rosters")
    assert unavailable.status_code == 503
    assert b"private" not in unavailable.data
    cache.refresh()
    response = client.get("/api/rosters")
    assert response.json == dict(directory, stale=True, refresh_failed=False)
    assert response.headers["Cache-Control"] == "no-cache"
    conditional = {"If-None-Match": response.headers["ETag"]}
    assert client.get("/api/rosters", headers=conditional).status_code == 304
    assert read.call_count == 2
    assert client.post("/api/rosters").status_code == 405

    for _ in range(2):
        cache.refresh()
        retained = client.get("/api/rosters", headers=conditional)
        assert retained.json == dict(directory, stale=True, refresh_failed=True)
    cache.refresh()
    read.assert_called_with(s3, "test", known_release=directory["release_id"])
    assert client.get("/api/rosters", headers=conditional).status_code == 304
    cache.refresh()
    updated = client.get("/api/rosters", headers=conditional)
    assert updated.json["release_id"] == "new"
    assert not updated.json["stale"]
    assert not updated.json["refresh_failed"]
    assert make_app(monkeypatch, "active").test_client().get("/api/rosters").status_code == 503
