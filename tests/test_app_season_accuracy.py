"""The live tracker is a separate, read-only publication, even in artifact-only Flask."""

import io
import json
from unittest.mock import Mock

import pytest

from src.artifacts import snapshot_runtime
from src.contracts.api import MODEL_SOURCES, POSITIONS, SCORING_FORMATS
from src.serving import season_accuracy as tracker
from src.serving.app import create_app

pytestmark = pytest.mark.unit
URL = "/api/season_accuracy"


def _report():
    game = {
        "game_id": "2026_01_NE_SEA",
        "away_team": "NE",
        "home_team": "SEA",
        "completed": True,
        "status": "graded",
        "kickoff": "2026-09-10T00:20:00Z",
        "generated_at": "2026-09-09T23:25:00Z",
        "published_at": "2026-09-09T23:30:00Z",
        "sha256": "a" * 64,
        "n": 1,
        "projected": 2,
    }
    reports = {}
    for i, scoring in enumerate(SCORING_FORMATS):
        scores = {}
        for pos in ("ALL", *POSITIONS):
            n = int(pos in ("ALL", "WR"))
            metrics = dict.fromkeys(("mae", "rmse", "bias"), float(i) if n else None)
            scores[pos] = {
                "n": n,
                "projected": 2 * n,
                "models": dict.fromkeys(MODEL_SOURCES, metrics),
            }
        reports[scoring] = {
            "schema_version": 1,
            "season": 2026,
            "as_of": "2026-09-11T12:00:00Z",
            "scoring": scoring,
            "summary": scores,
            "weeks": [{"week": 1, "games": [game.copy()], "by_position": scores}],
        }
    return reports


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.delenv("FF_MODEL_S3_BUCKET", raising=False)
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", tmp_path)
    return create_app(config={"TESTING": True, "ALLOW_RUNTIME_INFERENCE": False}).test_client()


def test_serves_selected_format_without_historical_cache(tmp_path, client):
    reports = _report()
    (tmp_path / tracker.FILENAME).write_text(json.dumps(reports))
    for scoring in (*SCORING_FORMATS, "invalid"):
        response = client.get(URL, query_string={"scoring": scoring})
        assert response.status_code == 200
        assert response.headers["Cache-Control"] == "no-cache"
        assert response.get_json() == reports.get(scoring, reports["ppr"])


def test_missing_and_malformed_report_do_not_expose_internals(client, tmp_path, monkeypatch):
    monkeypatch.setattr(tracker, "_REFRESH_SECONDS", 0)
    for body in (None, b'{"ppr":', b"{}"):
        if body:
            (tmp_path / tracker.FILENAME).write_bytes(body)
        response = client.get(URL)
        assert response.status_code == 503
        assert response.get_json() == {"error": "Season tracker is temporarily unavailable"}


@pytest.mark.parametrize(
    "failure",
    [
        "clock",
        "score",
        "shape",
        "coverage",
        "pregame",
        "oversize",
        "game",
        "count",
        "status",
        "position",
    ],
)
def test_bad_updates_never_replace_valid_copy(client, tmp_path, monkeypatch, failure):
    monkeypatch.setattr(tracker, "_REFRESH_SECONDS", 0)
    reports = _report()
    path = tmp_path / tracker.FILENAME
    path.write_text(json.dumps(reports))
    original = client.get(URL).get_json()
    standard = reports["standard"]
    if failure == "clock":
        standard["as_of"] = "2026-12-10T12:00:00Z"
    elif failure == "score":
        standard["summary"]["WR"]["models"]["ridge"]["mae"] = float("nan")
    elif failure == "shape":
        standard["weeks"][0]["by_position"].pop("K")
    elif failure == "coverage":
        standard["summary"]["WR"]["projected"] = 0
    elif failure == "pregame":
        game = standard["weeks"][0]["games"][0]
        game["published_at"] = game["kickoff"]
    elif failure == "game":
        standard["weeks"][0]["games"][0]["game_id"] = "other"
    elif failure == "count":
        standard["summary"]["ALL"]["projected"] = 3
    elif failure == "position":
        scores = standard["summary"]
        scores["WR"], scores["TE"] = scores["TE"], scores["WR"]
        standard["weeks"][0]["by_position"] = scores
    elif failure == "status":
        standard["weeks"][0]["games"][0]["status"] = "pending_results"
    else:
        monkeypatch.setattr(tracker, "_MAX_BYTES", 100)
    path.write_text(json.dumps(reports))
    assert client.get(URL).get_json() == {**original, "refresh_failed": True}


def test_remote_cache_ttl_recovery_and_source_separation(client, monkeypatch, tmp_path):
    data = _report()
    (tmp_path / tracker.FILENAME).write_text(json.dumps(data))
    body = json.dumps(data).encode()
    stream = io.BytesIO(body)
    s3 = Mock()
    s3.get_object.return_value = {"Body": stream, "ContentLength": len(body)}
    monkeypatch.setattr(tracker.upcoming_transfer, "_client", lambda: s3)
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "primary")
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "/foo/")
    now = 1
    monkeypatch.setattr(tracker, "monotonic", lambda: now)

    assert client.get(URL).get_json() == data["ppr"]
    assert client.get(URL + "?scoring=standard").get_json() == data["standard"]
    s3.get_object.assert_called_once_with(
        Bucket="primary", Key="foo/predictions_cache/season_accuracy_2026.json"
    )
    assert stream.closed

    now += tracker._REFRESH_SECONDS
    s3.get_object.side_effect = OSError("private bucket info")
    assert client.get(URL).get_json() == {**data["ppr"], "refresh_failed": True}
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "secondary")
    assert client.get(URL).status_code == 503  # No local or primary-bucket fallback.
    now += tracker._REFRESH_SECONDS
    s3.get_object.side_effect = None
    s3.get_object.return_value = {"Body": io.BytesIO(body), "ContentLength": len(body)}
    assert client.get(URL).get_json() == data["ppr"]
    monkeypatch.delenv("FF_MODEL_S3_PREFIX")
    s3.get_object.return_value = {"Body": io.BytesIO(body), "ContentLength": len(body) + 1}
    assert client.get(URL).status_code == 503
    assert s3.get_object.call_args.kwargs["Key"] == "models/predictions_cache/" + tracker.FILENAME
