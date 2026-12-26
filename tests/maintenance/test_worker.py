"""Shared producer ordering and replay of a completed worker attempt."""

import json

import pandas as pd
import pytest

from src.artifacts.storage import put_json
from src.data import build
from src.maintenance import storage, worker
from tests.artifacts.storage import MemoryS3 as S3
from tests.maintenance.test_contracts import Dynamo, models

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("weeks", [1, 5])
def test_ci_and_aws_producer_uses_the_loaders_weekly_context(monkeypatch, tmp_path, weeks):
    from src import config
    from src.data import loader, preprocessing, release, split
    from src.data.providers.snapshot import snapshot_source
    from src.features import engineer

    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(config, "SEASONS", [2025])
    events = []
    injury = pd.DataFrame({"player_id": ["a"]})
    roster = pd.DataFrame({"season": [2025] * weeks, "week": range(1, weeks + 1)})

    @snapshot_source
    def weekly_rosters():
        return roster

    def load():
        events.append("raw")
        injury.to_parquet(tmp_path / "injuries_2025_2025.parquet")
        weekly_rosters().to_parquet(tmp_path / "rosters_weekly_2025_2025.parquet")
        return "raw"

    monkeypatch.setattr(loader, "load_raw_data", load)
    monkeypatch.setattr(
        release, "verify_historical_loader_inputs", lambda *_: events.append("verify")
    )
    monkeypatch.setattr(
        preprocessing, "preprocess", lambda df: events.append("preprocess") or "preprocessed"
    )

    def features(df, *, injuries_df, rosters_df):
        assert df == "preprocessed"
        pd.testing.assert_frame_equal(injuries_df, injury)
        pd.testing.assert_frame_equal(rosters_df, roster)
        events.append("features")
        return "features"

    monkeypatch.setattr(engineer, "build_features", features)
    monkeypatch.setattr(
        split,
        "temporal_split",
        lambda df: events.append("split") if df == "features" else pytest.fail("features bypassed"),
    )
    monkeypatch.setattr(release, "prewarm_training_dependencies", lambda: events.append("prewarm"))
    monkeypatch.setattr(release, "seal_inputs", lambda **kw: events.append("seal") or kw)
    if weeks == 1:
        with pytest.raises(ValueError, match="not weekly-granular"):
            build.build_training_data()
        assert events == ["raw", "verify"]
    else:
        assert build.build_training_data()["raw_dir"] == str(tmp_path)
        assert events == ["raw", "verify", "preprocess", "features", "split", "prewarm", "seal"]
    assert list((tmp_path / "provider_sources").glob("*.parquet"))


def test_completed_worker_retry_does_not_recompute_or_republish(monkeypatch, tmp_path):
    s3 = S3()
    calls = []
    request = {
        "run_id": "a" * 64,
        "kind": "inference",
        "source_sha": "b" * 40,
        "producer_sha": "c" * 64,
        "data_release": "d" * 64,
        "models": models(s3),
    }
    (tmp_path / "maintenance-image.json").write_text(
        json.dumps(
            {"source_sha": request["source_sha"], "data_producer_sha256": request["producer_sha"]}
        )
    )
    monkeypatch.setattr(
        worker,
        "produce_forecast",
        lambda *a, **k: calls.append("infer") or {"forecast": {"key": "staged"}},
    )
    first = worker.execute(
        s3, Dynamo(), bucket="bucket", table="table", request=request, root=tmp_path
    )
    second = worker.execute(
        s3, Dynamo(), bucket="bucket", table="table", request=request, root=tmp_path
    )
    assert first == second
    assert calls == ["infer"]
    assert all(not key.startswith("models/predictions_cache/") for key in s3.writes)


def test_worker_rejects_a_differently_baked_image(tmp_path):
    (tmp_path / "maintenance-image.json").write_text(
        json.dumps({"source_sha": "wrong", "data_producer_sha256": "recipe"})
    )
    with pytest.raises(ValueError, match="provenance"):
        worker.execute(
            S3(),
            Dynamo(),
            bucket="bucket",
            table="table",
            request={"run_id": "a" * 64, "source_sha": "expected", "producer_sha": "recipe"},
            root=tmp_path,
        )


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"sha256": "0" * 64}, "checksum mismatch"),
        ({"bytes": 2}, "size mismatch"),
        ({"smoke_passed": False}, "Unapproved model"),
    ],
)
def test_hydration_checks_pinned_bytes_before_extracting(tmp_path, monkeypatch, override, reason):
    from src.artifacts import model_sync

    s3 = S3()
    pins = models(s3)
    for pin in pins.values():
        pin["artifact"].update(override)
        s3.objects[pin["artifact"]["key"]] = b"bad"
    monkeypatch.setattr(model_sync, "_extract_tarball", lambda *a: pytest.fail("invalid bundle"))
    with pytest.raises(ValueError, match=reason):
        worker.hydrate_models(s3, "bucket", pins, tmp_path)


def test_shadow_source_check_does_not_refresh_production_health(monkeypatch, tmp_path):
    from src.maintenance import readiness, sources

    s3 = S3()
    request = {
        "run_id": "a" * 64,
        "kind": "inference",
        "mode": "shadow",
        "check_sources": True,
        "source_sha": "b" * 40,
        "producer_sha": "c" * 64,
        "models": models(s3),
    }
    (tmp_path / "maintenance-image.json").write_text(
        json.dumps(
            {"source_sha": request["source_sha"], "data_producer_sha256": request["producer_sha"]}
        )
    )
    monkeypatch.setattr(
        sources,
        "check_sources",
        lambda previous: {"status": "complete", "checked_at": storage.now_iso()},
    )
    monkeypatch.setattr(worker, "produce_forecast", lambda *a, **k: {"forecast": {"key": "staged"}})
    s3.objects["staged"] = b"{}"
    monkeypatch.setattr(
        readiness, "complete_report", lambda check, *a, **k: {**check, "readiness": "ready"}
    )
    worker.execute(s3, Dynamo(), bucket="bucket", table="table", request=request, root=tmp_path)
    assert "maintenance/shadow/source-check.json" in s3.objects
    assert "maintenance/status/source-check.json" not in s3.objects


def test_worker_bootstrap_uses_the_configured_aws_region(monkeypatch):
    import sys

    import boto3

    s3 = S3()
    run_id = "a" * 64
    key = storage.run_key(run_id, "request.json")
    put_json(s3, "bucket", key, {"run_id": run_id})
    calls = []

    def client(service, **options):
        calls.append((service, options))
        return s3 if service == "s3" else object()

    monkeypatch.setattr(boto3, "client", client)
    monkeypatch.setattr(
        worker,
        "execute",
        lambda *a, **k: {"run_id": run_id, "kind": "inference", "completed_at": storage.now_iso()},
    )
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "bucket")
    monkeypatch.setenv("FF_MAINTENANCE_LOCK_TABLE", "table")
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setattr(sys, "argv", ["worker", "--request-key", key])
    worker.main()
    assert calls == [
        ("s3", {"region_name": "us-west-2"}),
        ("dynamodb", {"region_name": "us-west-2"}),
    ]
