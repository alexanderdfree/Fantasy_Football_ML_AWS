"""The canonical builder can stage its output without publishing production state."""

import hashlib
import io
import json
import tarfile
from pathlib import Path

import boto3
import pandas as pd
import pytest

from src.artifacts import model_sync, serving_snapshot, snapshot_runtime, snapshot_state
from src.data import release
from src.data.providers import snapshot as providers
from src.maintenance import control, storage, worker
from src.orchestration import datasets
from src.prediction import build_snapshot, comparison_snapshot, historical
from src.shared import evaluation_cohorts
from tests.artifacts.storage import MemoryS3 as S3
from tests.maintenance.test_activation import cache_files
from tests.maintenance.test_contracts import models

pytestmark = pytest.mark.unit


@pytest.fixture
def builder(monkeypatch, tmp_path):
    s3 = S3()
    pins = models(s3)
    dataset = "d" * 64
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "bucket")
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "models")
    monkeypatch.setenv("FF_DATA_RELEASE", dataset)
    monkeypatch.setenv("FF_DATASET_ID", dataset)
    monkeypatch.delenv("FF_BUILD_PLAN_ID", raising=False)
    monkeypatch.delenv("FF_LEGACY_RUN_ID", raising=False)
    monkeypatch.setattr(boto3, "client", lambda service: s3)
    monkeypatch.setattr(model_sync, "_repo_root", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(datasets, "materialize_dataset", lambda *a, **kw: calls.append("data"))
    monkeypatch.setattr(
        model_sync,
        "sync_models_from_s3",
        lambda: {"positions": [{"pos": p, "key": v["artifact"]["key"]} for p, v in pins.items()]},
    )
    owner = snapshot_state.ServingState()
    monkeypatch.setattr(snapshot_state, "ServingState", lambda **kw: owner)
    rows = pd.DataFrame(
        [
            {"position": p, **{f"{m}_pred_ppr": 1.0 for m in ("ridge", "nn", "attn_nn", "lgbm")}}
            for p in serving_snapshot.POSITIONS
        ]
    )
    monkeypatch.setattr(historical, "_ensure_metrics", lambda: owner.cache.update(results=rows))
    monkeypatch.setattr(
        providers, "assert_snapshot_sources_complete", lambda: calls.append("sources")
    )
    monkeypatch.setattr(evaluation_cohorts, "load_reference", lambda **kw: pd.DataFrame())
    monkeypatch.setattr(comparison_snapshot, "build_comparison_snapshot", lambda *a, **kw: {})
    cache = tmp_path / "cache"
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", cache)
    monkeypatch.setattr(
        historical,
        "_persist_cache_to_disk",
        lambda **kw: serving_snapshot.publish_local(cache, cache_files(b"verified-data")),
    )
    return s3, calls, tmp_path, dataset


def test_staging_runs_the_canonical_builder_without_remote_publication(builder):
    s3, calls, root, dataset = builder
    before = dict(s3.objects)
    target = root / "staged"
    assert build_snapshot.main(["--stage-directory", str(target)]) == 0
    assert calls == ["data", "sources"]
    assert s3.objects == before
    assert set(p.name for p in target.iterdir()) == {*serving_snapshot.FILES, "build.json"}
    build = json.loads((target / "build.json").read_text())
    assert build["dataset_id"] == dataset
    assert len(build["model_generations"]) == 6
    assert (target / "predictions.parquet").read_bytes() == b"verified-data"


def test_weekly_worker_fetches_each_pinned_archive_once_in_builder(builder, monkeypatch):
    s3, calls, root, dataset = builder
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        member = tarfile.TarInfo("model.bin")
        member.size = 3
        tar.addfile(member, io.BytesIO(b"abc"))
    body = archive.getvalue()
    for pin in storage.model_pins(s3, "bucket").values():
        key = pin["manifest_key"]
        manifest = json.loads(s3.objects[key])
        manifest["stable"].update(bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
        s3.objects[key] = storage.json_bytes(manifest)
        s3.objects[pin["artifact"]["key"]] = body
    request = {
        "source_sha": "f" * 40,
        "run_id": "a" * 64,
        "models": storage.model_pins(s3, "bucket"),
        "cache_pointer": {"etag": None},
    }
    fetched = []
    get = s3.get_object

    def track_download(*, Bucket, Key):
        if Key.endswith("/model.tar.gz"):
            fetched.append(Key)
        return get(Bucket=Bucket, Key=Key)

    def run(cmd, *, env, check):
        assert check
        if cmd[2] == "src.data.build":
            assert not {"FF_DATA_RELEASE", "FF_DATASET_ID", "FF_DATA_FORMAT"} & env.keys()
            calls.append("production")
            return
        assert cmd[2] == "src.prediction.build_snapshot"
        assert env["FF_DATA_RELEASE"] == dataset
        pins = Path(cmd[cmd.index("--stage-model-pins") + 1])
        assert json.loads(pins.read_bytes()) == request["models"]
        assert build_snapshot.main(cmd[3:]) == 0

    monkeypatch.setattr(s3, "get_object", track_download)
    monkeypatch.setattr(release, "publish_release", lambda *a, **kw: dataset)
    monkeypatch.setattr(
        model_sync, "sync_models_from_s3", lambda: pytest.fail("second model download")
    )
    result = worker.prepare_release(s3, "bucket", request, root=root, run=run)
    assert calls == ["production", "data", "sources"]
    assert sorted(fetched) == sorted(pin["artifact"]["key"] for pin in request["models"].values())
    for pos in storage.POSITIONS:
        model = root / "src" / pos.lower() / "outputs" / "models" / "model.bin"
        assert model.read_bytes() == b"abc"
    control.staged_cache(s3, "bucket", {**result, "request": request, "run_id": request["run_id"]})


@pytest.mark.parametrize("change", ["etag", "key", "bytes"])
def test_pins_must_match_the_canonical_generation_before_download(builder, change, monkeypatch):
    s3, _, root, _ = builder
    pins = storage.model_pins(s3, "bucket")
    if change == "etag":
        pins["RB"]["etag"] = "other"
    else:
        pins["RB"]["artifact"][change] = "different"
    pin_file = root / "pins.json"
    pin_file.write_bytes(storage.json_bytes(pins))
    monkeypatch.setattr(worker, "hydrate_models", lambda *a: pytest.fail("used stale pins"))
    with pytest.raises((ValueError, RuntimeError), match="pinned maintenance|changed during"):
        build_snapshot.main(
            ["--stage-directory", str(root / "staged"), "--stage-model-pins", str(pin_file)]
        )
    assert not (root / "staged").exists()


def test_staged_model_overrides_cannot_publish_directly(builder):
    with pytest.raises(SystemExit):
        build_snapshot.main(["--stage-model-pins", "pins.json"])


def test_default_builder_still_publishes_a_verified_generation(builder):
    s3, calls, root, dataset = builder
    assert build_snapshot.main([]) == 0
    pointer, manifest = serving_snapshot.verify_remote(s3, "bucket", expected_dataset_id=dataset)
    assert len(manifest["models"]) == 6
    assert pointer["generation"]


def test_incomplete_sources_cannot_create_a_staged_or_published_candidate(builder, monkeypatch):
    s3, calls, root, dataset = builder
    before = dict(s3.objects)

    def unavailable():
        raise RuntimeError("provider snapshot incomplete")

    monkeypatch.setattr(providers, "assert_snapshot_sources_complete", unavailable)
    with pytest.raises(RuntimeError, match="provider snapshot incomplete"):
        build_snapshot.main(["--stage-directory", str(root / "staged")])
    assert s3.objects == before
    assert not (root / "staged").exists()


def test_staging_rejects_modified_local_generation_bytes(tmp_path):
    root = tmp_path / "cache"
    generation = serving_snapshot.publish_local(root, cache_files(b"original"))
    (generation / "predictions.parquet").write_bytes(b"corruption")
    token = serving_snapshot.SnapshotBuild(None, (), None, "d" * 64)
    with pytest.raises(ValueError, match="checksum"):
        build_snapshot.stage_cache(root, token, tmp_path / "staged", generation=generation.name)
    assert not (tmp_path / "staged").exists()
