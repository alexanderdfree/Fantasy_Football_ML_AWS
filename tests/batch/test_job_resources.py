"""Batch attempt boundaries and one-shot cache policy."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src.batch import job_resources, train
from src.shared import feature_cache

pytestmark = pytest.mark.unit


@pytest.fixture
def job(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "fixture-bucket")
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "job-a")
    monkeypatch.setenv("AWS_BATCH_JOB_ATTEMPT", "2")
    monkeypatch.delenv("FF_FEATURE_CACHE_DISABLE", raising=False)
    monkeypatch.delenv("FF_FEATHER_CACHE_DISABLE", raising=False)
    return SimpleNamespace(position="RB", branch="nn", mode="train", ablation=None, dry_run=False)


@pytest.mark.parametrize("branch", ["nn", "cpu", "full", "merge"])
def test_one_record_after_upload(job, branch, monkeypatch, capsys):
    def execute(args, parser, seeds, record, bucket):
        assert bucket == "fixture-bucket"
        assert args.branch == branch
        assert feature_cache._disabled() == (branch != "merge")
        assert (os.getenv("FF_FEATHER_CACHE_DISABLE") == "1") == (branch != "merge")
        print("upload complete")

    monkeypatch.setattr(train, "_run_training", execute)
    monkeypatch.setattr(
        "sys.argv", ["train", "--position", "RB", "--branch", branch, "--split-run-id", "test"]
    )
    train.main()
    first, middle, last = capsys.readouterr().out.splitlines()
    assert middle == "upload complete"
    start = json.loads(first)
    assert start["event"] == "batch_resources_start"
    assert start["status"] == "started"
    record = json.loads(last)
    assert record["event"] == "batch_resources"
    assert record["status"] == "succeeded"
    for key in ("job_id", "attempt", "build_plan_id", "position", "branch"):
        assert record[key] == start[key]
    assert record["job_id"] == "job-a"
    assert record["attempt"] == "2"
    assert record["position"] == "RB" and record["branch"] == branch
    assert record.keys() >= {
        "cpu_util_cores",
        "cgroup_peak_gb",
        "disk_read_bytes",
        "disk_write_bytes",
    }
    assert "FF_FEATHER_CACHE_DISABLE" not in os.environ
    assert "FF_FEATURE_CACHE_DISABLE" not in os.environ


@pytest.mark.parametrize("failure", [None, "start", "stop"])
def test_attempt_errors_survive_telemetry_failure(job, failure, monkeypatch, capsys):
    if failure:
        fake = Mock()
        fake.start.return_value = fake
        getattr(fake, failure).side_effect = RuntimeError("telemetry")
        monkeypatch.setattr(job_resources, "ResourceProbe", Mock(return_value=fake))
    with pytest.raises(ValueError, match="upload error"), job_resources.batch_execution(job):
        raise ValueError("upload error")
    assert "FF_FEATURE_CACHE_DISABLE" not in os.environ
    record = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert record["status"] == "failed"
    assert record.get("probe_error") == failure


@pytest.mark.parametrize("mode", ["ec2", "ablation", "dry_run", "tune"])
def test_preserve_persistent_and_experiment_caches(job, mode, monkeypatch, capsys):
    if mode == "ec2":
        monkeypatch.delenv("AWS_BATCH_JOB_ID")
    elif mode == "tune":
        job.mode = "tune"
    else:
        setattr(job, mode, True)
    with job_resources.batch_execution(job) as record:
        assert record is None
        assert not feature_cache._disabled()
        assert "FF_FEATHER_CACHE_DISABLE" not in os.environ
    assert not capsys.readouterr().out


def test_batch_cache_bypass_and_explicit_override(job, monkeypatch, tmp_path):
    split = tmp_path / "train.parquet"
    feather = tmp_path / "train.parquet.feather"
    frame = pd.DataFrame({"week": [1, 2], "tag": ["a", "b"]})
    frame.to_parquet(split)
    with job_resources.batch_execution(job):
        pd.testing.assert_frame_equal(train._read_parquet_cached(str(split)), frame)
        assert not feather.exists()
    monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "0")
    monkeypatch.setenv("FF_FEATHER_CACHE_DISABLE", "0")
    with job_resources.batch_execution(job):
        assert not feature_cache._disabled()
        pd.testing.assert_frame_equal(train._read_parquet_cached(str(split)), frame)
        assert feather.exists()
    assert os.environ["FF_FEATURE_CACHE_DISABLE"] == "0"
    assert os.environ["FF_FEATHER_CACHE_DISABLE"] == "0"


def test_device_peaks_use_sidecar_samples(tmp_path):
    path = tmp_path / "gpu.csv"
    path.write_text("time,util,bandwidth,used\nt1,0,0,110\nt2,80,70,601\nt3,nan,0,nan\n")
    record = {}
    job_resources.record_gpu_samples(record, path)
    assert record == {
        "gpu_samples": 2,
        "gpu_util_avg_pct": 40,
        "gpu_util_peak_pct": 80,
        "gpu_device_peak_mib": 601,
    }
    job_resources.record_gpu_samples(record, tmp_path / "missing")
    assert record["gpu_profile_unavailable"]


@pytest.mark.parametrize(
    ("branch", "enabled", "expected"),
    [("cpu", "1", True), ("nn", "1", True), ("nn", "0", False), ("merge", "1", False)],
)
def test_handoff_opt_in_runs_after_verification_with_local_cache_disabled(
    job, branch, enabled, expected, monkeypatch, capsys
):
    from src.orchestration.datasets import DATA_RELEASE_FORMAT, content_id
    from src.shared import shared_prepared

    sha = "a" * 40
    plan = {"dataset_id": "verified", "data_format": DATA_RELEASE_FORMAT}
    monkeypatch.setenv("FF_BUILD_PLAN_ID", content_id(plan))
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", sha)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("FF_SPLIT_RUN_ID", "split")
    monkeypatch.setenv("FF_BATCH_SHARED_PREPARED", enabled)
    monkeypatch.setattr("sys.argv", ["train", "--position", "RB", "--branch", branch])
    monkeypatch.setattr("src.artifacts.source.image_source_sha", lambda: sha)
    monkeypatch.setattr(train.boto3, "client", Mock())
    monkeypatch.setattr(train, "verify_training_plan", Mock(return_value=plan))
    prepare = Mock()
    monkeypatch.setattr("src.artifacts.publication.prepare_training", prepare)

    enable = shared_prepared.enable_handoff

    def on_handoff(**kwargs):
        prepare.assert_called_once()
        assert feature_cache._disabled()
        enable(**kwargs)

    handoff = Mock(side_effect=on_handoff)
    monkeypatch.setattr(shared_prepared, "enable_handoff", handoff)
    monkeypatch.setattr(train, "_assert_gpu", Mock())
    monkeypatch.setattr(train, "seed_everything", Mock(side_effect=RuntimeError("test preflight")))
    with pytest.raises(RuntimeError, match="test preflight"):
        train.main()
    if expected:
        handoff.assert_called_once_with(
            plan=plan, bucket="test-bucket", position="RB", branch=branch, split_run_id="split"
        )
    else:
        handoff.assert_not_called()
    assert shared_prepared.take_handoff("RB", branch) is None
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["status"] == "failed"
