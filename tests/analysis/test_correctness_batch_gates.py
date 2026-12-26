"""Diagnostic image tests use fake dispatch, storage and GPU reports only."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from src.analysis import correctness_batch_gates as gates

pytestmark = pytest.mark.unit


@pytest.fixture
def batch(monkeypatch):
    monkeypatch.setenv("AWS_BATCH_JOB_ID", "fake")
    monkeypatch.setenv("AWS_BATCH_JOB_ATTEMPT", "2")
    monkeypatch.setenv("S3_BUCKET", "sandbox")
    monkeypatch.setenv("FF_DATA_RELEASE", "a" * 64)
    monkeypatch.setattr(gates, "source_identity", lambda _: "b" * 40)


def test_ab_dispatch_requires_explicit_spec_and_immutable_release(batch, monkeypatch):
    command = ["--position", "RB", "--mode", "tune"]
    run = Mock(side_effect=SystemExit(0))
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", "b" * 40)
    monkeypatch.setattr(gates.os, "execv", run)
    monkeypatch.delenv("FF_TUNE_AB_SPEC", raising=False)
    with pytest.raises(SystemExit, match="2"):
        gates.main(command)
    monkeypatch.setenv("FF_TUNE_AB_SPEC", "src.tuning.ab_correctness_affected")
    with pytest.raises(SystemExit, match="2"):
        gates.main(["--position", "RB", "--mode", "train"])
    with pytest.raises(SystemExit, match="0"):
        gates.main(command)
    run.assert_called_once_with(sys.executable, [sys.executable, "-m", "src.batch.train", *command])
    assert gates.os.environ["FF_TRAIN_GIT_SHA"] == "b" * 40


@pytest.mark.parametrize("target", ["numerical_gpu", "numerical_cpu", "unit"])
def test_dry_run_does_not_need_remote_credentials(target, monkeypatch, capsys):
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setenv("FF_DATA_RELEASE", "c" * 64)
    assert gates.main(["--target", target, "--dry-run"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["aws_calls"] == 0
    assert plan["data_release"] == ("c" * 64 if target == "unit" else None)
    if target != "unit":
        assert "0" in plan["command"]
        assert ("not native_mps and not native_cuda" in plan["command"]) == (
            target == "numerical_cpu"
        )


@pytest.mark.parametrize(
    "args",
    [
        ["--target", "preparedata"],
        ["--target", "unit", "--data-release", "legacy"],
        ["--target", "unit"],
        ["--target", "numerical_cpu", "--result-prefix", "models"],
        ["--target", "numerical_gpu", "--result-prefix", "diagnostics/correctness/../models"],
    ],
)
def test_no_legacy_data_or_production_publish_paths(args):
    with pytest.raises(SystemExit, match="2"):
        gates.main([*args, "--dry-run"])


def test_credentials_and_dispatch_settings_stay_outside_test_process(tmp_path):
    parent = {
        "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI": "not-forwarded",
        "AWS_ACCESS_KEY_ID": "not-forwarded",
        "FF_TUNE_AB_SPEC": "not-forwarded",
        "S3_BUCKET": "not-forwarded",
        "FF_MODEL_S3_BUCKET": "not-forwarded",
    }
    env = gates.test_environment(parent, tmp_path, "cpu")
    assert "not-forwarded" not in env.values()
    assert env["AWS_ACCESS_KEY_ID"] == "testing"
    assert env["AWS_EC2_METADATA_DISABLED"] == "true"
    assert env["CUDA_VISIBLE_DEVICES"] == ""


def test_gpu_requires_every_native_check_and_no_skips(tmp_path):
    path = tmp_path / "junit.xml"
    results = "".join(f'<testcase name="{name}"/>' for name in gates.CUDA_TESTS)
    path.write_text(f"<testsuite>{results}</testsuite>")
    counts = gates.junit_counts(path)
    assert gates.suite_passed("numerical_gpu", 0, counts)
    assert not gates.suite_passed("numerical_gpu", 0, dict(counts, native_cuda=[]))
    assert not gates.suite_passed("numerical_gpu", 0, dict(counts, skipped=1))
    assert not gates.suite_passed("numerical_cpu", 0, {})
    assert not gates.suite_passed("unit", 0, {"tests": 2, "skipped": 2})
    assert not gates.suite_passed("unit", 1, counts)


def test_failed_sealed_input_is_recorded_without_running_tests(batch, monkeypatch):
    import boto3

    uploaded = []

    def upload(path, bucket, key):
        if key.endswith("receipt.json"):
            uploaded.append((bucket, key, json.loads(Path(path).read_text())))

    monkeypatch.setattr(boto3, "client", lambda _: Mock(upload_file=upload))
    monkeypatch.setattr(gates, "hydrate_release", Mock(side_effect=ValueError("bad digest")))
    suite = Mock()
    monkeypatch.setattr(gates, "run_suite", suite)
    assert gates.main(["--target", "unit"]) == 1
    suite.assert_not_called()
    [(bucket, key, receipt)] = uploaded
    assert bucket == "sandbox"
    assert key.endswith("/unit/fake/attempt-2/receipt.json")
    assert not receipt["passed"]
    assert receipt["data_release"] == "a" * 64
    assert receipt["image_source_sha"] == "b" * 40
    assert "bad digest" in receipt["error"]
