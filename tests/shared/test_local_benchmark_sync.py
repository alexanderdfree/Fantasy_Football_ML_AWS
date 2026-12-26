"""Shared benchmark mirror contract, with best-effort local and strict Batch uploads."""

from __future__ import annotations

from unittest import mock

import pytest


@pytest.mark.unit
def test_upload_history_noop_when_bucket_unset(monkeypatch, tmp_path, capsys):
    """Without ``FF_MODEL_S3_BUCKET``, the helper must not call boto3 and must
    print a visible skip notice so the no-op is never silent."""
    import src.benchmarking.benchmark as lb

    monkeypatch.delenv("FF_MODEL_S3_BUCKET", raising=False)
    sentinel = mock.Mock(side_effect=AssertionError("boto3.client should NOT be called"))
    with mock.patch("boto3.client", sentinel):
        lb.upload_history(str(tmp_path / "anything.json"))
    sentinel.assert_not_called()
    assert "skipping cloud sync" in capsys.readouterr().out


@pytest.mark.unit
def test_upload_history_uploads_with_expected_key(monkeypatch, tmp_path, capsys):
    """With env set, calls ``s3.upload_file(local, bucket, key)`` where
    ``key = {prefix}/benchmark_history/{basename(local_path)}`` — the same key the
    serving container reads from."""
    import src.benchmarking.benchmark as lb

    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "my-bucket")
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "models")
    fake_s3 = mock.Mock()
    with mock.patch("boto3.client", return_value=fake_s3):
        lb.upload_history(str(tmp_path / "2026-05-29T02-10-55_ce7f535.json"))
    fake_s3.upload_file.assert_called_once_with(
        str(tmp_path / "2026-05-29T02-10-55_ce7f535.json"),
        "my-bucket",
        "models/benchmark_history/2026-05-29T02-10-55_ce7f535.json",
    )
    assert "s3://my-bucket/models/benchmark_history/" in capsys.readouterr().out


@pytest.mark.unit
def test_upload_history_strips_prefix_slashes(monkeypatch, tmp_path):
    """A trailing/leading slash on FF_MODEL_S3_PREFIX must not produce a
    double-slash in the resulting S3 key (S3 treats // as literal segments)."""
    import src.benchmarking.benchmark as lb

    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "my-bucket")
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "/nightly/v2/")
    fake_s3 = mock.Mock()
    with mock.patch("boto3.client", return_value=fake_s3):
        lb.upload_history(str(tmp_path / "x.json"))
    args = fake_s3.upload_file.call_args.args
    assert args[2] == "nightly/v2/benchmark_history/x.json"


@pytest.mark.unit
def test_upload_history_swallows_upload_error(monkeypatch, tmp_path, capsys):
    """The local JSON is durable even if S3 is unavailable."""
    import src.benchmarking.benchmark as lb

    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "my-bucket")
    fake_s3 = mock.Mock()
    fake_s3.upload_file.side_effect = RuntimeError("boom")
    local = str(tmp_path / "run.json")
    with mock.patch("boto3.client", return_value=fake_s3):
        lb.upload_history(local)
        with pytest.raises(RuntimeError, match="boom"):
            lb.upload_history(local, strict=True)
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert local in out


@pytest.mark.unit
def test_upload_history_region_fallback(monkeypatch, tmp_path):
    """Region resolves AWS_REGION -> AWS_DEFAULT_REGION -> us-east-1 inline (not
    imported from src/batch/launch.py, which would drag batch orchestration into
    the local tool's import graph)."""
    import src.benchmarking.benchmark as lb

    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "my-bucket")
    monkeypatch.delenv("AWS_REGION", raising=False)
    monkeypatch.delenv("AWS_DEFAULT_REGION", raising=False)
    fake_s3 = mock.Mock()
    with mock.patch("boto3.client", return_value=fake_s3) as factory:
        lb.upload_history(str(tmp_path / "x.json"))
    factory.assert_called_once_with("s3", region_name="us-east-1")

    monkeypatch.setenv("AWS_REGION", "eu-west-1")
    with mock.patch("boto3.client", return_value=fake_s3) as factory2:
        lb.upload_history(str(tmp_path / "y.json"))
    factory2.assert_called_once_with("s3", region_name="eu-west-1")
