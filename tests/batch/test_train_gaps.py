"""Additional coverage for ``src/batch/train.py`` gap branches.

Existing tests (``test_launch.py``, ``test_train.py``, ``test_batch_e2e.py``)
cover the happy path + most of argparse. This file fills in:

- ``_download_if_stale`` head_object exception branch
- ``sync_raw_data`` paginator loop
- ``_validate_remote_tarball`` missing-bench / not-a-regular-file /
  malformed-JSON / missing-NN-weights branches
- ``_run_rb_gate_ablation`` — mocks ``run`` so all three
  variants complete in-process, with + without gate-AUC rows
- the ``--ablation rb-gate`` CLI dispatch path
- the ``result is None`` RuntimeError branch
- the missing-src-model-dir warning branch
"""

from __future__ import annotations

import io
import json
import tarfile
from unittest import mock

import pytest

# --------------------------------------------------------------------------
# _download_if_stale
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_download_if_stale_falls_back_on_head_object_exception(tmp_path, capsys):
    """head_object raises → message logged + unconditional download."""
    from src.batch.train import _download_if_stale

    local_path = tmp_path / "sub" / "file.parquet"

    class _FakeS3:
        def head_object(self, Bucket, Key):
            raise RuntimeError("boto3 head_object 500")

        def download_file(self, bucket, key, dest):
            with open(dest, "w") as f:
                f.write("ok")

    _download_if_stale(_FakeS3(), "bucket", "path/file", str(local_path))
    out = capsys.readouterr().out
    assert "head_object failed" in out
    assert local_path.exists()


@pytest.mark.unit
def test_download_if_stale_cache_hit_skips_download(tmp_path, capsys):
    """Matching ETag sidecar → no download call fired."""
    from src.batch.train import _download_if_stale

    local_path = tmp_path / "file.parquet"
    local_path.write_text("cached data")
    (tmp_path / "file.parquet.etag").write_text("etag-abc")

    class _FakeS3:
        def head_object(self, Bucket, Key):
            return {"ETag": "etag-abc"}

        def download_file(self, *a, **k):
            raise AssertionError("download_file should not be called on cache hit")

    _download_if_stale(_FakeS3(), "bucket", "path/file", str(local_path))
    assert "[cache] hit" in capsys.readouterr().out


# --------------------------------------------------------------------------
# sync_raw_data
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_sync_raw_data_downloads_every_parquet_key(monkeypatch, tmp_path):
    monkeypatch.setenv("FF_DATA_RELEASE", "legacy")
    """Paginator yields pages of objects; only .parquet keys trigger download."""
    from src.batch import train as t

    monkeypatch.chdir(tmp_path)

    pages = [
        {
            "Contents": [
                {"Key": "data/raw/weekly_2012_2025.parquet"},
                {"Key": "data/raw/README.md"},  # non-parquet, skipped
                {"Key": "data/raw/schedules_2012_2025.parquet"},
            ]
        }
    ]

    downloaded: list[str] = []

    class _FakePaginator:
        def paginate(self, Bucket, Prefix):
            yield from pages

    class _FakeS3:
        def get_paginator(self, name):
            return _FakePaginator()

        def head_object(self, Bucket, Key):
            return {"ETag": "etag-" + Key.split("/")[-1]}

        def download_file(self, bucket, key, dest):
            downloaded.append(key)
            import os

            os.makedirs(tmp_path / "data" / "raw", exist_ok=True)
            with open(dest, "w") as f:
                f.write("ok")

    monkeypatch.setattr(t.boto3, "client", lambda name: _FakeS3())
    t.sync_raw_data("ff-bucket")
    assert sorted(downloaded) == [
        "data/raw/schedules_2012_2025.parquet",
        "data/raw/weekly_2012_2025.parquet",
    ]


# --------------------------------------------------------------------------
# _validate_remote_tarball
# --------------------------------------------------------------------------


def _make_tarball_bytes(members: dict[str, bytes]) -> bytes:
    """Build an in-memory tar.gz with the given members."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _fake_s3_with_bytes(body: bytes):
    class _FakeS3:
        def get_object(self, Bucket, Key):
            return {"Body": io.BytesIO(body)}

    return _FakeS3()


@pytest.mark.unit
def test_validate_remote_tarball_raises_when_metrics_missing():
    from src.batch.train import _validate_remote_tarball

    body = _make_tarball_bytes(
        {"qb_multihead_nn.pt": b"weights", "nn_scaler.pkl": b"scaler", "nn_scaler_meta.json": b"{}"}
    )
    with pytest.raises(RuntimeError, match="missing benchmark_metrics.json"):
        _validate_remote_tarball(_fake_s3_with_bytes(body), "b", "k", "QB")


@pytest.mark.unit
def test_validate_remote_tarball_raises_on_invalid_metrics_json():
    from src.batch.train import _validate_remote_tarball

    body = _make_tarball_bytes(
        {
            "benchmark_metrics.json": b"{not valid json",
            "qb_multihead_nn.pt": b"weights",
            "nn_scaler.pkl": b"scaler",
            "nn_scaler_meta.json": b"{}",
        }
    )
    with pytest.raises(RuntimeError, match="not valid JSON"):
        _validate_remote_tarball(_fake_s3_with_bytes(body), "b", "k", "QB")


@pytest.mark.unit
def test_validate_remote_tarball_raises_when_nn_weights_missing():
    from src.batch.train import _validate_remote_tarball

    # Has benchmark_metrics but no nn weights → missing-files raise.
    body = _make_tarball_bytes({"benchmark_metrics.json": b'{"position": "QB"}'})
    with pytest.raises(RuntimeError, match="missing required files"):
        _validate_remote_tarball(_fake_s3_with_bytes(body), "b", "k", "QB")


# --------------------------------------------------------------------------
# _run_rb_gate_ablation
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_run_rb_gate_ablation_runs_all_variants(monkeypatch, capsys):
    """Post-M5 the container path delegates to ``src.tuning.ablate_rb_gate``'s
    six-variant ``VARIANTS`` dict (A/B/C/D/E/Bf) and its ``print_summary``.
    This test asserts every variant fires and the A/B/C original-decision
    branch ("keep gate on TDs") still prints when variant A wins big.
    """
    from src.batch import train as t
    from src.tuning import ablate_rb_gate

    n_variants = len(ablate_rb_gate.VARIANTS)
    # Canned per-variant FP MAE: variants A through Bf (sorted order). A wins
    # by 0.3 vs B → triggers original-decision "keep gate" branch.
    sorted_variants = sorted(ablate_rb_gate.VARIANTS)
    fp_mae_by_variant = {
        sorted_variants[0]: 4.10,  # variant A in sorted order
        **{v: 4.40 for v in sorted_variants[1:]},  # everyone else at 4.40
    }
    # Forcibly override B/C to ensure original-decision branch reads B=4.4, C=4.35
    fp_mae_by_variant["B"] = 4.40
    fp_mae_by_variant["C"] = 4.35

    calls: list[dict] = []

    def _canned_run_rb_pipeline(train_df, val_df, test_df, seed, config):
        variant_idx = len(calls)
        # Sorted order so test maps deterministically across runs.
        variant = sorted_variants[variant_idx]
        calls.append({"variant": variant, "seed": seed})
        fp_mae = fp_mae_by_variant[variant]
        return {
            "attn_nn_metrics": {
                "total": {"mae": fp_mae, "rmse": fp_mae * 1.3, "r2": 0.3},
                "rushing_tds": {"mae": 0.5, "gate_auc": 0.72},
                "receiving_tds": {"mae": 0.4, "gate_auc": 0.68},
                "receptions": {"mae": 1.1},
                "rushing_yards": {"mae": 15.0},
                "receiving_yards": {"mae": 14.0},
                "fumbles_lost": {"mae": 0.3},
            }
        }

    monkeypatch.setattr("src.rb.run_pipeline.run", _canned_run_rb_pipeline, raising=False)

    import pandas as pd

    dummy_df = pd.DataFrame({"x": [1]})
    t._run_rb_gate_ablation(dummy_df, dummy_df, dummy_df, seed=42)

    assert len(calls) == n_variants
    out = capsys.readouterr().out
    # Header from ablate_rb_gate.print_summary.
    assert "RB sparse-count head ablation — summary" in out
    assert "Gate AUCs" in out
    # Variant A wins big (4.10 vs B 4.40 → margin 0.30 ≥ 0.05) → "keep gate".
    assert "keep gate on TDs" in out
    # New-rule ranking line always prints when >1 row.
    assert "Count-target decision: variant" in out


@pytest.mark.unit
def test_run_rb_gate_ablation_drop_gate_when_margins_are_tiny(monkeypatch, capsys):
    """When every variant returns the same fp_mae, the original-decision
    branch ("Original decision (A/B/C, FP MAE)") should pick "drop gate"
    because margin_a == margin_c == 0 < 0.05 threshold.
    """
    from src.batch import train as t

    def _canned(train_df, val_df, test_df, seed, config):
        return {
            "attn_nn_metrics": {
                "total": {"mae": 4.30, "rmse": 5.5, "r2": 0.3},
                "rushing_tds": {"mae": 0.5},
                "receiving_tds": {"mae": 0.4},
                "receptions": {"mae": 1.1},
                "rushing_yards": {"mae": 15.0},
                "receiving_yards": {"mae": 14.0},
                "fumbles_lost": {"mae": 0.3},
            }
        }

    monkeypatch.setattr("src.rb.run_pipeline.run", _canned, raising=False)
    import pandas as pd

    t._run_rb_gate_ablation(pd.DataFrame({"x": [1]}), pd.DataFrame(), pd.DataFrame(), seed=1)
    out = capsys.readouterr().out
    # Decision must be drop, NOT keep — the inverse must not appear or the
    # threshold logic flipped.
    assert "drop gate on TDs" in out
    assert "keep gate on TDs" not in out
    # Margin lines confirm we're on the "below threshold" side: A and C both
    # exactly 0.000 vs B → max margin 0.000 < 0.05 threshold.
    assert "A=+0.000" in out
    assert "C=+0.000" in out


@pytest.mark.unit
def test_run_rb_gate_ablation_raises_if_attn_metrics_missing(monkeypatch):
    """Pipeline result without attn_nn_metrics → explicit RuntimeError.

    The post-M5 error message comes from ``ablate_rb_gate.run_variant``'s
    parent helper rather than the deleted local fork.
    """
    from src.batch import train as t

    monkeypatch.setattr(
        "src.rb.run_pipeline.run",
        lambda *a, **k: {"ridge_metrics": {"total": {"mae": 5.0}}},  # no attn
        raising=False,
    )
    import pandas as pd

    with pytest.raises(RuntimeError, match="could not find attn_nn_metrics"):
        t._run_rb_gate_ablation(pd.DataFrame({"x": [1]}), pd.DataFrame(), pd.DataFrame(), seed=1)


# --------------------------------------------------------------------------
# main: ablation dispatch + None-result + missing-src branch
# --------------------------------------------------------------------------


_UNSET = object()


def _stub_main_io(t, monkeypatch, *, runner_returns=_UNSET):
    """Stub S3 + data sync + parquet reads + the runner in one place.

    Pass ``runner_returns`` (can be ``None``) to replace ``get_runner`` with
    a stub whose inner callable returns that value; omit it to leave the
    runner in place (ablation test stubs the ablation function instead).
    """
    import pandas as pd

    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setattr(t, "sync_raw_data", lambda bucket: None)
    monkeypatch.setattr(t, "download_data", lambda *a, **k: None)
    monkeypatch.setattr(t, "upload_artifacts", lambda *a, **k: None)
    monkeypatch.setattr(t, "_assert_gpu", lambda pos: None)
    # On a CUDA-visible Windows box the nvidia-smi sidecar would open a POSIX
    # /tmp path; neutralise it so main() exercises the branch under test.
    monkeypatch.setattr(t, "_start_nvidia_smi_sidecar", lambda csv_path: None)
    monkeypatch.setattr(
        t.pd,
        "read_parquet",
        lambda path: pd.DataFrame({"player_id": ["P"], "season": [2024], "week": [1]}),
    )
    if runner_returns is not _UNSET:
        for name in (
            "FF_DATASET_ID",
            "FF_BUILD_PLAN_ID",
            "FF_REQUIRE_BUILD_PLAN",
            "FF_DATA_FORMAT",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("FF_TRAIN_GIT_SHA", "d" * 40)
        monkeypatch.setattr("src.artifacts.source.image_source_sha", lambda: "d" * 40)
        monkeypatch.setattr("src.artifacts.publication.prepare_training", lambda *a, **k: None)
        monkeypatch.setattr(t, "get_runner", lambda pos: lambda *a, **k: runner_returns)


@pytest.mark.unit
def test_main_ablation_dispatch_skips_upload(tmp_path, monkeypatch):
    """``--ablation rb-gate`` path short-circuits before upload_artifacts."""
    from src.batch import train as t

    monkeypatch.setenv("MODEL_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("REQUIRE_GPU", "0")

    _stub_main_io(t, monkeypatch)

    def _screen_parquet(path):
        assert path.endswith("train.parquet")
        return t.pd.DataFrame(
            {
                "player_id": ["P"] * 3,
                "week": [1] * 3,
                "season": [2021, 2022, 2023],
                "season_type": ["REG"] * 3,
            }
        )

    monkeypatch.setattr(t, "_read_parquet_cached", _screen_parquet)
    # Stub the ablation body — we're testing main's dispatch, not its interior.
    ablation_calls: list[dict] = []

    def _stub_ablation(train_df, val_df, test_df, seed):
        assert [df.season.iloc[0] for df in (train_df, val_df, test_df)] == [2021, 2022, 2023]
        ablation_calls.append({"seed": seed, "n_train": len(train_df)})

    monkeypatch.setattr(t, "_run_rb_gate_ablation", _stub_ablation)
    # upload_artifacts MUST NOT be called — replace with a fail-if-called stub.
    monkeypatch.setattr(
        t,
        "upload_artifacts",
        lambda *a, **k: pytest.fail("upload_artifacts fired on ablation path"),
    )
    monkeypatch.setattr(
        "src.artifacts.publication.prepare_training",
        lambda *a, **k: pytest.fail("Nonpublishing ablation attempted publication preparation"),
    )

    with mock.patch("sys.argv", ["train.py", "--position", "RB", "--ablation", "rb-gate"]):
        t.main()

    assert len(ablation_calls) == 1
    assert ablation_calls[0]["seed"] == 42  # default seed


@pytest.mark.unit
@pytest.mark.parametrize("batch", [True, False])
def test_pipeline_failure_stops_gpu_sampler_and_only_batch_reports_peaks(
    batch, tmp_path, monkeypatch, capsys
):
    from src.batch import train
    from src.scripts import analyze_gpu_profile

    _stub_main_io(train, monkeypatch, runner_returns=None)
    monkeypatch.setenv("MODEL_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("TRAINING_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FF_DATA_RELEASE", "legacy")
    if batch:
        monkeypatch.setenv("AWS_BATCH_JOB_ID", "gpu-job")
    else:
        monkeypatch.delenv("AWS_BATCH_JOB_ID", raising=False)
    monkeypatch.setattr(train.boto3, "client", mock.Mock())
    monkeypatch.setattr("sys.argv", ["train.py", "--position", "QB"])
    runner = mock.Mock(side_effect=RuntimeError("training failed"))
    monkeypatch.setattr(train, "get_runner", lambda pos: runner)
    sampler = mock.Mock()
    start = mock.Mock(return_value=sampler)
    monkeypatch.setattr(train, "_start_nvidia_smi_sidecar", start)

    def read_profile(path):
        sampler.wait.assert_called_once()
        start.assert_called_once_with(path)
        return {"util_gpu": [40, 80], "mem_used_gb": [1.0, 1.5]}

    read = mock.Mock(side_effect=read_profile)
    monkeypatch.setattr(analyze_gpu_profile, "_read_profile_csv", read)
    with pytest.raises(RuntimeError, match="training failed"):
        train.main()
    sampler.terminate.assert_called_once()
    sampler.wait.assert_called_once()
    output = capsys.readouterr().out
    if batch:
        read.assert_called_once()
        record = json.loads(output.splitlines()[-1])
        assert record["status"] == "failed"
        assert record["gpu_device_peak_mib"] == 1536
        assert record["gpu_util_avg_pct"] == 60
    else:
        read.assert_not_called()
        assert "batch_resources" not in output


@pytest.mark.unit
def test_main_raises_when_pipeline_returns_none(tmp_path, monkeypatch):
    monkeypatch.setenv("FF_DATA_RELEASE", "legacy")
    """``result is None`` → RuntimeError before the metrics write."""
    from src.batch import train as t

    monkeypatch.setenv("MODEL_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("REQUIRE_GPU", "0")
    monkeypatch.chdir(tmp_path)

    _stub_main_io(t, monkeypatch, runner_returns=None)

    with mock.patch("sys.argv", ["train.py", "--position", "QB"]):
        with pytest.raises(RuntimeError, match="returned None"):
            t.main()


@pytest.mark.unit
def test_main_raises_when_src_model_dir_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("FF_DATA_RELEASE", "legacy")
    """If ``{pos}/outputs/models/`` doesn't exist, main refuses to upload."""
    from src.batch import train as t

    monkeypatch.setenv("MODEL_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("REQUIRE_GPU", "0")
    monkeypatch.chdir(tmp_path)  # isolate cwd so QB/outputs/models doesn't exist

    _stub_main_io(t, monkeypatch, runner_returns={"ridge_metrics": {"total": {"mae": 1.0}}})

    with mock.patch("sys.argv", ["train.py", "--position", "QB"]):
        with pytest.raises(RuntimeError, match="No model directory found"):
            t.main()
