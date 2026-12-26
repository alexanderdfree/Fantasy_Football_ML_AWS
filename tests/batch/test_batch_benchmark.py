"""Batch CLI collection, including the approved-generation fallback and exact run IDs."""

import json
from pathlib import Path
from unittest import mock

import pytest

from src.batch import benchmark, launch, run_history
from tests.batch._submission_fixture import mock_submission_boundaries

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def configured_bucket(monkeypatch):
    monkeypatch.setenv("FF_S3_BUCKET", "test-bucket")


@pytest.mark.parametrize(
    "case", ["stable", "missing", "missing_metrics", "download_error", "checksum", "rejected"]
)
def test_download_latest_metrics_uses_only_verified_approved_artifacts(monkeypatch, case):
    from src.artifacts.model_sync import manifest_key
    from tests.artifacts.storage import MemoryS3
    from tests.shared._helpers import make_tarball

    monkeypatch.delenv("FF_LEGACY_RUN_ID", raising=False)
    monkeypatch.delenv("FF_BUILD_PLAN_ID", raising=False)
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "/experiment/models/")
    s3 = MemoryS3()
    monkeypatch.setattr(benchmark.boto3, "client", lambda *a, **kw: s3)
    metrics = {"position": "QB", "mae": 6.2}
    s3.objects["candidate"] = make_tarball({"benchmark_metrics.json": b'{"mae":0}'})
    manifest = {"schema_version": 3, "current": {"key": "candidate", "smoke_passed": False}}
    if case != "rejected":
        manifest["stable"] = {"key": "approved"}
    if case == "checksum":
        manifest["stable"]["sha256"] = "0" * 64
    if case != "missing":
        s3.objects[manifest_key("experiment/models", "QB")] = json.dumps(manifest).encode()
    if case != "download_error":
        files = {"benchmark_metrics.json": json.dumps(metrics).encode()}
        s3.objects["approved"] = make_tarball({} if case == "missing_metrics" else files)
    expected = {"QB": metrics} if case == "stable" else {}
    assert benchmark.download_metrics(["QB"]) == expected


@pytest.mark.parametrize(
    "invalid", [None, b"{", b"\xff", b"[]", b"{}", b'{"position":"K","mae":1}']
)
def test_metrics_validated_before_accepting_approved_generation(monkeypatch, invalid):
    from src.artifacts.model_sync import manifest_key
    from tests.artifacts.storage import MemoryS3
    from tests.shared._helpers import make_tarball

    monkeypatch.delenv("FF_LEGACY_RUN_ID", raising=False)
    monkeypatch.delenv("FF_BUILD_PLAN_ID", raising=False)
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "models")
    s3 = MemoryS3()
    monkeypatch.setattr(benchmark.boto3, "client", lambda *args, **kwargs: s3)
    # Both stable archives extract cleanly. Only QB has an approved fallback.
    for pos in ("QB", "RB"):
        manifest = {
            "schema_version": 3,
            "stable": {"key": "bad"},
            "current": {"key": "candidate"},
        }
        if pos == "QB":
            manifest["previous_stable"] = {"key": "previous"}
        s3.objects[manifest_key("models", pos)] = json.dumps(manifest).encode()
    s3.objects["bad"] = make_tarball({} if invalid is None else {"benchmark_metrics.json": invalid})
    metrics = {"position": "QB", "mae": 6.3}
    s3.objects["previous"] = make_tarball({"benchmark_metrics.json": json.dumps(metrics).encode()})
    s3.objects["candidate"] = make_tarball({"benchmark_metrics.json": b'{"mae":0}'})
    with mock.patch.object(s3, "get_object", wraps=s3.get_object) as requests:
        assert benchmark.download_metrics(["QB", "RB"]) == {"QB": metrics}
    assert "candidate" not in {call.kwargs["Key"] for call in requests.call_args_list}


@pytest.fixture
def metrics(monkeypatch, tmp_path):
    """Use real JSON serialization and keep all writes in the test directory."""
    data = {"QB": {"mae": 6.2}, "RB": {"mae": 4.3}}
    for name in ("FF_BENCHMARK_RUN_ID", "FF_DATA_RELEASE", "FF_MODEL_S3_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(benchmark, "_REPO_ROOT", str(tmp_path))
    monkeypatch.setattr(benchmark, "get_git_hash", lambda root: "abc1234")
    monkeypatch.setattr(benchmark, "download_metrics", lambda positions: data)
    monkeypatch.setattr(benchmark, "print_comparison_table", mock.Mock())
    monkeypatch.setattr(run_history, "summarize_pipeline_result", lambda p, m: {"position": p, **m})
    return data


@pytest.mark.parametrize("sha", [None, "d34db33f00ba12"])
def test_download_only_records_requested_source(metrics, monkeypatch, tmp_path, sha):
    monkeypatch.setattr(launch, "launch_training", lambda *_: pytest.fail("Submitted training"))
    monkeypatch.setattr(
        "sys.argv", ["benchmark", "--download-only"] + (["--git-hash", sha] if sha else [])
    )
    benchmark.main()
    (path,) = (tmp_path / benchmark.HISTORY_DIR).glob("*.json")
    row = json.loads(path.read_text())
    expected = (sha or "abc1234")[:7]
    assert row["git_hash"] == expected
    assert row["run_id"].endswith("_" + expected)
    assert row["backend"] == "batch"
    assert row["positions"] == ["QB", "RB"]
    assert "code_fingerprints" not in row
    assert row["results"] == json.loads((tmp_path / benchmark.RESULTS_FILE).read_text())
    assert benchmark.print_comparison_table.call_args.args[0] == row["results"]


@pytest.mark.parametrize("failure", [None, "submit", "wait", "timeout"])
def test_training_only_collects_complete_run(metrics, monkeypatch, failure, capsys):
    original_dir = Path.cwd()
    mock_submission_boundaries(monkeypatch, launch)
    monkeypatch.delenv("FF_BUILD_PLAN_ID", raising=False)
    monkeypatch.delenv("FF_REQUIRE_BUILD_PLAN", raising=False)
    monkeypatch.setenv("FF_LEGACY_RUN_ID", "unit-benchmark-request")
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", "abc1234" + "0" * 33)
    monkeypatch.setattr(launch, "JOB_DEFINITION_REVISION", "1")
    monkeypatch.setattr(launch, "register_submission_source", mock.Mock())
    monkeypatch.setattr(launch.boto3, "client", mock.Mock())
    monkeypatch.setattr(launch, "upload_data", mock.Mock())
    monkeypatch.setattr(run_history, "create_run", mock.Mock(return_value="unit-run"))
    monkeypatch.setattr(benchmark, "record_benchmark_run", mock.Mock())

    def submit(pos, seed, **kwargs):
        assert seed == 7 and kwargs["history_run_id"] == "unit-run"
        if failure == "submit":
            raise RuntimeError(f"{pos} submit boom")
        return pos, f"job-{pos}"

    def wait(ids, **kwargs):
        status = {"wait": "FAILED", "timeout": "TIMED_OUT"}.get(failure, "SUCCEEDED")
        return {p: (status if p == "QB" else "SUCCEEDED", 0) for p in ids}

    monkeypatch.setattr(launch, "submit_job", mock.Mock(side_effect=submit))
    monkeypatch.setattr(launch, "wait_for_jobs", mock.Mock(side_effect=wait))
    monkeypatch.setattr(
        "sys.argv", ["benchmark", "--positions", "QB", "RB", "--note", "unit test", "--seed", "7"]
    )
    if failure:
        with pytest.raises(SystemExit) as exc:
            benchmark.main()
        assert exc.value.code == 1
        benchmark.record_benchmark_run.assert_not_called()
        out = capsys.readouterr().out
        assert "QB" in out
        if failure == "submit":
            assert "QB submit boom" in out and "RB submit boom" in out
            assert launch.wait_for_jobs.call_args.args == ({},)
    else:
        benchmark.main()
        assert benchmark.record_benchmark_run.call_args.kwargs["run_id"] == "unit-run"
        assert run_history.create_run.call_args.kwargs["note"] == "unit test"
        assert launch.wait_for_jobs.call_args.args == ({"QB": "job-QB", "RB": "job-RB"},)
    assert Path.cwd() == original_dir
    launch.upload_data.assert_called_once()
    assert launch.submit_job.call_count == 2


def test_empty_metrics_write_nothing(metrics, tmp_path):
    metrics.clear()
    assert benchmark.record_benchmark_run(["QB"]) is None
    assert not (tmp_path / benchmark.HISTORY_DIR).exists()


@pytest.mark.parametrize("failure", ["source", "data_release"])
def test_inconsistent_metrics_are_rejected(metrics, tmp_path, failure):
    metrics["QB"].update(git_sha="abc1234", data_release="data")
    metrics["RB"].update(
        git_sha="fffffff" if failure == "source" else "abc1234", data_release="stale"
    )
    with pytest.raises(
        ValueError, match="mismatched training history" if failure == "source" else "data release"
    ):
        benchmark.record_benchmark_run(["QB", "RB"], data_release="data")
    assert not (tmp_path / benchmark.HISTORY_DIR).exists()


@pytest.mark.parametrize("sha", [None, "abc1234deadbeef"])
def test_unregistered_history_only_fingerprints_matching_artifacts(metrics, monkeypatch, sha):
    metrics["QB"]["git_sha"] = sha
    fingerprint = mock.Mock(return_value={"QB": "f" * 64})
    monkeypatch.setattr(benchmark, "collect_code_fingerprints", fingerprint)
    path = benchmark.record_benchmark_run(["QB", "RB"])
    with open(path) as stream:
        row = json.load(stream)
    if sha:
        assert row["code_fingerprints"] == {"QB": "f" * 64}
        fingerprint.assert_called_once_with(["QB"], repo_root=benchmark._REPO_ROOT, source="head")
    else:
        fingerprint.assert_not_called()
        assert "code_fingerprints" not in row


@pytest.mark.parametrize(
    "backend,gpu,graph,label",
    [
        ("batch", "Tesla T4", False, "g4dn.xlarge (T4, Spot)"),
        ("batch", "NVIDIA L4", True, "g6.xlarge (L4, Spot, CUDA-graph)"),
        ("ec2", "Tesla T4", False, "g4dn.xlarge (T4, On-Demand)"),
        ("ec2", "NVIDIA L4", True, "g6.xlarge (L4, On-Demand, CUDA-graph)"),
        ("batch", "NVIDIA A100-SXM4-40GB", True, "A100-SXM4-40GB (Spot, CUDA-graph)"),
        ("batch", None, False, "fallback"),
    ],
)
def test_hardware_label_uses_observed_gpu(metrics, backend, gpu, graph, label):
    metrics["QB"].update(gpu_name=gpu, cuda_graph_active=graph)
    row = run_history.summarize_run(
        metrics, backend=backend, fallback="fallback", timestamp="now", git_short="abc1234", note=""
    )
    assert row["instance_type"] == label
