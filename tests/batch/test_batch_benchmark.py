"""Coverage tests for ``src/batch/benchmark.py``.

The CLI launches AWS Batch jobs and aggregates benchmark_metrics.json from
each position's model artifacts. These tests stub every external call
(``boto3``, ``submit_job``, ``upload_data``, ``wait_for_jobs``, history
serialization) so the full orchestration + main() run in-process.

We exercise both the job-launch path and the ``--download-only`` path, plus
the S3-404 fallback inside ``download_metrics``.
"""

from __future__ import annotations

import json
import sys
from unittest import mock

import pytest

from src.batch import launch


@pytest.fixture(autouse=True)
def configured_bucket(monkeypatch):
    monkeypatch.setenv("FF_S3_BUCKET", "test-bucket")


# --------------------------------------------------------------------------
# download_metrics exercises the same resolver as local model installation.
# --------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "case", ["stable", "missing", "missing_metrics", "download_error", "checksum", "rejected"]
)
def test_download_latest_metrics_uses_only_verified_approved_artifacts(monkeypatch, case):
    from src.artifacts.model_sync import manifest_key
    from src.batch import benchmark
    from tests.orchestration.test_datasets import MemoryS3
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


@pytest.mark.unit
@pytest.mark.parametrize(
    "invalid", [None, b"{", b"\xff", b"[]", b"{}", b'{"position":"K","mae":1}']
)
def test_metrics_validated_before_accepting_approved_generation(monkeypatch, invalid):
    from src.artifacts.model_sync import manifest_key
    from src.batch import benchmark
    from tests.orchestration.test_datasets import MemoryS3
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


# --------------------------------------------------------------------------
# find_git_sha_divergence — coherency check
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_find_git_sha_divergence_empty_when_no_expected():
    """No expected SHA (workflow_dispatch / local) → skip the check entirely."""
    import src.batch.benchmark as bb

    all_metrics = {"QB": {"git_sha": "abc1234deadbeef"}, "RB": {"git_sha": "ffffeee0000aaaa"}}
    assert bb.find_git_sha_divergence(all_metrics, None) == []
    assert bb.find_git_sha_divergence(all_metrics, "") == []


@pytest.mark.unit
def test_find_git_sha_divergence_coherent_all_match():
    """Every position's git_sha matches expected → no divergence."""
    import src.batch.benchmark as bb

    expected = "abc1234"
    all_metrics = {
        "QB": {"git_sha": "abc1234deadbeef"},
        "RB": {"git_sha": "abc1234ffffeeed"},  # same 7-char prefix
    }
    assert bb.find_git_sha_divergence(all_metrics, expected) == []


@pytest.mark.unit
def test_find_git_sha_divergence_flags_diverged_positions():
    """A position whose recorded SHA disagrees with the run's expected SHA
    surfaces as (pos, recorded_short_sha)."""
    import src.batch.benchmark as bb

    expected = "abc1234"
    all_metrics = {
        "QB": {"git_sha": "abc1234deadbeef"},
        "RB": {"git_sha": "fff5678cafe"},  # ≠ expected
        "WR": {"git_sha": "abc1234aaaaaaa"},
    }
    diverged = bb.find_git_sha_divergence(all_metrics, expected)
    assert diverged == [("RB", "fff5678")]


@pytest.mark.unit
def test_find_git_sha_divergence_skips_positions_without_sha():
    """Positions whose metrics lack ``git_sha`` (pre-PR artifacts) are
    silently skipped — absence is not divergence."""
    import src.batch.benchmark as bb

    expected = "abc1234"
    all_metrics = {
        "QB": {"git_sha": "abc1234deadbeef"},
        "RB": {},  # no git_sha — pre-PR artifact
    }
    assert bb.find_git_sha_divergence(all_metrics, expected) == []


# --------------------------------------------------------------------------
# main — drive both --download-only and the full launch path
# --------------------------------------------------------------------------


@pytest.fixture()
def _identified_training(monkeypatch):
    from src.batch import launch
    from tests.batch._submission_fixture import mock_submission_boundaries

    mock_submission_boundaries(monkeypatch, launch)
    monkeypatch.delenv("FF_BUILD_PLAN_ID", raising=False)
    monkeypatch.delenv("FF_DATASET_ID", raising=False)
    monkeypatch.delenv("FF_REQUIRE_BUILD_PLAN", raising=False)
    monkeypatch.setenv("FF_LEGACY_RUN_ID", "unit-benchmark-request")
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", "abc1234" + "0" * 33)
    from src.batch import launch, run_history

    monkeypatch.setattr(launch, "JOB_DEFINITION_REVISION", "1")
    monkeypatch.setattr(launch, "register_submission_source", lambda *_: None)
    monkeypatch.setattr(run_history, "create_run", lambda *_, **__: "unit-history-run")


@pytest.fixture()
def _main_stubs(tmp_path, monkeypatch, _identified_training):
    """Stub every external call main() makes. Returns the tmp project root."""
    import src.batch.benchmark as bb

    # Redirect writes into tmp_path. main() chdirs to project root (``..``)
    # — we make that safe by pointing ``__file__``'s parent to tmp_path.
    monkeypatch.chdir(tmp_path)
    # main() still calls os.chdir(os.path.join(os.path.dirname(__file__), ".."))
    # which resolves relative to src/batch/benchmark.py — safe because we don't
    # write anything there (RESULTS_FILE/HISTORY_FILE land in project root,
    # which our append_to_history stub won't touch).

    launched: list[dict] = []

    def _submit_job(pos, seed, batch_client=None, *, history_run_id=None, binding=None):
        launched.append({"pos": pos, "seed": seed})
        return pos, f"job-{pos}"

    def _wait_for_jobs(job_ids, **kwargs):
        return {p: ("SUCCEEDED", 0) for p in job_ids}

    def _upload_data(bucket, **kwargs):
        launched.append({"upload": bucket})

    monkeypatch.setattr(bb, "submit_job", _submit_job)
    monkeypatch.setattr(launch, "upload_data", _upload_data)
    monkeypatch.setattr(bb, "wait_for_jobs", _wait_for_jobs)

    # Metrics are taken from download_metrics — stub it.
    fake_metrics = {
        "QB": {"position": "QB", "mae": 6.2},
        "RB": {"position": "RB", "mae": 4.3},
    }
    monkeypatch.setattr(bb, "download_metrics", lambda positions: fake_metrics)

    # summary + table + history — src.shared.benchmark_utils functions re-bound
    # on bench at import time. summarize returns a dict, the other three
    # are no-ops.
    monkeypatch.setattr(
        bb,
        "summarize_pipeline_result",
        lambda pos, metrics: {"position": pos, **metrics},
    )
    printed: list[dict] = []
    monkeypatch.setattr(
        bb,
        "print_comparison_table",
        lambda summaries, header, show_time: printed.extend(summaries),
    )
    appended: list[dict] = []

    def _stub_append(path, entry, **kwargs):
        # Mirror the real signature: ``pr_number`` is recorded into the
        # entry so tests can assert against it. Returns a dummy file path
        # so the caller's downstream S3 upload helper has something to
        # work with (it's env-gated and no-ops in tests).
        out = dict(entry)
        if kwargs.get("pr_number") is not None:
            out["pr_number"] = int(kwargs["pr_number"])
        appended.append(out)
        return str(tmp_path / "history" / "fake.json")

    monkeypatch.setattr(bb, "append_to_history", _stub_append)
    monkeypatch.setattr(bb, "get_git_hash", lambda: "abc1234")
    from src.batch import run_history

    monkeypatch.setattr(
        run_history,
        "complete_run",
        lambda *_, **__: {
            "run_id": "unit-history-run",
            "timestamp": "2026-09-10T00:00:00",
            "git_hash": "abc1234",
            "note": "unit test",
            "backend": "batch",
            "positions": ["QB", "RB"],
            "results": list(fake_metrics.values()),
        },
    )

    # RESULTS_FILE writes are fine — they go to cwd which we monkeypatch.chdir'd
    # to tmp_path. Actually main() does os.chdir(project_root) FIRST, overriding
    # that. We patch RESULTS_FILE/HISTORY_DIR to point under tmp_path.
    monkeypatch.setattr(bb, "RESULTS_FILE", str(tmp_path / "results.json"))
    monkeypatch.setattr(bb, "HISTORY_DIR", str(tmp_path / "history"))

    return launched, printed, appended


@pytest.mark.unit
def test_main_download_only_skips_submit(_main_stubs, monkeypatch):
    """``--download-only`` must NOT call submit_job / upload_data / wait_for_jobs."""
    import src.batch.benchmark as bb

    launched, printed, appended = _main_stubs
    monkeypatch.setattr("sys.argv", ["src/batch/benchmark.py", "--download-only"])
    bb.main()
    # No submit/upload/wait calls — launched must be empty.
    assert launched == []
    # Metrics were printed and history was written.
    assert len(printed) == 2  # QB + RB
    assert len(appended) == 1
    assert appended[0]["git_hash"] == "abc1234"


@pytest.mark.unit
def test_main_git_hash_arg_overrides_workspace_head(_main_stubs, monkeypatch):
    """``--git-hash`` must override ``get_git_hash()`` in both the JSON's
    ``git_hash`` field and the ``run_id`` filename suffix, truncated to 7
    chars to match the existing run_id convention.

    Guards against the failure mode in TODO.md's "Benchmark ``git_hash``
    recorded the wrong SHA on rapid back-to-back merges" archive entry: the
    workflow workspace HEAD can advance past the image-build SHA when a
    follow-up PR lands while a Batch run is queued. Passing
    ``--git-hash $GITHUB_SHA`` from CI pins the recorded SHA to the SHA the
    docker image was actually built from. The unset/fallback path is
    covered by ``test_main_download_only_skips_submit``'s assertion that
    ``appended[0]["git_hash"] == "abc1234"`` (the stubbed get_git_hash).
    """
    import src.batch.benchmark as bb

    _, _, appended = _main_stubs
    monkeypatch.setattr(
        "sys.argv",
        ["src/batch/benchmark.py", "--download-only", "--git-hash", "d34db33f00ba12"],
    )
    bb.main()
    assert appended[0]["git_hash"] == "d34db33"
    assert appended[0]["run_id"].endswith("_d34db33")


@pytest.mark.unit
def test_main_full_launch_path(_main_stubs, monkeypatch):
    """Default invocation runs the upload → submit → wait → download flow."""
    import src.batch.benchmark as bb

    launched, printed, appended = _main_stubs
    monkeypatch.setattr(
        "sys.argv",
        ["src/batch/benchmark.py", "--positions", "QB", "RB", "--note", "unit test", "--seed", "7"],
    )
    bb.main()

    # upload_data(bucket) was called, plus submit_job for each of 2 positions.
    assert any("upload" in entry for entry in launched)
    submitted = [e["pos"] for e in launched if "pos" in e]
    assert sorted(submitted) == ["QB", "RB"]
    # Seed plumbed through.
    assert all(e["seed"] == 7 for e in launched if "seed" in e)
    # History entry has our note.
    assert appended[0]["note"] == "unit test"


@pytest.mark.unit
def test_main_empty_metrics_early_returns(monkeypatch, tmp_path, _identified_training):
    """If download_metrics returns nothing, main() prints and exits — no writes."""
    import src.batch.benchmark as bb

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bb, "download_metrics", lambda positions: {})
    monkeypatch.setattr(bb, "submit_job", lambda pos, seed, **kw: (pos, "id"))
    monkeypatch.setattr(launch, "upload_data", lambda *_, **__: None)
    monkeypatch.setattr(
        bb, "wait_for_jobs", lambda job_ids, **kw: {p: ("SUCCEEDED", 0) for p in job_ids}
    )

    appended: list[dict] = []
    monkeypatch.setattr(
        bb, "append_to_history", lambda p, e, **kw: appended.append(e) or "/tmp/fake.json"
    )
    monkeypatch.setattr(bb, "print_comparison_table", lambda *a, **k: None)
    monkeypatch.setattr(bb, "summarize_pipeline_result", lambda *a, **k: {})

    monkeypatch.setattr(
        "sys.argv", ["src/batch/benchmark.py", "--positions", "QB", "--download-only"]
    )
    bb.main()
    # Early-return branch: no history writes.
    assert appended == []


@pytest.mark.unit
def test_main_reports_failed_jobs(monkeypatch, tmp_path, capsys, _identified_training):
    """When wait_for_jobs returns FAILED for a position, main() prints it."""
    import src.batch.benchmark as bb

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launch, "upload_data", lambda *_, **__: None)
    monkeypatch.setattr(bb, "submit_job", lambda pos, seed, **kw: (pos, f"j-{pos}"))

    def _wait(job_ids, **kwargs):
        out = {p: ("SUCCEEDED", 0) for p in job_ids}
        out["QB"] = ("FAILED", 0)
        return out

    monkeypatch.setattr(bb, "wait_for_jobs", _wait)
    monkeypatch.setattr(bb, "download_metrics", lambda positions: {})  # early-exit after
    monkeypatch.setattr("sys.argv", ["src/batch/benchmark.py", "--positions", "QB", "RB"])
    with pytest.raises(SystemExit) as error:
        bb.main()
    assert error.value.code == 1
    out = capsys.readouterr().out
    assert "Failed positions" in out
    assert "QB" in out


@pytest.mark.unit
def test_main_reports_submit_exception(monkeypatch, tmp_path, capsys, _identified_training):
    """If submit_job raises, main() logs the failure (and keeps going for other positions)."""
    import src.batch.benchmark as bb

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(launch, "upload_data", lambda *_, **__: None)

    def _bad_submit(pos, seed, **kw):
        raise RuntimeError(f"{pos} submit boom")

    waited_for: list[dict] = []

    def _wait(job_ids, **kwargs):
        waited_for.append(dict(job_ids))
        return {}

    monkeypatch.setattr(bb, "submit_job", _bad_submit)
    monkeypatch.setattr(bb, "wait_for_jobs", _wait)
    monkeypatch.setattr(bb, "download_metrics", lambda positions: {})
    monkeypatch.setattr("sys.argv", ["src/batch/benchmark.py", "--positions", "QB", "RB"])
    with pytest.raises(SystemExit) as error:
        bb.main()
    assert error.value.code == 1
    out = capsys.readouterr().out
    # Both submit failures must be logged with the position name + the
    # underlying error message, so a one-line CI tail still pinpoints which
    # position blew up and why.
    assert "[QB] FAILED to submit" in out
    assert "[RB] FAILED to submit" in out
    assert "QB submit boom" in out
    assert "RB submit boom" in out
    # Both submits raised → wait_for_jobs gets an empty job_ids dict (no
    # jobs to poll). The exception was caught, not propagated.
    assert waited_for == [{}]


# --------------------------------------------------------------------------
# _maybe_upload_to_s3 — env-gated S3 mirror of each new benchmark JSON
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_maybe_upload_to_s3_noop_when_bucket_unset(monkeypatch, tmp_path):
    """Without ``FF_MODEL_S3_BUCKET`` set, the helper must not call boto3 —
    matches the ``sync_*`` env-gate pattern so local dev / CI tests don't
    accidentally touch S3."""
    import src.batch.benchmark as bb

    monkeypatch.delenv("FF_MODEL_S3_BUCKET", raising=False)
    sentinel = mock.Mock(side_effect=AssertionError("boto3.client should NOT be called"))
    with mock.patch("boto3.client", sentinel):
        bb._maybe_upload_to_s3(str(tmp_path / "anything.json"))
    sentinel.assert_not_called()


@pytest.mark.unit
def test_maybe_upload_to_s3_uploads_with_expected_key(monkeypatch, tmp_path, capsys):
    """With env set, calls ``s3.upload_file(local, bucket, key)`` where
    ``key = {prefix}/benchmark_history/{basename(local_path)}``."""
    import src.batch.benchmark as bb

    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "my-bucket")
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "models")
    fake_s3 = mock.Mock()
    with mock.patch("boto3.client", return_value=fake_s3) as boto_factory:
        bb._maybe_upload_to_s3(str(tmp_path / "2026-05-19T22-47-20_dff43fb.json"))
    boto_factory.assert_called_once_with("s3", region_name=bb.AWS_REGION)
    fake_s3.upload_file.assert_called_once_with(
        str(tmp_path / "2026-05-19T22-47-20_dff43fb.json"),
        "my-bucket",
        "models/benchmark_history/2026-05-19T22-47-20_dff43fb.json",
    )
    assert "s3://my-bucket/models/benchmark_history/" in capsys.readouterr().out


@pytest.mark.unit
def test_maybe_upload_to_s3_strips_prefix_slashes(monkeypatch, tmp_path):
    """A trailing/leading slash on FF_MODEL_S3_PREFIX must not produce a
    double-slash in the resulting S3 key (S3 treats // as literal segments)."""
    import src.batch.benchmark as bb

    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "my-bucket")
    monkeypatch.setenv("FF_MODEL_S3_PREFIX", "/nightly/v2/")
    fake_s3 = mock.Mock()
    with mock.patch("boto3.client", return_value=fake_s3):
        bb._maybe_upload_to_s3(str(tmp_path / "x.json"))
    args = fake_s3.upload_file.call_args.args
    assert args[2] == "nightly/v2/benchmark_history/x.json"


# --------------------------------------------------------------------------
# record_benchmark_run — shared by main() (CLI/CI) and launch.py auto-append
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_record_benchmark_run_writes_row(_main_stubs):
    """Aggregates the resolved metrics into one history row and returns the
    written path. ``_main_stubs`` stubs download_metrics → {QB, RB} + the
    benchmark_utils helpers and points HISTORY_DIR/RESULTS_FILE at tmp_path."""
    import src.batch.benchmark as bb

    _, printed, appended = _main_stubs
    path = bb.record_benchmark_run(["QB", "RB"], note="Standalone Batch run")

    assert path is not None
    assert len(appended) == 1
    row = appended[0]
    assert row["note"] == "Standalone Batch run"
    assert row["backend"] == "batch"
    assert row["positions"] == ["QB", "RB"]
    assert row["git_hash"] == "abc1234"  # stubbed get_git_hash
    assert len(printed) == 2  # QB + RB summaries


@pytest.mark.unit
def test_record_benchmark_run_returns_none_when_no_metrics(monkeypatch):
    """No resolvable metrics → prints, writes nothing, returns None (so the
    launch.py auto-append is a clean no-op)."""
    import src.batch.benchmark as bb

    monkeypatch.setattr(bb, "download_metrics", lambda positions: {})
    appended: list[dict] = []
    monkeypatch.setattr(
        bb, "append_to_history", lambda p, e, **kw: appended.append(e) or "/tmp/x.json"
    )
    monkeypatch.setattr(bb, "print_comparison_table", lambda *a, **k: None)

    assert bb.record_benchmark_run(["QB"]) is None
    assert appended == []


@pytest.mark.unit
def test_record_benchmark_run_fingerprints_only_sha_matched_positions(_main_stubs, monkeypatch):
    """code_fingerprints are stamped ONLY for positions whose downloaded
    artifact trained at this checkout's HEAD (per-position manifest git_sha) —
    --download-only / stale-manifest fallbacks must not manufacture pre-PR B2
    evidence for code that never trained."""
    import src.batch.benchmark as bb

    _, _, appended = _main_stubs
    monkeypatch.setattr(
        bb,
        "download_metrics",
        lambda positions: {
            "QB": {"position": "QB", "mae": 6.2, "git_sha": "abc1234"},  # == local HEAD
            "RB": {"position": "RB", "mae": 4.3, "git_sha": "0ldsha99"},  # stale artifact
        },
    )
    monkeypatch.setattr(
        bb,
        "collect_code_fingerprints",
        lambda positions, repo_root=".", **kw: {p: "f" * 64 for p in positions},
    )
    with pytest.raises(ValueError, match="mismatched training history"):
        bb.record_benchmark_run(["QB", "RB"])
    assert appended == []


@pytest.mark.unit
def test_record_benchmark_run_omits_fingerprints_without_git_sha(_main_stubs, monkeypatch):
    """Artifacts without a manifest git_sha (older runs) prove nothing about
    this code — no fingerprints stamped, collector not even invoked."""
    import src.batch.benchmark as bb

    _, _, appended = _main_stubs
    calls: list = []
    monkeypatch.setattr(bb, "collect_code_fingerprints", lambda *a, **kw: calls.append(a) or {})
    bb.record_benchmark_run(["QB", "RB"])  # _main_stubs metrics carry no git_sha
    assert "code_fingerprints" not in appended[0]
    assert calls == []


# --------------------------------------------------------------------------
# _derive_instance_label — runtime hardware label (T4->L4 drift fix)
# --------------------------------------------------------------------------


@pytest.mark.unit
def test_derive_instance_label_t4_batch_is_eager():
    """T4 on the Spot fan-out → ``g4dn.xlarge (T4, Spot)`` (no CUDA-graph
    suffix, sm_75 < sm_80) — byte-identical to the old hardcoded string."""
    import src.batch.benchmark as bb

    metrics = {
        "QB": {"gpu_name": "Tesla T4", "sm": "sm_75", "cuda_graph_active": False},
        "RB": {"gpu_name": "Tesla T4", "sm": "sm_75", "cuda_graph_active": False},
    }
    label = bb._derive_instance_label(metrics, backend="batch", fallback="FB")
    assert label == "g4dn.xlarge (T4, Spot)"


@pytest.mark.unit
def test_derive_instance_label_l4_batch_adds_cuda_graph():
    """L4 on the Spot fan-out with capture active → family auto-tracks to
    ``g6.xlarge`` and the ``, CUDA-graph`` suffix appears, no workflow edit."""
    import src.batch.benchmark as bb

    metrics = {
        "QB": {"gpu_name": "NVIDIA L4", "sm": "sm_89", "cuda_graph_active": True},
        "RB": {"gpu_name": "NVIDIA L4", "sm": "sm_89", "cuda_graph_active": True},
    }
    label = bb._derive_instance_label(metrics, backend="batch", fallback="FB")
    assert label == "g6.xlarge (L4, Spot, CUDA-graph)"


@pytest.mark.unit
def test_derive_instance_label_ec2_is_on_demand():
    """``backend=ec2`` → On-Demand provisioning (generic; the T4 was the
    pre-2026-06-22 rollback GPU, kept here to exercise the eager/no-graph path)."""
    import src.batch.benchmark as bb

    metrics = {"QB": {"gpu_name": "Tesla T4", "sm": "sm_75", "cuda_graph_active": False}}
    label = bb._derive_instance_label(metrics, backend="ec2", fallback="FB")
    assert label == "g4dn.xlarge (T4, On-Demand)"


@pytest.mark.unit
def test_derive_instance_label_l4_ec2_is_on_demand():
    """The post-2026-06-22 EC2 rollback host is a g6/L4 (sm_89 >= sm_80), so the
    warm-box label is On-Demand AND picks up the ``, CUDA-graph`` suffix."""
    import src.batch.benchmark as bb

    metrics = {"QB": {"gpu_name": "NVIDIA L4", "sm": "sm_89", "cuda_graph_active": True}}
    label = bb._derive_instance_label(metrics, backend="ec2", fallback="FB")
    assert label == "g6.xlarge (L4, On-Demand, CUDA-graph)"


@pytest.mark.unit
def test_derive_instance_label_graph_active_if_any_gpu_position_captured():
    """Run-level flag: CPU-only K/DST stamp no GPU; the GPU positions still
    fix the identity and the graph flag (``any``)."""
    import src.batch.benchmark as bb

    metrics = {
        "QB": {"gpu_name": "NVIDIA L4", "sm": "sm_89", "cuda_graph_active": True},
        "K": {"gpu_name": None, "sm": None, "cuda_graph_active": False},
    }
    label = bb._derive_instance_label(metrics, backend="batch", fallback="FB")
    assert label == "g6.xlarge (L4, Spot, CUDA-graph)"


@pytest.mark.unit
def test_derive_instance_label_falls_back_without_gpu_metadata():
    """Pre-stamping artifacts / all-CPU run → no gpu_name anywhere → the
    passed --instance-type fallback is used unchanged."""
    import src.batch.benchmark as bb

    metrics = {"QB": {"position": "QB", "mae": 6.2}, "RB": {"position": "RB", "mae": 4.3}}
    fallback = "g4dn.xlarge (T4, Spot)"
    assert bb._derive_instance_label(metrics, backend="batch", fallback=fallback) == fallback


@pytest.mark.unit
def test_derive_instance_label_unknown_gpu_leads_with_gpu_name():
    """An unmapped GPU degrades to its own short name rather than guessing a
    wrong instance family."""
    import src.batch.benchmark as bb

    metrics = {
        "QB": {"gpu_name": "NVIDIA A100-SXM4-40GB", "sm": "sm_80", "cuda_graph_active": True}
    }
    label = bb._derive_instance_label(metrics, backend="batch", fallback="FB")
    assert label == "A100-SXM4-40GB (Spot, CUDA-graph)"
