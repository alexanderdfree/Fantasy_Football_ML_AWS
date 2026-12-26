"""Tests for src/batch/launch.py — config validation, job submission, S3 parsing."""

import datetime
import importlib
import json
import os
from unittest import mock

import pytest

from src.batch import launch
from tests.batch._submission_fixture import mock_submission_boundaries

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("gpu_rev,cpu_rev", [("", ""), ("9", ""), ("9", "3")])
def test_environment_and_definition_routing(gpu_rev, cpu_rev):
    env = {
        "FF_JOB_QUEUE": "gpu-queue",
        "FF_JOB_QUEUE_CPU": "cpu-queue",
        "FF_JOB_DEFINITION": "gpu-def",
        "FF_JOB_DEFINITION_CPU": "cpu-def",
        "FF_JOB_DEFINITION_REVISION": gpu_rev,
        "FF_JOB_DEFINITION_CPU_REVISION": cpu_rev,
        "FF_WAIT_TIMEOUT": "600",
    }
    try:
        with mock.patch.dict(os.environ, env):
            importlib.reload(launch)
            assert launch.WAIT_TIMEOUT_SECONDS == 600
            gpu = "gpu-def:9" if gpu_rev else "gpu-def"
            cpu = "cpu-def:3" if cpu_rev else "cpu-def"
            for position in ("QB", "K", "DST"):
                on_cpu = position in {"K", "DST"}
                assert launch._job_queue_for(position) == ("cpu-queue" if on_cpu else "gpu-queue")
                assert launch._job_definition_for(position) == (cpu if on_cpu else gpu)
                assert launch._job_definition_for(position, "nn") == gpu
                assert launch._job_definition_for(position, "cpu") == cpu
                assert launch._job_definition_for(position, "merge") == cpu
    finally:
        importlib.reload(launch)


def test_bucket_requires_explicit_configuration(monkeypatch):
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    with pytest.raises(RuntimeError, match="FF_S3_BUCKET or S3_BUCKET"):
        launch.launch_bucket()
    assert launch.launch_bucket(required=False) == "<unset>"
    monkeypatch.setenv("S3_BUCKET", "ci-bucket")
    monkeypatch.setenv("FF_S3_BUCKET", "   ")
    assert launch.launch_bucket() == "ci-bucket"
    monkeypatch.setenv("FF_S3_BUCKET", "alt-bucket")
    assert launch.launch_bucket() == "alt-bucket"


class TestUploadData:
    @pytest.fixture(autouse=True)
    def clean_selection(self, monkeypatch):
        for name in ("FF_DATA_RELEASE", "FF_DATASET_ID", "FF_DATA_FORMAT"):
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)

    def test_unsealed_inputs_never_publish_mutable_files(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        s3 = mock.Mock()
        with pytest.raises(RuntimeError, match="Unsealed"):
            launch.upload_data("bucket", s3_client=s3)
        s3.upload_file.assert_not_called()
        s3.put_object.assert_not_called()

    def test_upload_sealed_complete_release_and_bind_aliases(self, monkeypatch, tmp_path):
        import pandas as pd

        from src.data import release
        from tests.test_data_release import FakeS3

        raw, splits = tmp_path / "data/raw", tmp_path / "data/splits"
        raw.mkdir(parents=True)
        splits.mkdir(parents=True)
        for name in release.SPLIT_NAMES:
            pd.DataFrame({"season": [2024]}).to_parquet(splits / name)
        pd.DataFrame({"season": [2024]}).to_parquet(raw / "weekly.parquet")
        monkeypatch.setattr(release, "verify_historical_loader_inputs", lambda *_: None)
        monkeypatch.chdir(tmp_path)
        release.seal_inputs()
        s3 = FakeS3()
        selected = launch.upload_data("bucket", s3_client=s3)
        assert os.environ["FF_DATA_RELEASE"] == os.environ["FF_DATASET_ID"] == selected
        assert os.environ["FF_DATA_FORMAT"] == "data-release-v1"
        assert not any(
            key in s3.objects
            for key in ("data/train.parquet", "data/val.parquet", "data/test.parquet")
        )
        _, manifest = release.resolve_release(s3, "bucket", release_id=selected)
        assert len(manifest["files"]) == 4
        assert all(f"data/releases/{selected}/{name}" in s3.read_keys for name in manifest["files"])


# ---------------------------------------------------------------------------
# Job submission
# ---------------------------------------------------------------------------


def _revision(name):
    return name if name.rsplit(":", 1)[-1].isdigit() else name + ":1"


def _verified_binding():
    sha = os.environ.get("FF_TRAIN_GIT_SHA", "")
    return {
        "image_sha": sha,
        "gpu_definition": _revision(launch._job_definition_for("QB", "nn")),
        "cpu_definition": _revision(launch._job_definition_for("QB", "cpu"))
        if launch.JOB_DEFINITION_CPU
        else "",
        "gpu_image": "image:" + sha,
        "cpu_image": "image:" + sha,
    }


def _submit_verified(*args, **kwargs):
    return launch.submit_job(*args, **kwargs, binding=_verified_binding())


class TestSubmitJob:
    @pytest.fixture(autouse=True)
    def identified_request(self, monkeypatch):
        monkeypatch.setenv("FF_S3_BUCKET", "test-bucket")
        monkeypatch.delenv("FF_BUILD_PLAN_ID", raising=False)
        monkeypatch.delenv("FF_DATASET_ID", raising=False)
        monkeypatch.delenv("FF_REQUIRE_BUILD_PLAN", raising=False)
        monkeypatch.setenv("FF_DATA_RELEASE", "legacy")
        monkeypatch.setenv("FF_LEGACY_RUN_ID", "unit-submit-request")
        monkeypatch.setenv("FF_TRAIN_GIT_SHA", "a" * 40)

    @pytest.mark.parametrize("graph", ["", "1", "0"])
    def test_submit_job_overrides_and_result(self, monkeypatch, graph):
        monkeypatch.setenv("FF_TRAIN_GIT_SHA", "d" * 40)
        for name in ("FF_CUDA_GRAPH", "FF_CUDA_GRAPH_FULL"):
            monkeypatch.setenv(name, graph)
        batch = mock.Mock()
        batch.submit_job.return_value = {"jobId": "xyz"}
        assert _submit_verified("WR", seed=99, batch_client=batch) == ("WR", "xyz")
        call = batch.submit_job.call_args.kwargs
        assert call["jobQueue"] == launch.JOB_QUEUE
        assert call["jobDefinition"] == _revision(launch.JOB_DEFINITION)
        overrides = call["containerOverrides"]
        assert overrides["command"] == ["--position", "WR", "--seed", "99"]
        env = {v["name"]: v["value"] for v in overrides["environment"]}
        assert env["S3_BUCKET"] == "test-bucket"
        assert env["FF_TRAIN_GIT_SHA"] == "d" * 40
        for name in ("FF_CUDA_GRAPH", "FF_CUDA_GRAPH_FULL"):
            assert env.get(name) == (graph or None)

    def test_submit_rejects_train_git_sha_when_unset(self, monkeypatch):
        monkeypatch.delenv("FF_TRAIN_GIT_SHA")
        batch = mock.Mock()
        with pytest.raises(RuntimeError, match="FF_TRAIN_GIT_SHA"):
            _submit_verified("QB", batch_client=batch)
        batch.submit_job.assert_not_called()

    def test_job_names_are_unique_within_same_second(self):
        """Two rapid submissions must not collide on job name."""

        mock_batch = mock.MagicMock()
        mock_batch.submit_job.return_value = {"jobId": "id"}

        with mock.patch("src.batch.launch.time.time", return_value=1_700_000_000):
            _submit_verified("RB", batch_client=mock_batch)
            _submit_verified("RB", batch_client=mock_batch)

        names = [c.kwargs["jobName"] for c in mock_batch.submit_job.call_args_list]
        assert len(set(names)) == 2, f"Job names collided: {names}"
        # Both should match the fixed timestamp prefix
        assert all(n.startswith("ff-rb-1700000000-") for n in names), names

    @pytest.mark.parametrize("cpu_def", [None, "cpu-def"])
    @pytest.mark.parametrize("cpu_queue", [None, "cpu-queue"])
    def test_route_only_with_complete_cpu_pair(self, monkeypatch, cpu_def, cpu_queue):
        monkeypatch.setattr(launch, "JOB_DEFINITION_CPU", cpu_def)
        monkeypatch.setattr(launch, "JOB_QUEUE_CPU", cpu_queue)
        monkeypatch.setattr(launch, "JOB_DEFINITION_CPU_REVISION", "2")
        batch = mock.Mock()
        batch.submit_job.return_value = {"jobId": "id"}
        for pos in launch.ALL_POSITIONS:
            _submit_verified(pos, batch_client=batch)
            call = batch.submit_job.call_args.kwargs
            on_cpu = pos in {"K", "DST"} and cpu_def and cpu_queue
            assert call["jobDefinition"] == (
                "cpu-def:2" if on_cpu else _revision(launch._job_definition_for("QB"))
            )
            assert call["jobQueue"] == (cpu_queue if on_cpu else launch.JOB_QUEUE)

    def test_submit_split_cpu_uses_cpu_queue_def_and_command(self):
        import src.batch.launch as mod

        mock_batch = mock.MagicMock()
        mock_batch.submit_job.return_value = {"jobId": "cpu-job"}

        with (
            mock.patch.object(mod, "JOB_DEFINITION_CPU", "cpu-def"),
            mock.patch.object(mod, "JOB_DEFINITION_CPU_REVISION", "5"),
            mock.patch.object(mod, "JOB_QUEUE_CPU", "cpu-queue"),
        ):
            key, job_id = _submit_verified(
                "WR",
                seed=42,
                batch_client=mock_batch,
                branch="cpu",
                split_run_id="run-123",
            )

        assert key == ("WR", "cpu")
        assert job_id == "cpu-job"
        call_kwargs = mock_batch.submit_job.call_args.kwargs
        assert call_kwargs["jobQueue"] == "cpu-queue"
        assert call_kwargs["jobDefinition"] == "cpu-def:5"
        assert call_kwargs["containerOverrides"]["command"] == [
            "--position",
            "WR",
            "--seed",
            "42",
            "--branch",
            "cpu",
            "--split-run-id",
            "run-123",
        ]
        env = {e["name"]: e["value"] for e in call_kwargs["containerOverrides"]["environment"]}
        assert env["FF_SPLIT_RUN_ID"] == "run-123"
        assert env["FF_CPU_BRANCH_CORES"] == "4"
        assert env["FF_DEVICE"] == "cpu"

    @pytest.mark.parametrize("enabled", [False, True])
    def test_split_resource_controls(self, monkeypatch, enabled):
        from src.batch.job_definition import cpu_branch_environment

        monkeypatch.setattr(launch, "JOB_QUEUE_CPU", "cpu")
        monkeypatch.setattr(launch, "JOB_DEFINITION_CPU", "cpu-def")
        monkeypatch.setenv("FF_BATCH_COMPACT_MERGE", "1" if enabled else "")
        monkeypatch.setenv("FF_BATCH_SHARED_PREPARED", "1")
        monkeypatch.setenv("FF_FEATURE_CACHE_DISABLE", "0")
        monkeypatch.setenv("FF_FEATHER_CACHE_DISABLE", "1")
        batch = mock.Mock()
        batch.submit_job.side_effect = [{"jobId": b} for b in ("nn", "cpu", "merge")]
        launch._submit_split_for_position(
            "RB", 42, "split-test", batch, binding=_verified_binding()
        )
        nn, cpu, merge = [c.kwargs["containerOverrides"] for c in batch.submit_job.call_args_list]
        for trainer in nn, cpu:
            env = {i["name"]: i["value"] for i in trainer["environment"]}
            assert env["FF_FEATURE_CACHE_DISABLE"] == "0"
            assert env["FF_FEATHER_CACHE_DISABLE"] == "1"
            assert "FF_BATCH_SHARED_PREPARED" not in env  # legacy request
            assert "resourceRequirements" not in trainer
        env = {i["name"]: i["value"] for i in merge["environment"]}
        assert "FF_FEATURE_CACHE_DISABLE" not in env
        if enabled:
            assert cpu_branch_environment(2).items() <= env.items()
            assert merge["resourceRequirements"] == [
                {"type": "VCPU", "value": "2"},
                {"type": "MEMORY", "value": "3584"},
            ]
        else:
            assert "resourceRequirements" not in merge

    @pytest.mark.parametrize("schema,switch", [(2, ""), (2, "0"), (2, "1"), (1, "1")])
    def test_pinned_split_offers_prepared_handoff_to_trainers_only(
        self, monkeypatch, schema, switch
    ):
        from src.artifacts.storage import content_id
        from src.orchestration.datasets import DATA_RELEASE_FORMAT

        monkeypatch.setattr(launch, "JOB_QUEUE_CPU", "cpu")
        monkeypatch.setattr(launch, "JOB_DEFINITION_CPU", "cpu-def")
        monkeypatch.delenv("FF_LEGACY_RUN_ID")
        monkeypatch.setenv("FF_TRAIN_GIT_SHA", "a" * 40)
        monkeypatch.setenv("FF_DATASET_ID", "c" * 64)
        monkeypatch.setenv("FF_BATCH_SHARED_PREPARED", switch)
        plan = {
            "schema_version": schema,
            "git_sha": "a" * 40,
            "dataset_id": "c" * 64,
            "seed": 42,
            "positions": ["RB"],
            "job_definitions": {
                role: {"arn": role + ":2", "image": role + ":" + "a" * 40}
                for role in ("gpu", "cpu")
            },
        }
        if schema == 2:
            plan["data_format"] = DATA_RELEASE_FORMAT
            monkeypatch.setenv("FF_DATA_RELEASE", plan["dataset_id"])
        else:
            # A stale shell value must not enable handoff for a retained legacy plan.
            monkeypatch.delenv("FF_DATA_RELEASE")
            monkeypatch.setenv("FF_DATA_FORMAT", DATA_RELEASE_FORMAT)
        monkeypatch.setenv("FF_BUILD_PLAN_ID", content_id(plan))
        client = mock.Mock(side_effect=AssertionError("Unexpected plan reload"))
        monkeypatch.setattr(launch.boto3, "client", client)
        batch = mock.Mock()
        batch.submit_job.side_effect = [{"jobId": b} for b in ("nn", "cpu", "merge")]
        launch._submit_split_for_position("RB", 42, "split-test", batch, binding=plan)
        client.assert_not_called()
        for call, role in zip(batch.submit_job.call_args_list, ["gpu", "cpu", "cpu"], strict=True):
            overrides = call.kwargs["containerOverrides"]
            env = {i["name"]: i["value"] for i in overrides["environment"]}
            assert env["S3_BUCKET"] == "test-bucket"
            assert env["FF_BUILD_PLAN_ID"] == content_id(plan)
            assert env["FF_TRAIN_IMAGE_ID"] == plan["job_definitions"][role]["image"]
            if schema == 1 or "merge" in overrides["command"]:
                assert "FF_BATCH_SHARED_PREPARED" not in env
            else:
                assert env["FF_BATCH_SHARED_PREPARED"] == (switch or "0")

    def test_submit_split_for_position_adds_merge_dependencies(self):
        import src.batch.launch as mod

        mock_batch = mock.MagicMock()
        mock_batch.submit_job.side_effect = [
            {"jobId": "nn-job"},
            {"jobId": "cpu-job"},
            {"jobId": "merge-job"},
        ]

        with (
            mock.patch.object(mod, "JOB_DEFINITION_CPU", "cpu-def"),
            mock.patch.object(mod, "JOB_DEFINITION_CPU_REVISION", "2"),
            mock.patch.object(mod, "JOB_QUEUE_CPU", "cpu-queue"),
        ):
            job_ids = mod._submit_split_for_position(
                "WR", 42, "run-123", mock_batch, binding=_verified_binding()
            )

        assert job_ids == {
            ("WR", "nn"): "nn-job",
            ("WR", "cpu"): "cpu-job",
            ("WR", "merge"): "merge-job",
        }
        merge_call = mock_batch.submit_job.call_args_list[2].kwargs
        assert merge_call["dependsOn"] == [{"jobId": "nn-job"}, {"jobId": "cpu-job"}]
        assert merge_call["containerOverrides"]["command"][4:] == [
            "--branch",
            "merge",
            "--split-run-id",
            "run-123",
        ]


# ---------------------------------------------------------------------------
# Job waiting
# ---------------------------------------------------------------------------


class TestCloudWatchUrl:
    """Regression: path separators must be encoded as $252F, not $2F.

    The CloudWatch console expects the fragment path components to be
    double-URL-encoded: `/` -> `%2F` -> `$252F`. Single-encoding yields
    `$2F` and the console renders an empty log stream page.
    """

    def test_group_and_stream_use_double_encoded_slashes(self):
        from src.batch.launch import _cloudwatch_url

        url = _cloudwatch_url("my-stream/part/subpart")
        # Default BATCH_LOG_GROUP is "/aws/batch/job"
        assert "$252Faws$252Fbatch$252Fjob" in url
        assert "my-stream$252Fpart$252Fsubpart" in url
        # And never the single-encoded form that misses the `25`
        assert "$2Faws" not in url
        assert "my-stream$2Fpart" not in url


class TestWaitForJobs:
    @mock.patch("src.batch.launch.time.sleep")
    def test_wait_returns_tuples_on_success(self, mock_sleep):
        from src.batch.launch import wait_for_jobs

        mock_batch = mock.MagicMock()
        mock_batch.describe_jobs.return_value = {
            "jobs": [
                {"jobId": "job-1", "status": "SUCCEEDED", "stoppedAt": 1700000000000},
                {"jobId": "job-2", "status": "SUCCEEDED", "stoppedAt": 1700000001000},
            ]
        }

        results = wait_for_jobs({"RB": "job-1", "WR": "job-2"}, batch_client=mock_batch)
        assert results["RB"] == ("SUCCEEDED", 1700000000000)
        assert results["WR"] == ("SUCCEEDED", 1700000001000)

    @mock.patch("src.batch.launch.time.sleep")
    def test_wait_handles_failure(self, mock_sleep):
        from src.batch.launch import wait_for_jobs

        mock_batch = mock.MagicMock()
        mock_batch.describe_jobs.return_value = {
            "jobs": [
                {"jobId": "job-1", "status": "SUCCEEDED", "stoppedAt": 1},
                {"jobId": "job-2", "status": "FAILED", "statusReason": "boom"},
            ]
        }

        results = wait_for_jobs({"RB": "job-1", "WR": "job-2"}, batch_client=mock_batch)
        assert results["RB"][0] == "SUCCEEDED"
        assert results["WR"][0] == "FAILED"

    @mock.patch("src.batch.launch.time.sleep")
    def test_wait_polls_until_terminal(self, mock_sleep):
        from src.batch.launch import wait_for_jobs

        mock_batch = mock.MagicMock()
        # First call: RUNNING, second call: SUCCEEDED
        mock_batch.describe_jobs.side_effect = [
            {"jobs": [{"jobId": "job-1", "status": "RUNNING"}]},
            {"jobs": [{"jobId": "job-1", "status": "SUCCEEDED", "stoppedAt": 2}]},
        ]

        results = wait_for_jobs({"RB": "job-1"}, batch_client=mock_batch)
        assert results["RB"] == ("SUCCEEDED", 2)
        assert mock_sleep.call_count == 1


class TestBatchLifecycle:
    """W0: decompose a terminal Batch job's wall-clock into orchestration vs run.

    queue_provision = startedAt - createdAt (queue + provision + image-pull);
    run = stoppedAt - startedAt. This is the baseline a warm pre-pulled AMI
    (which shrinks the queue_provision span) is measured against.
    """

    def test_split_dependency_wait_and_real_wall(self, capsys):
        from src.batch.launch import _emit_batch_lifecycle_ledger, _job_lifecycle

        rows = {
            ("RB", "nn"): _job_lifecycle("RB/nn", "SUCCEEDED", 0, 90000, 120000),
            ("RB", "cpu"): _job_lifecycle("RB/cpu", "SUCCEEDED", 500, 50000, 100000),
            ("RB", "merge"): _job_lifecycle("RB/merge", "SUCCEEDED", 1000, 123000, 127000),
        }
        _emit_batch_lifecycle_ledger(rows)
        assert rows["RB", "merge"]["dependency_wait_s"] == 119
        assert rows["RB", "merge"]["ready_to_start_s"] == 3
        assert "observed_span_s=127.0 last_stop=RB/merge" in capsys.readouterr().out

    def test_image_pull_samples_distinguish_zero_missing_and_failed_clusters(self, monkeypatch):
        from src.batch import launch

        start = datetime.datetime(2026, 12, 25, tzinfo=datetime.UTC)
        tasks = {k: f"arn:aws:ecs:us-east-1:123:task/a/{k}" for k in ("cold", "warm", "missing")}
        tasks.update(short="arn:aws:ecs:us-east-1:123:task/abc", failed="arn:ecs:task/b/id")
        rows = {key: {} for key in tasks}
        ecs = mock.Mock()
        ecs.describe_tasks.side_effect = [
            {
                "tasks": [
                    {
                        "taskArn": tasks[key],
                        "pullStartedAt": start,
                        "pullStoppedAt": start + datetime.timedelta(seconds=duration),
                    }
                    for key, duration in (("cold", 71.125), ("warm", 0))
                ]
                + [{"taskArn": tasks["missing"]}]
            },
            RuntimeError("no permission"),
        ]
        monkeypatch.setattr(launch.boto3, "client", mock.Mock(return_value=ecs))
        launch._record_image_pulls(rows, tasks)
        assert ecs.describe_tasks.call_count == 2
        assert rows["cold"]["image_pull_s"] == 71.125
        assert rows["warm"]["image_pull_s"] == 0
        assert rows["missing"] == rows["failed"] == rows["short"] == {}

    def test_job_lifecycle_span_math(self):
        from src.batch.launch import _job_lifecycle

        # createdAt=1000ms; startedAt=121000ms -> 120s queue+provision+pull;
        # stoppedAt=151000ms -> 30s run.
        entry = _job_lifecycle("RB", "SUCCEEDED", 1000, 121000, 151000)
        assert entry["queue_provision_s"] == 120.0
        assert entry["run_s"] == 30.0
        assert entry["total_s"] == 150.0
        assert entry["status"] == "SUCCEEDED"

    def test_timeout_marks_partial_ledger_and_preserves_retry_evidence(
        self, tmp_path, monkeypatch, capsys
    ):
        import json

        from src.batch import launch

        path = tmp_path / "lifecycle.json"
        monkeypatch.setenv("FF_BATCH_LIFECYCLE_FILE", str(path))
        batch = mock.Mock()
        batch.describe_jobs.return_value = {
            "jobs": [
                {
                    "jobId": "job-1",
                    "status": "SUCCEEDED",
                    "createdAt": 1000,
                    "startedAt": 5000,
                    "stoppedAt": 8000,
                    "attempts": [
                        {"container": {"exitCode": 137}, "statusReason": "Host EC2 reclaimed"},
                        {"container": {"exitCode": 0}, "startedAt": 5000, "stoppedAt": 8000},
                    ],
                },
                {
                    "jobId": "job-2",
                    "status": "RUNNABLE",
                    "createdAt": 2000,
                    "attempts": [
                        {
                            "startedAt": 3400,
                            "stoppedAt": 5600,
                            "container": {"exitCode": 137, "reason": "reclaimed"},
                        }
                    ],
                },
            ]
        }
        with (
            mock.patch.object(launch.time, "monotonic", side_effect=[0, 1, 20]),
            mock.patch.object(launch.time, "sleep"),
        ):
            launch.wait_for_jobs({"RB": "job-1", "TE": "job-2"}, 10, batch)
        ledger = json.loads(path.read_text())
        assert ledger["TE"]["status"] == "TIMED_OUT"
        assert ledger["TE"]["job_id"] == "job-2"
        assert ledger["TE"]["created_at_ms"] == 2000
        assert ledger["TE"]["last_observed_status"] == "RUNNABLE"
        assert ledger["TE"]["stopped_at_ms"] is ledger["TE"]["total_s"] is None
        assert ledger["TE"]["attempts"] == [
            {
                "attempt": 1,
                "started_at_ms": 3400,
                "stopped_at_ms": 5600,
                "exit_code": 137,
                "reason": "reclaimed",
            }
        ]
        attempts = ledger["RB"]["attempts"]
        assert [r["exit_code"] for r in attempts] == [137, 0]
        assert attempts[0]["reason"] == "Host EC2 reclaimed"
        assert "partial=true" in capsys.readouterr().out

    def test_job_lifecycle_none_safe(self):
        from src.batch.launch import _job_lifecycle

        # A job that never started a container (FAILED pre-run) has no startedAt.
        entry = _job_lifecycle("WR", "FAILED", 1000, None, None)
        assert entry["queue_provision_s"] is None
        assert entry["run_s"] is None
        assert entry["total_s"] is None
        assert entry["status"] == "FAILED"

    @mock.patch("src.batch.launch.time.sleep")
    def test_wait_writes_lifecycle_ledger(self, mock_sleep, monkeypatch, tmp_path):
        import json as _json

        from src.batch.launch import wait_for_jobs

        ledger = tmp_path / "batch_lifecycle.json"
        monkeypatch.setenv("FF_BATCH_LIFECYCLE_FILE", str(ledger))

        mock_batch = mock.MagicMock()
        mock_batch.describe_jobs.return_value = {
            "jobs": [
                {
                    "jobId": "job-1",
                    "status": "SUCCEEDED",
                    "createdAt": 1000,
                    "startedAt": 121000,
                    "stoppedAt": 151000,
                },
            ]
        }

        results = wait_for_jobs({"RB": "job-1"}, batch_client=mock_batch)
        assert results["RB"][0] == "SUCCEEDED"
        assert ledger.exists()
        data = _json.loads(ledger.read_text())
        assert data["RB"]["queue_provision_s"] == 120.0
        assert data["RB"]["run_s"] == 30.0

    @mock.patch("src.batch.launch.time.sleep")
    def test_wait_no_ledger_file_when_env_unset(self, mock_sleep, monkeypatch, tmp_path):
        from src.batch.launch import wait_for_jobs

        monkeypatch.delenv("FF_BATCH_LIFECYCLE_FILE", raising=False)
        mock_batch = mock.MagicMock()
        mock_batch.describe_jobs.return_value = {
            "jobs": [{"jobId": "job-1", "status": "SUCCEEDED", "stoppedAt": 2}]
        }
        # Env unset: no file written, no raise even though timestamps are absent.
        results = wait_for_jobs({"RB": "job-1"}, batch_client=mock_batch)
        assert results["RB"] == ("SUCCEEDED", 2)
        assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("split", [False, True])
def test_dry_run_lists_dispatch_without_aws(monkeypatch, capsys, split):
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.setenv("FF_BATCH_COMPACT_MERGE", "1")
    monkeypatch.setattr(
        launch.boto3, "client", lambda *_a, **_k: pytest.fail("AWS call in dry run")
    )
    monkeypatch.setattr(launch, "JOB_DEFINITION_CPU", "cpu-def")
    monkeypatch.setattr(launch, "JOB_QUEUE_CPU", "cpu-queue")
    argv = ["launch", "--positions", "WR", "K", "--seed", "99", "--dry-run"]
    monkeypatch.setattr("sys.argv", argv + (["--split"] if split else []))
    launch.main()
    out = capsys.readouterr().out
    for field in (
        "DRY RUN",
        "region:",
        "bucket:       <unset>",
        "queue:",
        "definition:",
        "seed:         99",
        "- WR",
        "- K",
    ):
        assert field in out
    if split:
        for field in (
            "split:        true",
            "merge overrides:",
            "'type': 'VCPU', 'value': '2'",
            "'type': 'MEMORY', 'value': '3584'",
            "WR   nn",
            "WR   cpu",
            "WR   merge",
            "dependsOn nn+cpu",
        ):
            assert field in out
    else:
        assert "merge overrides:" not in out


@pytest.fixture()
def operator(monkeypatch, tmp_path):
    mock_submission_boundaries(monkeypatch, launch)
    monkeypatch.delenv("FF_S3_BUCKET", raising=False)
    monkeypatch.setenv("S3_BUCKET", "ci-bucket")
    for name in ("FF_BUILD_PLAN_ID", "FF_REQUIRE_BUILD_PLAN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FF_LEGACY_RUN_ID", "unit-launch-request")
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", "a" * 40)
    monkeypatch.setattr(launch, "JOB_DEFINITION_REVISION", "1")
    monkeypatch.setattr(launch, "JOB_IDS_FILE", str(tmp_path / "jobs.json"))
    monkeypatch.setattr(launch.boto3, "client", mock.Mock())
    for name in (
        "upload_data",
        "register_submission_source",
        "download_artifacts",
        "_append_benchmark_history",
    ):
        monkeypatch.setattr(launch, name, mock.Mock())
    monkeypatch.setattr(
        launch.run_history, "create_run", mock.Mock(return_value="unit-history-run")
    )
    monkeypatch.setattr(
        launch, "submit_job", mock.Mock(side_effect=lambda pos, seed, **kw: (pos, f"job-{pos}"))
    )
    monkeypatch.setattr(
        launch,
        "wait_for_jobs",
        mock.Mock(side_effect=lambda jobs, **kw: {p: ("SUCCEEDED", 0) for p in jobs}),
    )
    return ["launch", "--positions", "QB", "RB", "--seed", "11", "--wait-timeout", "1234"]


@pytest.mark.parametrize("wait,append", [(True, True), (False, True), (True, False)])
def test_operator_launch_and_collection(operator, monkeypatch, tmp_path, capsys, wait, append):
    monkeypatch.setattr(
        "sys.argv", operator + ["--wait", str(wait), "--append-history", str(append)]
    )
    launch.main()
    launch.upload_data.assert_called_once()
    assert sorted(c.args for c in launch.submit_job.call_args_list) == [("QB", 11), ("RB", 11)]
    assert launch.run_history.create_run.called == append
    assert launch._append_benchmark_history.called == (wait and append)
    if wait and append:
        assert launch._append_benchmark_history.call_args.args == (["QB", "RB"],)
    payload = json.loads((tmp_path / "jobs.json").read_text())
    assert payload["expected_positions"] == ["QB", "RB"]
    assert payload["jobs"] == {"QB": "job-QB", "RB": "job-RB"}
    out = capsys.readouterr().out
    if wait:
        assert launch.wait_for_jobs.call_args.kwargs["timeout_seconds"] == 1234
        assert sorted(launch.download_artifacts.call_args.args[0]) == ["QB", "RB"]
        assert "All done." in out
    else:
        launch.wait_for_jobs.assert_not_called()
        launch.download_artifacts.assert_not_called()
        assert "aws batch describe-jobs" in out


@pytest.mark.parametrize("failure", ["submit", "wait"])
def test_partial_launch_failure_downloads_successful_models(operator, monkeypatch, capsys, failure):
    if failure == "submit":

        def submit(pos, seed, **kwargs):
            if pos == "QB":
                raise RuntimeError("transient aws fault")
            return pos, "job-RB"

        launch.submit_job.side_effect = submit
    else:
        launch.wait_for_jobs.side_effect = lambda *a, **kw: {
            "QB": ("FAILED", 0),
            "RB": ("SUCCEEDED", 0),
        }
    monkeypatch.setattr("sys.argv", operator)
    with pytest.raises(SystemExit) as error:
        launch.main()
    assert error.value.code == 1
    launch.download_artifacts.assert_called_once_with(["RB"])
    out = capsys.readouterr().out
    if failure == "submit":
        assert "[QB] FAILED to submit" in out and "transient aws fault" in out
        assert launch.wait_for_jobs.call_args.args == ({"RB": "job-RB"},)
    else:
        assert "Failed positions" in out and "QB" in out


def test_recovery_breadcrumb_labels_split_jobs(tmp_path):
    ids_path = tmp_path / "ids.json"
    launch._write_job_ids_file(
        str(ids_path),
        ["WR"],
        {("WR", "nn"): "j-nn", ("WR", "cpu"): "j-cpu", ("WR", "merge"): "j-merge"},
    )
    payload = json.loads(ids_path.read_text())
    assert payload["expected_positions"] == ["WR"]
    assert payload["jobs"] == {"WR/nn": "j-nn", "WR/cpu": "j-cpu", "WR/merge": "j-merge"}
    # Recovery metadata remains best-effort after a successful submit.
    launch._write_job_ids_file(str(tmp_path / "missing/ids.json"), ["WR"], {"WR": "j"})
