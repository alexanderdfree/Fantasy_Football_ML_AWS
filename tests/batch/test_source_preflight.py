"""Source identity must be verified before training or job allocation."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml
from botocore.exceptions import ClientError

from src.artifacts import publication
from src.artifacts import source as artifact_publication
from src.batch import launch, train
from src.shared.registry import ALL_POSITIONS

pytestmark = pytest.mark.unit
SHA = "a" * 40


@pytest.fixture(autouse=True)
def publication_context(monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    for key in (
        "FF_BUILD_PLAN_ID",
        "FF_DATASET_ID",
        "FF_DATA_RELEASE",
        "FF_DATA_FORMAT",
        "FF_REQUIRE_BUILD_PLAN",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("FF_LEGACY_RUN_ID", "source-preflight")
    monkeypatch.setattr(
        publication, "image_source_sha", lambda: artifact_publication.image_source_sha()
    )


class ComputeReached(Exception):
    pass


def train_argv(monkeypatch, pos, branch):
    args = ["train", "--position", pos, "--branch", branch]
    if branch != "full":
        args += ["--split-run-id", "preflight"]
    monkeypatch.setattr("sys.argv", args)


@pytest.mark.parametrize("pos", ALL_POSITIONS)
@pytest.mark.parametrize("branch", ["full", "nn", "cpu", "merge"])
@pytest.mark.parametrize("failure", ["missing_sha", "image_mismatch", "missing_registration"])
def test_training_rejects_source_before_compute(monkeypatch, pos, branch, failure):
    train_argv(monkeypatch, pos, branch)
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", "" if failure == "missing_sha" else SHA)
    monkeypatch.setattr(
        artifact_publication,
        "image_source_sha",
        lambda: "b" * 40 if failure == "image_mismatch" else SHA,
    )
    s3 = Mock()
    s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
    client = Mock(return_value=s3)
    monkeypatch.setattr(train.boto3, "client", client)
    blocked = []
    for name in (
        "_assert_gpu",
        "seed_everything",
        "sync_raw_data",
        "get_runner",
        "_merge_split_artifacts",
    ):
        stub = Mock(side_effect=AssertionError(f"Unexpected compute: {name}"))
        monkeypatch.setattr(train, name, stub)
        blocked.append(stub)
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    for stub in blocked:
        stub.assert_not_called()
    if failure == "missing_sha":
        client.assert_not_called()


@pytest.mark.parametrize("pos", ALL_POSITIONS)
@pytest.mark.parametrize("branch", ["full", "nn", "cpu", "merge"])
def test_verified_image_reaches_existing_compute_path(monkeypatch, pos, branch):
    train_argv(monkeypatch, pos, branch)
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", SHA)
    monkeypatch.setattr(artifact_publication, "image_source_sha", lambda: SHA)
    from tests.artifacts.storage import MemoryS3

    s3 = MemoryS3()
    record = {"source_sha": SHA, "source_order": 1, "lineage": [SHA]}
    s3.objects[artifact_publication.source_key("models", SHA)] = json.dumps(record).encode()
    monkeypatch.setattr(train.boto3, "client", lambda *_: s3)
    monkeypatch.setattr(train, "_assert_gpu", lambda *_a, **_k: None)
    monkeypatch.setattr(train, "seed_everything", Mock(side_effect=ComputeReached))
    with pytest.raises(ComputeReached):
        train.main()
    assert any("/intents/" in key for key in s3.objects)


@pytest.mark.parametrize("sha,revision", [(None, "12"), ("short", "12"), (SHA, None)])
def test_direct_submission_missing_source_or_revision_fails_before_aws(monkeypatch, sha, revision):
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", sha or "")
    monkeypatch.setattr(launch, "JOB_DEFINITION", "ff-training-job")
    monkeypatch.setattr(launch, "JOB_DEFINITION_REVISION", revision)
    client = Mock(side_effect=AssertionError("AWS before validation"))
    monkeypatch.setattr(launch.boto3, "client", client)
    with pytest.raises(RuntimeError, match="source|revision|SHA"):
        launch.validate_submission_source(["QB"])
    client.assert_not_called()


def test_split_requires_cpu_revision(monkeypatch):
    monkeypatch.setenv("FF_TRAIN_GIT_SHA", SHA)
    monkeypatch.setattr(launch, "JOB_DEFINITION_REVISION", "12")
    monkeypatch.setattr(launch, "JOB_DEFINITION_CPU", "cpu-def")
    monkeypatch.setattr(launch, "JOB_DEFINITION_CPU_REVISION", None)
    with pytest.raises(RuntimeError, match="CPU_REVISION"):
        launch.validate_submission_source(ALL_POSITIONS, split=True)
    monkeypatch.setattr(launch, "JOB_DEFINITION_CPU_REVISION", "13")
    launch.validate_submission_source(ALL_POSITIONS, split=True)


@pytest.mark.parametrize("workflow", ["train-batch.yml", "train-ec2.yml"])
def test_manual_training_requires_built_image_sha_and_automatic_uses_upstream(workflow):
    root = Path(__file__).resolve().parents[2]
    doc = yaml.safe_load((root / ".github/workflows" / workflow).read_text())
    trigger = doc.get("on", doc.get(True))
    assert trigger["workflow_dispatch"]["inputs"]["image_sha"]["required"] is True
    steps = doc["jobs"]["train"]["steps"]
    step = next(s for s in steps if "FF_TRAIN_GIT_SHA" in s.get("env", {}))
    assert step["env"]["FF_TRAIN_GIT_SHA"] == (
        "${{ steps.build_plan.outputs.git_sha }}"
        if workflow == "train-batch.yml"
        else "${{ steps.image.outputs.image_sha }}"
    )
    if workflow == "train-batch.yml":
        revision = next(s for s in steps if s.get("id") == "revision")
        assert "workflow_run" not in str(revision.get("if", ""))
        assert "image_sha" in revision["env"]["HEAD_SHA"]
        assert "falling back to bare" not in revision["run"]


@pytest.mark.parametrize("sha,run_id", [("short", "identified"), (SHA, "")])
def test_standalone_benchmark_rejects_invalid_identity_before_aws(monkeypatch, sha, run_id):
    from src.batch import benchmark

    monkeypatch.setenv("FF_TRAIN_GIT_SHA", sha)
    monkeypatch.setenv("FF_LEGACY_RUN_ID", run_id)
    client = Mock(side_effect=AssertionError("AWS before validation"))
    monkeypatch.setattr(benchmark.boto3, "client", client)
    monkeypatch.setattr("sys.argv", ["benchmark", "--positions", "QB"])
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2
    client.assert_not_called()


@pytest.mark.parametrize("manual", [True, False])
def test_ec2_records_the_image_used_for_training(monkeypatch, tmp_path, manual):
    from src.batch import benchmark

    root = Path(__file__).resolve().parents[2]
    workflow = yaml.safe_load((root / ".github/workflows/train-ec2.yml").read_text())
    steps = workflow["jobs"]["train"]["steps"]
    training = next(s for s in steps if s.get("id") == "train")
    recording = next(s for s in steps if "scripts/record-benchmark.sh ec2" in s.get("run", ""))
    context = {
        "github.event.workflow_run.head_sha": "" if manual else SHA,
        "github.event.inputs.image_sha": SHA if manual else "",
        "github.sha": "b" * 40,
        "steps.image.outputs.image_sha": SHA,
    }

    def evaluate(expression):
        parts = expression.removeprefix("${{").removesuffix("}}").split("||")
        return next((context.get(p.strip(), "") for p in parts if context.get(p.strip())), "")

    trained = evaluate(training["env"]["FF_TRAIN_GIT_SHA"])
    recorded = evaluate(recording["env"]["HEAD_SHA"])
    saved = {}
    monkeypatch.setattr(
        benchmark, "download_metrics", lambda positions: {"QB": {"git_sha": trained}}
    )
    monkeypatch.setattr(benchmark, "get_git_hash", lambda *_: "b" * 7)
    monkeypatch.setattr(
        "src.batch.run_history.summarize_pipeline_result", lambda p, m: {"position": p}
    )
    monkeypatch.setattr(benchmark, "print_comparison_table", lambda *a, **k: None)
    monkeypatch.setattr(benchmark, "collect_code_fingerprints", lambda *a, **k: {})
    monkeypatch.setattr(benchmark, "RESULTS_FILE", str(tmp_path / "results.json"))
    monkeypatch.setattr(benchmark, "HISTORY_DIR", str(tmp_path))

    def append(directory, entry, **kwargs):
        saved.update(entry)
        return str(tmp_path / "record.json")

    monkeypatch.setattr(benchmark, "append_to_history", append)
    monkeypatch.setattr(benchmark, "upload_history", lambda *_, **__: None)
    benchmark.record_benchmark_run(["QB"], backend="ec2", git_hash=recorded)
    assert trained == SHA
    assert saved["git_hash"] == trained[:7]
