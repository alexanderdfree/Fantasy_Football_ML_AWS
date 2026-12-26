"""Rollout gates wait for real compatible data, never mutate service state."""

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from src.data.release import (
    DATA_PRODUCER_PATHS,
    SPLIT_NAMES,
    data_producer_hashes,
    producer_fingerprint,
)
from src.scripts import wait_data_release as gate

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


class S3:
    def __init__(self):
        self.objects = {}
        self.reads = []

    def get_object(self, *, Bucket, Key):
        self.reads.append(Key)
        if Key not in self.objects:
            raise FileNotFoundError(Key)
        return {"Body": io.BytesIO(self.objects[Key])}

    def publish(self, producer):
        names = [*(f"splits/{name}" for name in SPLIT_NAMES), "raw/weekly.parquet"]
        manifest = {
            "schema_version": 1,
            "producer": producer,
            "files": {name: {"sha256": "0" * 64, "bytes": 1} for name in names},
        }
        body = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        release = hashlib.sha256(body).hexdigest()
        self.objects[f"data/releases/{release}/manifest.json"] = body
        self.objects["data/manifest.json"] = json.dumps(
            {"schema_version": 1, "release_id": release}
        ).encode()
        self.objects[f"data/by-producer/{producer_fingerprint(producer)}/manifest.json"] = (
            self.objects["data/manifest.json"]
        )
        return release


@pytest.fixture
def producers(tmp_path, monkeypatch):
    monkeypatch.delenv("FF_DATA_RELEASE", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "src/config.py").write_text("SEASONS = [2025]\n")
    return tmp_path


def test_unrelated_docs_deploy_reuses_compatible_snapshot(producers):
    s3 = S3()
    expected = s3.publish(data_producer_hashes(producers))
    (producers / "README.md").write_text("New docs, identical data recipe")

    def no_wait(seconds):
        raise AssertionError("unrelated deploy should not wait")

    assert (
        gate.wait_for_release(s3, "bucket", revision="docs", repo_root=producers, sleep=no_wait)
        == expected
    )


def test_initial_rollout_waits_even_before_pending_marker_exists(producers):
    s3 = S3()
    waits = []
    now = [0]

    def publish_after_wait(seconds):
        waits.append(seconds)
        now[0] += seconds
        s3.publish(data_producer_hashes(producers))

    selected = gate.wait_for_release(
        s3,
        "bucket",
        revision="initial",
        repo_root=producers,
        timeout=60,
        interval=10,
        clock=lambda: now[0],
        sleep=publish_after_wait,
    )
    assert len(selected) == 64 and waits == [10]


def test_missing_pending_cannot_bypass_incompatible_snapshot(producers):
    s3 = S3()
    s3.publish({"src/config.py": "old"})
    now = [0]

    def tick(seconds):
        now[0] += seconds

    with pytest.raises(TimeoutError, match="Existing service was not changed"):
        gate.wait_for_release(
            s3,
            "bucket",
            revision="change",
            repo_root=producers,
            timeout=20,
            interval=10,
            clock=lambda: now[0],
            sleep=tick,
        )
    assert now[0] == 20


def test_failed_rebuild_aborts_without_waiting(producers):
    s3 = S3()
    for kind in ("pending", "failed"):
        s3.objects[f"splits-rebuild-markers/{kind}/change.txt"] = b"run-12"
    with pytest.raises(RuntimeError, match="rebuild run-12 failed.*refusing rollout"):
        gate.wait_for_release(
            s3,
            "bucket",
            revision="change",
            repo_root=producers,
            sleep=lambda seconds: pytest.fail("must fail immediately"),
        )


def test_retry_is_not_cancelled_by_previous_failure(producers):
    s3 = S3()
    s3.objects["splits-rebuild-markers/pending/change.txt"] = b"retry"
    s3.objects["splits-rebuild-markers/failed/change.txt"] = b"older"

    def publish(seconds):
        s3.publish(data_producer_hashes(producers))

    assert gate.wait_for_release(
        s3, "bucket", revision="change", repo_root=producers, sleep=publish
    )


def test_image_revision_hashes_are_independent_of_advanced_checkout(producers, monkeypatch):
    monkeypatch.chdir(producers)

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    git("init", "-q")
    retired = Path("src/analysis/sleeper_loader.py")
    retired.parent.mkdir()
    retired.write_text("# data producer in an older image")
    contract = Path("src/data/release.py")
    contract.parent.mkdir()
    contract.write_text(
        f"DATA_PRODUCER_PATHS = {(*DATA_PRODUCER_PATHS, str(retired))!r}\n"
        "raise AssertionError('must not execute')\n"
    )
    git("add", "src")
    git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "image")
    image = git("rev-parse", "HEAD")
    expected = {
        **data_producer_hashes(producers),
        str(retired): hashlib.sha256(retired.read_bytes()).hexdigest(),
    }
    # A module can survive as a diagnostic even after the data path drops it.
    contract.write_text(f"DATA_PRODUCER_PATHS = {DATA_PRODUCER_PATHS!r}\n")
    git(
        "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qam", "retire shim"
    )
    assert gate.producer_hashes_at_revision("HEAD") == data_producer_hashes(producers)
    (producers / "src/config.py").write_text("SEASONS = [2026]\n")
    assert gate.producer_hashes_at_revision(image) == expected
    assert data_producer_hashes(producers) != expected


def workflow(name):
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text())


def test_actions_use_private_deployment_configuration():
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        doc = workflow(path.name)
        env = doc.get("env", {})
        for job in doc["jobs"].values():
            for step in job.get("steps", []):
                if "configure-aws-credentials" in step.get("uses", ""):
                    assert step["with"]["mask-aws-account-id"] is True, path
        for key in ("S3_BUCKET", "FF_MODEL_S3_BUCKET"):
            if key in env:
                assert env[key] == "${{ secrets.S3_BUCKET }}", (path, key)


@pytest.mark.parametrize(
    ("name", "job"),
    [
        ("ablate-rb-gate.yml", "ablate"),
        ("retune-lgbm.yml", "retune"),
        ("batch-image.yml", "build-and-push"),
        ("train-batch.yml", "train"),
        ("maintenance-image.yml", "build"),
    ],
)
def test_validate_bucket_before_aws_access(name, job):
    steps = workflow(name)["jobs"][job]["steps"]
    guard = next(step for step in steps if "Require S3_BUCKET" in step.get("name", ""))
    credentials = next(
        step for step in steps if "configure-aws-credentials" in step.get("uses", "")
    )
    assert steps.index(guard) < steps.index(credentials)
    validate = guard["run"]
    for value in (
        "",
        "s3://wrong-format",
        "artifacts/data",
        "two words",
        "unsafe;exit 0",
        "example-bucket",
    ):
        result = subprocess.run(
            ["bash", "-e", "-c", validate],
            env={"S3_BUCKET": value},
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == (value == "example-bucket")
    if job in ("ablate", "retune"):
        assert any("-e S3_BUCKET=$S3_BUCKET" in step.get("run", "") for step in steps)


@pytest.mark.parametrize(
    ("name", "job"),
    [("ablate-rb-gate.yml", "ablate"), ("retune-lgbm.yml", "retune"), ("train-ec2.yml", "train")],
)
def test_ec2_host_comes_from_a_validated_secret(name, job, tmp_path):
    steps = workflow(name)["jobs"][job]["steps"]
    step = next(s for s in steps if s.get("id") == "inst")
    assert step["env"]["ID"] == "${{ secrets.EC2_TRAINER_INSTANCE_ID }}"
    outputs = tmp_path / "outputs"
    for instance in ("", "not-an-instance", "i-12345678", "i-" + "a" * 17):
        result = subprocess.run(
            ["bash", "-e", "-c", step["run"]],
            env={"ID": instance, "GITHUB_OUTPUT": str(outputs)},
            capture_output=True,
            text=True,
        )
        assert (result.returncode == 0) == instance.startswith("i-")
    assert outputs.read_text().splitlines() == ["id=i-12345678", "id=i-" + "a" * 17]


@pytest.mark.parametrize(
    ("name", "job"), [("ablate-rb-gate.yml", "ablate"), ("retune-lgbm.yml", "retune")]
)
def test_ec2_diagnostics_pin_the_selected_image_release_before_starting_the_host(name, job):
    steps = workflow(name)["jobs"][job]["steps"]
    checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
    image = next(step for step in steps if step.get("id") == "img")
    gate = next(step for step in steps if "src.scripts.wait_data_release" in step.get("run", ""))
    start = next(step for step in steps if "aws ec2 start-instances" in step.get("run", ""))
    assert steps.index(checkout) < steps.index(image) < steps.index(gate) < steps.index(start)
    assert checkout["with"]["fetch-depth"] == 0
    assert "src.scripts.resolve_training_image ec2" in image["run"]
    assert gate["env"]["IMAGE_SHA"] == "${{ steps.img.outputs.image_sha }}"
    assert '--revision "$IMAGE_SHA"' in gate["run"]
    assert '--bucket "$S3_BUCKET"' in gate["run"] and "--pin-training" in gate["run"]
    assert "if" not in gate and not gate.get("continue-on-error")


def test_deploy_gate_precedes_all_running_service_changes():
    steps = workflow("deploy.yml")["jobs"]["deploy"]["steps"]
    gate_index = next(
        i
        for i, step in enumerate(steps)
        if "src.artifacts.serving_snapshot wait" in step.get("run", "")
    )
    gate = steps[gate_index]
    assert "--bind-data" in gate["run"] and "--task-definition" in gate["run"]
    changes = [
        i
        for i, step in enumerate(steps)
        if "src.artifacts.deployment deploy" in step.get("run", "")
        or "aws elbv2 modify" in step.get("run", "")
        or "amazon-ecs-deploy-task-definition" in step.get("uses", "")
    ]
    assert changes and all(i > gate_index for i in changes)
    assert gate.get("continue-on-error") is not True
    assert "--timeout 2400" in gate["run"]


@pytest.mark.parametrize("name", ["train-batch.yml", "train-ec2.yml"])
def test_training_gates_all_event_types_and_pins_before_submitting(name):
    steps = workflow(name)["jobs"]["train"]["steps"]
    command = "src.orchestration.build_plan" if name == "train-batch.yml" else "wait_data_release"
    gate_index = next(i for i, step in enumerate(steps) if command in step.get("run", ""))
    gate = steps[gate_index]
    assert "if" not in gate and gate.get("continue-on-error") is not True
    submit_index = next(i for i, step in enumerate(steps) if step.get("id") == "train")
    assert gate_index < submit_index
    if name == "train-batch.yml":
        assert "--timeout 3600" in gate["run"]
        env = steps[submit_index]["env"]
        assert env["FF_DATA_RELEASE"] == env["FF_DATASET_ID"]
        assert env["FF_DATA_FORMAT"] == "data-release-v1"
    else:
        assert "--pin-training" in gate["run"]
    assert "proceeding with current S3 splits" not in json.dumps(steps)


def test_refresh_covers_every_data_producer_and_publishes_failure_marker():
    document = workflow("refresh-splits.yml")
    triggers = document.get("on", document.get(True))
    paths = triggers["push"]["paths"]
    expected = {f"{name}/**" if (ROOT / name).is_dir() else name for name in DATA_PRODUCER_PATHS}
    assert set(paths) == expected
    marker = next(
        step
        for step in document["jobs"]["refresh"]["steps"]
        if "splits-rebuild-markers/failed/" in step.get("run", "")
    )
    assert marker["if"] == "failure()"


@pytest.mark.parametrize(
    "name,producer,output,rollout",
    [
        ("train-batch.yml", "train", "data_release", "ecs_rollout"),
        ("train-ec2.yml", "train", "data_release", "ecs_rollout"),
        ("refresh-splits.yml", "refresh", "release_id", "rollout"),
    ],
)
def test_snapshot_publishers_forward_the_verified_release(name, producer, output, rollout):
    caller = workflow(name)
    build = caller["jobs"][producer]
    assert build["outputs"][output]
    if producer == "refresh":
        assert "steps.publish.outputs.release_id" in build["outputs"][output]
    snapshot = next(
        s for s in build["steps"] if "src.prediction.build_snapshot" in s.get("run", "")
    )
    # A failed optional snapshot build must not block raw-data publication.
    # The rollout still requires a compatible published snapshot in all cases.
    assert snapshot.get("continue-on-error", False) is (producer == "refresh")
    assert "aws ecs update-service" not in json.dumps(build["steps"])
    job = caller["jobs"][rollout]
    assert job["needs"] == producer
    assert job["uses"] == "./.github/workflows/_rollout.yml"
    assert job["with"]["release_id"] == "${{ needs." + producer + ".outputs." + output + " }}"
    shared = workflow("_rollout.yml")
    assert shared["env"]["S3_BUCKET"] == caller["env"]["S3_BUCKET"]
    assert caller["concurrency"]["group"] != shared["jobs"]["rollout"]["concurrency"]["group"]
    assert set(job["secrets"]) == {"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3_BUCKET"}
    assert job["secrets"]["S3_BUCKET"] == "${{ secrets.S3_BUCKET }}"
    assert shared[True]["workflow_call"]["secrets"]["S3_BUCKET"]["required"] is True


def test_release_rollout_serializes_with_deploy_and_restores_on_interruption():
    shared = workflow("_rollout.yml")
    deploy = workflow("deploy.yml")
    for key in ("AWS_REGION", "ECS_CLUSTER", "ECS_SERVICE"):
        assert shared["env"][key] == deploy["env"][key]
    job = shared["jobs"]["rollout"]
    assert job["concurrency"]["group"] == deploy["concurrency"]["group"] == "deploy-fantasy-service"
    assert job["concurrency"]["cancel-in-progress"] is False
    advance = next(
        s for s in job["steps"] if "src.scripts.advance_data_release" in s.get("run", "")
    )
    assert advance["env"]["DATA_RELEASE"] == "${{ inputs.release_id }}"
    assert '--release-id "$DATA_RELEASE"' in advance["run"]
    assert "--state data-release-rollout.json" in advance["run"]
    restore = next(
        s for s in job["steps"] if "src.artifacts.deployment restore" in s.get("run", "")
    )
    assert "failure()" in restore["if"] and "cancelled()" in restore["if"]
    assert "--state data-release-rollout.json" in restore["run"]
