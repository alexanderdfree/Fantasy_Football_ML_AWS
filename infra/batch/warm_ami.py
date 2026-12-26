"""Measure, activate and roll back a pre-pulled AMI with immutable evidence.

Canaries use temporary Spot queues, the existing training launcher and isolated
artifact receipts. Production capacity limits and publication prefixes are never
used as experiment outputs.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
GPU_NAMES = {"g6.xlarge": "NVIDIA L4", "g5.xlarge": "NVIDIA A10G"}
TYPES = tuple(GPU_NAMES)
POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")
_UPLOAD_STATE = None


def save(path, value, *, strict=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)
    if _UPLOAD_STATE is not None:
        try:
            _UPLOAD_STATE(path.name, path.read_bytes())
        except Exception:
            if strict:
                raise
            print(
                f"Cleanup checkpoint could not upload; local evidence remains at {path}",
                file=sys.stderr,
            )


def recipe(sha):
    """Fingerprint the inputs to the GPU layers, excluding the two code layers."""

    def read(name):
        return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{sha}:{name}"])

    before, separator, after = read("src/batch/Dockerfile.train").partition(b"COPY src/ src/")
    instructions = [
        line.strip().split(b" ", 1)[0]
        for line in after.splitlines()
        if line.strip() and not line.lstrip().startswith(b"#")
    ]
    if not separator or instructions != [b"ARG", b"RUN", b"ENTRYPOINT"]:
        raise ValueError("Training image layout changed; review the dependency boundary")
    if b"COPY src/batch/requirements.txt " in before:
        # Keep the identity of pre-split bakes readable. The new Dockerfile
        # hashes differently even when the combined list of pins is unchanged.
        return hashlib.sha256(before + read("src/batch/requirements.txt")).hexdigest()
    if not (
        b"COPY src/batch/requirements-torch-${TRAIN_DEVICE}.txt " in before
        and b"COPY src/batch/requirements-common.txt " in before
    ):
        raise ValueError("Unrecognized GPU dependency inputs")
    digest = hashlib.sha256(before)
    for filename in ("requirements-torch-gpu.txt", "requirements-common.txt"):
        digest.update(filename.encode() + b"\0")
        digest.update(hashlib.sha256(read("src/batch/" + filename)).digest())
    return digest.hexdigest()


def layers(ecr, image):
    repository, digest = image.split("/", 1)[1].split("@", 1)
    rows = ecr.batch_get_image(repositoryName=repository, imageIds=[{"imageDigest": digest}])[
        "images"
    ]
    # ECR can return one identical manifest per tag when a digest has both
    # the source-SHA tag and :latest. Identity is the digest, not tag count.
    manifests = {row["imageManifest"] for row in rows if row["imageId"]["imageDigest"] == digest}
    if len(manifests) != 1:
        raise ValueError("Image digest is unavailable or has inconsistent manifests")
    manifest = json.loads(manifests.pop())
    if len(manifest.get("layers", [])) < 3:
        raise ValueError("Expected a single training image with dependency, code and stamp layers")
    return [layer["digest"] for layer in manifest["layers"]]


def freshness(bake, ecr, image_sha="", *, ssm):
    from src.scripts.resolve_training_image import resolve_ec2

    current = resolve_ec2(ecr, image_sha)
    baked_layers = layers(ecr, bake["image_uri"])
    selected_layers = layers(ecr, current["image_uri"])
    recommended = ssm.get_parameter(
        Name="/aws/service/ecs/optimized-ami/amazon-linux-2023/gpu/recommended/image_id"
    )["Parameter"]["Value"]
    base_current = bake["source_ami"] == recommended
    dependencies_current = (
        bake.get("eligible") is True
        and bake["dependency_recipe"] == recipe(bake["source_sha"]) == recipe(current["image_sha"])
        and baked_layers[:-2] == selected_layers[:-2]
    )
    return {
        "fresh": base_current and dependencies_current,
        "base_ami_current": base_current,
        "recommended_base_ami": recommended,
        "dependencies_current": dependencies_current,
        "current_image": current,
        "baked_dependency_layers": baked_layers[:-2],
    }


def execution_image(bake, aws, image_sha):
    """Resolve the measured GPU executable without relabeling the baked image."""
    if not image_sha:
        raise ValueError("A canary must pin an explicit image revision")
    check = freshness(bake, aws["ecr"], image_sha, ssm=aws["ssm"])
    if not check["fresh"]:
        raise ValueError("GPU layers, base AMI or recipe changed. Rebuild before the canary.")
    image = check["current_image"]
    return {"source_sha": image["image_sha"], "image_uri": image["image_uri"]}


def clients(region):
    import boto3
    from botocore.config import Config

    cfg = Config(connect_timeout=10, read_timeout=30, retries={"max_attempts": 3})
    batch_cfg = Config(connect_timeout=10, read_timeout=30, retries={"total_max_attempts": 1})
    return {
        name: boto3.client(name, region_name=region, config=batch_cfg if name == "batch" else cfg)
        for name in ("ec2", "ecs", "batch", "ecr", "s3", "ssm")
    }


def compute_environment(batch, name):
    rows = batch.describe_compute_environments(computeEnvironments=[name])["computeEnvironments"]
    return rows[0] if rows else None


def template(ec2, resources):
    selected = resources.get("launchTemplate", {})
    if selected.get("overrides"):
        raise ValueError("Per-instance launch-template overrides require a separate canary design")
    if not selected:
        return {}, {}
    selector = (
        {"LaunchTemplateId": selected["launchTemplateId"]}
        if selected.get("launchTemplateId")
        else {"LaunchTemplateName": selected["launchTemplateName"]}
    )
    row = ec2.describe_launch_template_versions(
        **selector, Versions=[selected.get("version", "$Default")]
    )["LaunchTemplateVersions"][0]
    return {"launchTemplateId": row["LaunchTemplateId"], "version": str(row["VersionNumber"])}, row[
        "LaunchTemplateData"
    ]


def template_identity(data):
    """Bind non-AMI settings even when a template uses a mutable version alias."""
    settings = {k: v for k, v in data.items() if k != "ImageId"}
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()


def check_template_ami(resources):
    if resources.get("imageId") or any(
        row.get("imageIdOverride") for row in resources.get("ec2Configuration", [])
    ):
        raise ValueError("A compute-resource AMI override would mask the launch template")


def validate_bake(bake, aws):
    from src.scripts.resolve_training_image import resolve_ec2

    if bake.get("eligible") is not True:
        raise ValueError("Bake has no verified resident-layer evidence")
    # Both CPU and GPU definitions can carry the same source SHA.
    if resolve_ec2(aws["ecr"], bake["source_sha"])["image_uri"] != bake["image_uri"]:
        raise ValueError("Bake does not match the pinned GPU training image")
    rows = aws["ec2"].describe_images(ImageIds=[bake["source_ami"], bake["candidate_ami"]])[
        "Images"
    ]
    if {row["ImageId"] for row in rows} != {bake["source_ami"], bake["candidate_ami"]}:
        raise ValueError("Source or candidate AMI is unavailable")
    if any(row["State"] != "available" or row["Architecture"] != "x86_64" for row in rows):
        raise ValueError("Both AMIs must be available x86_64 images")
    source = next(row for row in rows if row["ImageId"] == bake["source_ami"])
    if "al2023" not in source["Name"] or "gpu" not in source["Name"]:
        raise ValueError("The control must be the baked AL2023 ECS GPU source")
    candidate = next(row for row in rows if row["ImageId"] == bake["candidate_ami"])
    tags = {tag["Key"]: tag["Value"] for tag in candidate.get("Tags", [])}
    if (
        candidate == source
        or tags.get("ff-purpose") != "warm-ami"
        or tags.get("ff-source-ami") != bake["source_ami"]
        or tags.get("ff-baked-image") != bake["image_uri"]
    ):
        raise ValueError("Candidate AMI does not match the bake manifest")


def wait_until(read, ready, timeout, label, *, allow_invalid=False):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = read()
        if ready(value):
            return value
        if not allow_invalid and isinstance(value, dict) and value.get("status") == "INVALID":
            raise RuntimeError(f"{label}: {value.get('statusReason', 'INVALID')}")
        time.sleep(10)
    raise TimeoutError(f"Timed out waiting for {label}")


def create_resources(aws, baseline, bake, name, instance_type, arm, state, path):
    ec2, batch = aws["ec2"], aws["batch"]
    _, data = template(ec2, baseline["computeResources"])
    if template_identity(data) != state["template_identity"]:
        raise ValueError("Launch-template settings changed during the canary")
    data = {**data, "ImageId": bake["candidate_ami"] if arm == "warm" else bake["source_ami"]}
    owned = {"name": name, "arm": arm, "instance_type": instance_type, "jobs": {}}
    state["resources"].append(owned)
    save(path, state)  # deterministic names survive an interrupted create response
    tag = {"ff-purpose": "warm-ami-canary", "ff-warm-ami-run": state["id"]}
    launch = ec2.create_launch_template(
        LaunchTemplateName=name,
        ClientToken=name,
        LaunchTemplateData=data,
        TagSpecifications=[
            {
                "ResourceType": "launch-template",
                "Tags": [{"Key": k, "Value": v} for k, v in tag.items()],
            }
        ],
    )["LaunchTemplate"]
    owned["launch_template"] = launch["LaunchTemplateId"]
    save(path, state)
    source = baseline["computeResources"]
    resources = {
        key: copy.deepcopy(source[key])
        for key in (
            "type",
            "allocationStrategy",
            "subnets",
            "securityGroupIds",
            "instanceRole",
            "spotIamFleetRole",
            "bidPercentage",
        )
        if key in source
    }
    resources.update(
        minvCpus=0,
        desiredvCpus=0,
        maxvCpus=4,
        instanceTypes=[instance_type],
        tags=tag,
        ec2Configuration=[{"imageType": "ECS_AL2023_NVIDIA"}],
        launchTemplate={"launchTemplateId": launch["LaunchTemplateId"], "version": "1"},
    )
    batch.create_compute_environment(
        computeEnvironmentName=name,
        type="MANAGED",
        state="ENABLED",
        serviceRole=baseline["serviceRole"],
        computeResources=resources,
        tags=tag,
    )
    ce = wait_until(
        lambda: compute_environment(batch, name), lambda v: v and v["status"] == "VALID", 300, name
    )
    owned["cluster"] = ce["ecsClusterArn"]
    batch.create_job_queue(
        jobQueueName=name,
        state="ENABLED",
        priority=1,
        computeEnvironmentOrder=[{"order": 1, "computeEnvironment": name}],
        tags=tag,
    )
    wait_until(
        lambda: batch.describe_job_queues(jobQueues=[name])["jobQueues"],
        lambda values: bool(values) and values[0]["status"] == "VALID",
        300,
        name + " queue",
    )
    save(path, state)
    return owned


def _run_coordinate(name):
    """Only the isolated launcher may select data, destinations and publication IDs."""
    return name.startswith(
        (
            "FF_JOB_",
            "FF_BUILD_",
            "FF_MODEL_S3_",
            "FF_PUBLICATION_",
            "FF_BENCHMARK_",
            "FF_SPLIT_",
            "FF_RESULT_CACHE_",
            "FF_SERVING_",
            "FF_CAMPAIGN_",
        )
    ) or name in {
        "S3_BUCKET",
        "S3_DATA_PREFIX",
        "FF_S3_BUCKET",
        "FF_REQUIRE_BUILD_PLAN",
        "FF_DATA_RELEASE",
        "FF_DATASET_ID",
        "FF_DATA_FORMAT",
        "FF_DATA_PRODUCER_SHA256",
        "FF_LEGACY_RUN_ID",
        "FF_TRAIN_GIT_SHA",
        "FF_TRAIN_IMAGE_ID",
        "FF_AB_RUN_ID",
        "FF_AB_S3_PREFIX",
        "FF_ABLATE_RUN_ID",
        "FF_ABLATE_S3_PREFIX",
        "FF_MAINTENANCE_LOCK_TABLE",
        "FF_BATCH_JOB_IDS_FILE",
        "FF_BATCH_LIFECYCLE_FILE",
    }


def _worker_fingerprint(container, *, observed=False):
    """Hash effective execution settings without recording raw environment values."""
    values = {
        item["name"]: item["value"]
        for item in container.get("environment", [])
        if not _run_coordinate(item["name"])
    }
    if not observed:
        # Mirrors launch.submit_job() for full jobs. Empty workflow variables
        # leave job-definition values in effect.
        values["LOG_EVERY"] = "1"
        for key in ("FF_CUDA_GRAPH", "FF_CUDA_GRAPH_FULL"):
            if value := os.getenv(key):
                values[key] = value
        for key in ("FF_FEATURE_CACHE_DISABLE", "FF_FEATHER_CACHE_DISABLE"):
            if os.getenv(key) in {"0", "1"}:
                values[key] = os.environ[key]
    settings = {
        "environment": values,
        "memory": container.get("memory"),
        "vcpus": container.get("vcpus"),
        "resources": {
            item["type"]: item["value"] for item in container.get("resourceRequirements", [])
        },
        "secrets": {
            item["name"]: item["valueFrom"]
            for item in container.get("secrets", [])
            if not _run_coordinate(item["name"])
        },
    }
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def _verify_worker_settings(aws, evidence, current_image):
    from src.scripts.resolve_training_image import resolve_batch

    measured = evidence.get("worker_fingerprint")
    if not measured:
        raise ValueError("No measured worker settings. Repeat the full canary.")
    bound = resolve_batch(
        aws["batch"],
        aws["s3"],
        evidence["bucket"],
        sha=current_image["image_sha"],
        include_definition=True,
    )
    live = aws["batch"].describe_job_definitions(jobDefinitions=[bound["job_definition"]])[
        "jobDefinitions"
    ][0]
    if measured != _worker_fingerprint(live["containerProperties"]):
        raise ValueError("Current GPU worker settings differ from the measured canary")


def job_definition(aws, execution, state, path, *, template_revision=None):
    from src.scripts.resolve_training_image import resolve_batch

    # A branch build publishes immutable ECR tags but must never advance the
    # production definition family or SHA-to-revision mappings. An explicitly
    # pinned revision contributes only its worker settings. execution_image()
    # bound the executable to the branch's actual GPU digest before this step.
    if template_revision is not None and template_revision < 1:
        raise ValueError("The canary template must be a positive ff-training-job revision")
    bound = resolve_batch(
        aws["batch"],
        aws["s3"],
        state["bucket"],
        sha=execution["source_sha"] if template_revision is None else "",
        revision=str(template_revision) if template_revision is not None else "",
        include_definition=True,
    )
    state["template_definition"] = bound["job_definition"]
    original = aws["batch"].describe_job_definitions(jobDefinitions=[bound["job_definition"]])[
        "jobDefinitions"
    ][0]
    properties = copy.deepcopy(original["containerProperties"])
    properties["image"] = execution["image_uri"]
    for field in ("environment", "secrets"):
        if field in properties:
            properties[field] = [
                item for item in properties[field] if not _run_coordinate(item["name"])
            ]
    state["worker_fingerprint"] = _worker_fingerprint(properties)
    # Recover a lost registration response by unique family and ownership tags.
    state["registration_pending"] = True
    save(path, state)
    response = aws["batch"].register_job_definition(
        jobDefinitionName=state["id"],
        type="container",
        containerProperties=properties,
        platformCapabilities=["EC2"],
        retryStrategy={"attempts": 1},
        tags={"ff-purpose": "warm-ami-canary", "ff-warm-ami-run": state["id"]},
    )
    state["job_definition"] = response["jobDefinitionArn"]
    state["registration_pending"] = False
    save(path, state)
    return {
        "image_sha": execution["source_sha"],
        "gpu_definition": response["jobDefinitionArn"],
        "cpu_definition": response["jobDefinitionArn"],
        "gpu_image": execution["image_uri"],
        "cpu_image": execution["image_uri"],
    }


@contextlib.contextmanager
def environment(values):
    prior = dict(os.environ)
    for key in list(os.environ):
        if _run_coordinate(key):
            os.environ.pop(key)
    os.environ.update(values)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(prior)


def submit(aws, state, path, owned, position, binding):
    from src.batch import launch

    prefix = f"experiments/warm-ami/{state['id']}/{owned['name']}/models"
    values = {
        "FF_S3_BUCKET": state["bucket"],
        "FF_LEGACY_RUN_ID": owned["name"],
        "FF_TRAIN_GIT_SHA": state.get("execution", state["bake"])["source_sha"],
        "FF_MODEL_S3_PREFIX": prefix,
        "FF_DATA_RELEASE": state["dataset_id"],
        "FF_DATASET_ID": state["dataset_id"],
        "FF_DATA_FORMAT": "data-release-v1",
    }

    class Queue:
        def submit_job(self, **request):
            request.update(
                jobQueue=owned["name"],
                jobName=f"{owned['name']}-{position}",
                retryStrategy={"attempts": 1},
                timeout={"attemptDurationSeconds": 900},
            )
            return aws["batch"].submit_job(**request)

    owned["jobs"][position] = {"job_name": f"{owned['name']}-{position}", "model_prefix": prefix}
    save(path, state)
    with environment(values):
        launch.register_submission_source(aws["s3"])
        _, job_id = launch.submit_job(position, seed=42, batch_client=Queue(), binding=binding)
    owned["jobs"][position]["job_id"] = job_id
    save(path, state)


def lifecycle(aws, owned, job):
    container = job.get("container", {})
    task_arn = container.get("taskArn")
    if not task_arn:
        return {}
    tasks = aws["ecs"].describe_tasks(cluster=owned["cluster"], tasks=[task_arn])["tasks"]
    if not tasks or not tasks[0].get("pullStoppedAt"):
        return {}
    task = tasks[0]
    host = aws["ecs"].describe_container_instances(
        cluster=owned["cluster"], containerInstances=[task["containerInstanceArn"]]
    )["containerInstances"][0]
    instance = aws["ec2"].describe_instances(InstanceIds=[host["ec2InstanceId"]])["Reservations"][
        0
    ]["Instances"][0]
    pull_start, pull_end = task["pullStartedAt"].timestamp(), task["pullStoppedAt"].timestamp()
    result = {
        "instance_id": instance["InstanceId"],
        "instance_type": instance["InstanceType"],
        "ami": instance["ImageId"],
        "pull_seconds": pull_end - pull_start,
        "queue_provision_seconds": pull_start - job["createdAt"] / 1000,
        "task_arn": task_arn,
        "pull_started_at": pull_start,
        "pull_stopped_at": pull_end,
    }
    if job.get("startedAt"):
        result["container_start_seconds"] = job["startedAt"] / 1000 - pull_end
    if job.get("stoppedAt") and job.get("startedAt"):
        result.update(
            total_seconds=(job["stoppedAt"] - job["createdAt"]) / 1000,
            execution_seconds=(job["stoppedAt"] - job["startedAt"]) / 1000,
        )
    return result


def wait_jobs(aws, state, path, arms, timeout):
    from src.artifacts.receipts import download_run_artifact

    deadline = time.monotonic() + timeout
    pending = [
        (owned, pos, row)
        for owned in arms
        for pos, row in owned["jobs"].items()
        if row.get("status") != "SUCCEEDED"
    ]
    while pending and time.monotonic() < deadline:
        jobs = {
            j["jobId"]: j
            for j in aws["batch"].describe_jobs(jobs=[row["job_id"] for _, _, row in pending])[
                "jobs"
            ]
        }
        remaining = []
        for owned, pos, row in pending:
            job = jobs[row["job_id"]]
            row["status"] = job["status"]
            if stream := job.get("container", {}).get("logStreamName"):
                row["log_stream"] = stream
            row["lifecycle"] = {**row.get("lifecycle", {}), **lifecycle(aws, owned, job)}
            if job.get("stoppedAt") and job.get("startedAt"):
                row["lifecycle"].update(
                    total_seconds=(job["stoppedAt"] - job["createdAt"]) / 1000,
                    execution_seconds=(job["stoppedAt"] - job["startedAt"]) / 1000,
                )
            if job["status"] == "FAILED":
                save(path, state)
                raise RuntimeError(
                    f"Canary {owned['name']}/{pos} failed: {job.get('statusReason', '')}"
                )
            if job["status"] == "SUCCEEDED":
                row["worker_fingerprint"] = _worker_fingerprint(job["container"], observed=True)
                if row["worker_fingerprint"] != state["worker_fingerprint"]:
                    save(path, state)
                    raise ValueError("Batch job ran with unexpected GPU worker settings")
                with tempfile.TemporaryDirectory(prefix="warm-ami-receipt-") as directory:
                    row["metrics"] = download_run_artifact(
                        aws["s3"],
                        state["bucket"],
                        row["model_prefix"],
                        state.get("execution", state["bake"])["source_sha"],
                        pos,
                        owned["name"],
                        Path(directory) / "model.tar.gz",
                        expected_dataset_id=state["dataset_id"],
                    )
            else:
                remaining.append((owned, pos, row))
        save(path, state)
        pending = remaining
        if pending:
            time.sleep(15)
    if pending:
        raise TimeoutError("Canary remained queued/running beyond its measurement budget")


def same_metrics(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same_metrics(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_metrics(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-5)
    return a == b


def metric_values(metrics):
    return {
        key: value
        for key, value in metrics.items()
        if key.endswith(("_metrics", "_ranking")) or key == "cohorts"
    }


def _finite_scores(scores, names):
    return isinstance(scores, dict) and all(
        type(scores.get(k)) in (int, float) and math.isfinite(scores[k]) for k in names
    )


def _valid_cohorts(position, cohorts):
    from src.evaluation import MODELS
    from src.shared.evaluation_cohorts import REFERENCE_VERSION, build_cohorts

    def digest(value):
        return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")

    if position not in POSITIONS or not isinstance(cohorts, dict):
        return False
    measured = False
    # The public contract supplies the required definitions, scoring basis
    # and position-specific raw heads, including for unavailable cohorts.
    for name, contract in build_cohorts(position, None).items():
        row = cohorts.get(name)
        if not isinstance(row, dict) or any(
            row.get(k) != contract[k] for k in ("definition", "actual_basis", "scoring_components")
        ):
            return False
        status, n, models = row.get("status"), row.get("n"), row.get("models")
        if status == "unavailable":
            reason = row.get("reason")
            if (
                name in {"all", "weekly_actual_top24", "seasonal_actual_top24"}
                or not isinstance(reason, str)
                or not reason.strip()
                or "n" not in row
                or n is not None
                or models != {}
            ):
                return False
            continue
        if type(n) is not int or n < 0 or not digest(row.get("cohort_hash")):
            return False
        unknown = row.get("unknown_membership", 0)
        if type(unknown) is not int or unknown < 0:
            return False
        if name == "weekly_reference_top24":
            missing = row.get("missing_reference_weeks")
            short = row.get("short_slates", [])
            if (
                type(missing) is not int
                or missing < 0
                or not isinstance(short, list)
                or any(
                    not isinstance(week, list)
                    or len(week) != 2
                    or not all(type(v) is int for v in week)
                    for week in short
                )
                or status != ("partial" if missing or short or unknown else "available")
                or not digest(row.get("reference_hash"))
                or row.get("reference_version") != REFERENCE_VERSION
                or type(row.get("reference_n")) is not int
                or row["reference_n"] < n
            ):
                return False
        elif status != ("partial" if unknown else "available"):
            return False
        # A known but empty subgroup has no predictions to grade. Keep the
        # nonempty all-games, seasonal leaders and weekly ranking controls.
        if n == 0:
            if (
                models != {}
                or row.get("n_weeks") != 0
                or name in {"all", "weekly_actual_top24", "seasonal_actual_top24"}
            ):
                return False
            continue
        if not isinstance(models, dict) or not MODELS.keys() <= models.keys():
            return False
        ranking = name == "weekly_actual_top24"
        fields = (
            ("hit_rate", "points_captured", "lineup_regret") if ranking else ("mae", "rmse", "bias")
        )
        for scores in models.values():
            if not _finite_scores(scores, fields):
                return False
            count = scores.get("n_weeks" if ranking else "n")
            if type(count) is not int or not 0 < count <= n:
                return False
            if ranking and not 0 <= scores["hit_rate"] <= 1:
                return False
            if not ranking and (count != n or min(scores["mae"], scores["rmse"]) < 0):
                return False
        measured = True
    return measured


def valid_metrics(metrics):
    from src.shared.registry import position_config

    if not _valid_cohorts(metrics.get("position"), metrics.get("cohorts")):
        return False
    if not {"ridge_metrics", "nn_metrics", "attn_nn_metrics", "lgbm_metrics"} <= metrics.keys():
        return False
    required = {"total", *position_config(metrics["position"]).targets}
    models = [value for key, value in metrics.items() if key.endswith("_metrics")]
    return all(
        isinstance(value, dict)
        and required <= value.keys()
        and all(
            _finite_scores(scores, ("mae", "rmse")) and min(scores["mae"], scores["rmse"]) >= 0
            for scores in value.values()
        )
        for value in models
    )


def _cold_start_times(row):
    """Only compare first jobs on fresh hosts. No inference from total time."""
    lifecycle_data = row.get("lifecycle", {})
    phases = row.get("metrics", {}).get("phase_seconds", {})
    times = {
        "pull": lifecycle_data.get("pull_seconds"),
        "total": lifecycle_data.get("total_seconds"),
        "execution": lifecycle_data.get("execution_seconds"),
        "pipeline": phases.get("run_pipeline") if isinstance(phases, dict) else None,
    }
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in times.values()):
        return None
    if not (0 < times["pipeline"] <= times["execution"] <= times["total"]):
        return None
    if times["pull"] > times["total"]:
        return None
    return times


def assess(state):
    errors, timings, seen_hosts = [], {}, set()
    # Legacy records only allowed the original baked image.
    execution = state.get("execution", state["bake"])
    for kind in TYPES:
        savings = {name: [] for name in ("pull", "total", "execution", "pipeline")}
        covered = set()
        for pair in range(3):
            trials = [
                r for r in state["resources"] if r["instance_type"] == kind and r["pair"] == pair
            ]
            arms = {r["arm"]: r for r in trials}
            if len(trials) != 2 or set(arms) != {"cold", "warm"}:
                errors.append(f"{kind}/{pair}: missing or duplicate paired trial")
                continue
            for arm, resource in arms.items():
                expected_ami = state["bake"]["candidate_ami" if arm == "warm" else "source_ami"]
                # Only RB is timed as a cold start. Every job still has to
                # establish which host, image source and release it measured.
                for pos, row in resource["jobs"].items():
                    timing = row.get("lifecycle", {})
                    metrics = row.get("metrics", {})
                    if (
                        row.get("status") != "SUCCEEDED"
                        or row.get("worker_fingerprint") != state.get("worker_fingerprint")
                        or timing.get("ami") != expected_ami
                        or timing.get("instance_type") != kind
                        or not timing.get("instance_id")
                        or metrics.get("gpu_name") != GPU_NAMES[kind]
                        or metrics.get("position") != pos
                        or not metrics.get("git_sha")
                        or metrics["git_sha"] != execution["source_sha"]
                        or not metrics.get("image_id")
                        or metrics["image_id"] != execution["image_uri"]
                        or not metrics.get("dataset_id")
                        or metrics["dataset_id"] != state["dataset_id"]
                    ):
                        errors.append(
                            f"{kind}/{pair}/{arm}/{pos}: missing or mismatched job evidence"
                        )
                host = resource["jobs"].get("RB", {}).get("lifecycle", {}).get("instance_id")
                if not host or host in seen_hosts:
                    errors.append(f"{kind}/{pair}/{arm}: cold host was absent or reused")
                seen_hosts.add(host)
            cold, warm = arms["cold"]["jobs"], arms["warm"]["jobs"]
            a, b = (_cold_start_times(rows.get("RB", {})) for rows in (cold, warm))
            if a is None or b is None:
                errors.append(f"{kind}/{pair}: incomplete or invalid RB timing evidence")
            else:
                for key in savings:
                    savings[key].append(a[key] - b[key])
            for pos in cold.keys() | warm.keys():
                a, b = cold.get(pos, {}).get("metrics", {}), warm.get(pos, {}).get("metrics", {})
                if (
                    not valid_metrics(a)
                    or not valid_metrics(b)
                    or not same_metrics(metric_values(a), metric_values(b))
                ):
                    errors.append(f"{kind}/{pair}/{pos}: metrics or cohort parity failed")
                else:
                    covered.add(pos)
        if covered != set(POSITIONS):
            errors.append(f"{kind}: incomplete six-position comparison")
        # A shorter image pull can hide slower execution from a cold snapshot.
        # Require the gains to survive each independent timing comparison.
        for key, deltas in savings.items():
            threshold = 60 if key == "pull" else 0
            if len(deltas) != 3 or statistics.median(deltas) < threshold:
                errors.append(
                    f"{kind}: median {key} saving below {threshold} seconds or fewer than three pairs"
                )
        timings[kind] = {f"paired_{key}_savings_seconds": deltas for key, deltas in savings.items()}
    return {"passed": not errors, "errors": errors, "timings": timings}


def cleanup(aws, state, path):
    failures = []
    for owned in state["resources"]:
        if owned.get("cleaned"):
            continue
        try:
            _cleanup_arm(aws, state, owned)
            owned["cleaned"] = True
            save(path, state, strict=False)
        except Exception as error:
            error.add_note(f"Warm AMI canary arm: {owned['name']}")
            failures.append(error)
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise ExceptionGroup("Multiple warm AMI canary arms failed cleanup", failures)


def _cleanup_arm(aws, state, owned):
    from botocore.exceptions import ClientError

    batch, ec2 = aws["batch"], aws["ec2"]
    name = owned["name"]
    ce = compute_environment(batch, name)
    queues = batch.describe_job_queues(jobQueues=[name])["jobQueues"]
    for resource in [ce, *queues]:
        if resource and resource.get("tags", {}).get("ff-warm-ami-run") != state["id"]:
            raise ValueError(f"Refusing to clean resources not owned by this canary: {name}")
    try:
        templates = ec2.describe_launch_templates(
            **(
                {"LaunchTemplateIds": [owned["launch_template"]]}
                if owned.get("launch_template")
                else {"Filters": [{"Name": "launch-template-name", "Values": [name]}]}
            )
        )["LaunchTemplates"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in {
            "InvalidLaunchTemplateId.NotFound",
            "InvalidLaunchTemplateId.NotFoundException",
        }:
            raise
        templates = []
    for launch in templates:
        tags = {tag["Key"]: tag["Value"] for tag in launch.get("Tags", [])}
        if tags.get("ff-warm-ami-run") != state["id"]:
            raise ValueError("Refusing to delete an unowned launch template")
    if queues:
        for row in owned["jobs"].values():
            if not row.get("job_id"):
                found = [
                    j
                    for page in batch.get_paginator("list_jobs").paginate(
                        jobQueue=name,
                        filters=[{"name": "JOB_NAME", "values": [row["job_name"]]}],
                    )
                    for j in page.get("jobSummaryList", [])
                    if j["jobName"] == row["job_name"]
                ]
                for job in found:
                    if job["status"] not in {"SUCCEEDED", "FAILED"}:
                        batch.terminate_job(jobId=job["jobId"], reason="Owned AMI canary cleanup")
            else:
                jobs = batch.describe_jobs(jobs=[row["job_id"]])["jobs"]
                if jobs and (
                    jobs[0]["jobQueue"] != queues[0]["jobQueueArn"]
                    or jobs[0]["jobName"] != row["job_name"]
                ):
                    raise ValueError("Refusing to terminate a job outside the owned canary")
                if jobs and jobs[0]["status"] not in {"SUCCEEDED", "FAILED"}:
                    batch.terminate_job(jobId=row["job_id"], reason="Owned AMI canary cleanup")
        if queues[0]["status"] != "DELETING":
            batch.update_job_queue(jobQueue=name, state="DISABLED")
            wait_until(
                lambda name=name: batch.describe_job_queues(jobQueues=[name])["jobQueues"],
                lambda q: (
                    not q
                    or (q[0]["state"] == "DISABLED" and q[0]["status"] in {"VALID", "INVALID"})
                ),
                300,
                name + " disable",
            )
            batch.delete_job_queue(jobQueue=name)
        wait_until(
            lambda name=name: batch.describe_job_queues(jobQueues=[name])["jobQueues"],
            lambda q: not q,
            600,
            name + " delete",
        )
    if ce:
        if ce["status"] != "DELETING":
            batch.update_compute_environment(computeEnvironment=name, state="DISABLED")
            wait_until(
                lambda name=name: compute_environment(batch, name),
                lambda c: (
                    not c or (c["state"] == "DISABLED" and c["status"] in {"VALID", "INVALID"})
                ),
                300,
                name + " disable",
                allow_invalid=True,
            )
            batch.delete_compute_environment(computeEnvironment=name)
        wait_until(
            lambda name=name: compute_environment(batch, name),
            lambda c: not c,
            600,
            name + " delete",
            allow_invalid=True,
        )
    for launch in templates:
        try:
            ec2.delete_launch_template(LaunchTemplateId=launch["LaunchTemplateId"])
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in {
                "InvalidLaunchTemplateId.NotFound",
                "InvalidLaunchTemplateId.NotFoundException",
            }:
                raise


def cleanup_run(aws, state, path):
    """Final cleanup, including an interrupted registration or failed fleet teardown."""
    try:
        cleanup(aws, state, path)
    finally:
        if state.get("job_definition") or state.get("registration_pending"):
            deregister_owned_definition(aws["batch"], state)
            state["definition_cleaned"] = True
            save(path, state, strict=False)


def deregister_owned_definition(batch, state):
    arn = state.get("job_definition")
    request = (
        {"jobDefinitions": [arn]} if arn else {"jobDefinitionName": state["id"], "status": "ACTIVE"}
    )
    definitions = batch.describe_job_definitions(**request)["jobDefinitions"]
    for row in definitions:
        if row["status"] != "ACTIVE":
            continue
        tags = row.get("tags", {})
        if (
            (arn and row["jobDefinitionArn"] != arn)
            or row["jobDefinitionName"] != state["id"]
            or tags.get("ff-warm-ami-run") != state["id"]
            or tags.get("ff-purpose") != "warm-ami-canary"
        ):
            raise ValueError("Refusing to deregister an unowned canary definition")
        batch.deregister_job_definition(jobDefinition=row["jobDefinitionArn"])


def smoke_assessment(state, instance_type):
    full = assess(state)
    errors = [
        error
        for error in full["errors"]
        if error.startswith((f"{instance_type}/0:", f"{instance_type}/0/"))
    ]
    rows = [r for r in state["resources"] if r["instance_type"] == instance_type and r["pair"] == 0]
    if len(rows) != 2:
        errors.append("Smoke requires exactly one cold/warm pair")
    return {"passed": not errors, "errors": errors, "timings": full["timings"][instance_type]}


def canary(
    aws,
    bake,
    path,
    bucket,
    dataset_id,
    timeout,
    smoke=False,
    smoke_instance=TYPES[0],
    *,
    template_revision=None,
    image_sha="",
):
    from src.data.release import producer_fingerprint, resolve_compatible_release, resolve_release
    from src.scripts.wait_data_release import producer_hashes_at_revision

    if path.exists():
        raise ValueError("Evidence path already exists; inspect/clean it before choosing a new run")
    validate_bake(bake, aws)
    execution = execution_image(bake, aws, image_sha or bake["source_sha"])
    baseline = compute_environment(aws["batch"], "ff-gpu-spot")
    if baseline["computeResources"]["type"] != "SPOT" or baseline["status"] != "VALID":
        raise ValueError("The live fleet must be a valid Spot environment")
    check_template_ami(baseline["computeResources"])
    _, template_data = template(aws["ec2"], baseline["computeResources"])
    expected = producer_hashes_at_revision(execution["source_sha"])
    selected, release = (
        resolve_release(aws["s3"], bucket, release_id=dataset_id)
        if dataset_id
        else resolve_compatible_release(aws["s3"], bucket, expected)
    )
    if (
        not expected
        or release.get("data_producer_sha256") != producer_fingerprint(expected)
        or any(release["producer"].get(name) != sha for name, sha in expected.items())
    ):
        raise ValueError("Canary data differs from the image's producer")
    state = {
        "version": 1,
        "id": "ff-ami-" + uuid.uuid4().hex[:12],
        "bake": bake,
        "execution": execution,
        "bucket": bucket,
        "dataset_id": selected,
        "baseline": baseline,
        "template_identity": template_identity(template_data),
        "resources": [],
        "smoke": smoke,
    }
    save(path, state)
    try:
        binding = job_definition(aws, execution, state, path, template_revision=template_revision)
        for kind in (smoke_instance,) if smoke else TYPES:
            for pair in range(1 if smoke else 3):
                arms = []
                for arm in ("cold", "warm"):
                    name = f"{state['id']}-{kind.split('.')[0]}-{pair}-{arm}"
                    owned = create_resources(aws, baseline, bake, name, kind, arm, state, path)
                    owned["pair"] = pair
                    arms.append(owned)
                for owned in arms:
                    submit(aws, state, path, owned, "RB", binding)
                wait_jobs(aws, state, path, arms, timeout)
                if not smoke:
                    for pos in [("QB", "WR"), ("TE", "K"), ("DST",)][pair]:
                        for owned in arms:
                            submit(aws, state, path, owned, pos, binding)
                    wait_jobs(aws, state, path, arms, timeout)
                cleanup(aws, state, path)
        state["assessment"] = assess(state)
        if smoke:
            state["smoke_assessment"] = smoke_assessment(state, smoke_instance)
        save(path, state)
        print(json.dumps(state["smoke_assessment" if smoke else "assessment"], indent=2))
    finally:
        cleanup_run(aws, state, path)
    passed = state["smoke_assessment"]["passed"] if smoke else state["assessment"]["passed"]
    return 0 if passed else 1


def _idle_template(aws, current):
    if current["computeResources"]["desiredvCpus"] != 0:
        raise RuntimeError("Wait for the GPU fleet to become idle before changing its AMI")
    if aws["ecs"].list_tasks(cluster=current["ecsClusterArn"], desiredStatus="RUNNING")["taskArns"]:
        raise RuntimeError(
            "GPU jobs are running; leave them undisturbed and retry after they finish"
        )
    check_template_ami(current["computeResources"])
    return template(aws["ec2"], current["computeResources"])


def _rollout_policy(environment):
    # The AWS Batch UpdatePolicy defaults are false and 30 minutes.
    policy = {"terminateJobsOnUpdate": False, "jobExecutionTimeoutMinutes": 30}
    policy.update(environment.get("updatePolicy", {}))
    if policy["terminateJobsOnUpdate"] is not False:
        raise ValueError("Refusing a GPU AMI rollout with terminateJobsOnUpdate enabled")
    return policy


def _check_fleet_resources(current, final, *, expected_policy=None):
    if _rollout_policy(final) != (expected_policy or _rollout_policy(current)):
        raise RuntimeError("Unexpected GPU fleet update policy change")
    for key in ("type", "minvCpus", "maxvCpus", "instanceTypes", "subnets", "securityGroupIds"):
        before, after = current["computeResources"][key], final["computeResources"][key]
        if key in {"instanceTypes", "subnets", "securityGroupIds"}:
            # A reordered AWS response must not strand a recovered fleet disabled.
            before, after = sorted(before), sorted(after)
        if before != after:
            raise RuntimeError(f"Unexpected GPU fleet capacity/network change: {key}")


def _recheck_idle_fleet(aws, original, previous, data):
    """Batch submissions can race the relatively slow preflight and receipt write."""
    live = compute_environment(aws["batch"], "ff-gpu-spot")
    if not live or any(
        live.get(k) != original.get(k)
        for k in ("status", "state", "computeEnvironmentArn", "ecsClusterArn")
    ):
        raise RuntimeError("GPU fleet changed during preflight")
    _check_fleet_resources(original, live)
    if live["computeResources"].get("launchTemplate") != original["computeResources"].get(
        "launchTemplate"
    ) or _idle_template(aws, live) != (previous, data):
        raise RuntimeError("GPU launch template changed during preflight")


def _verify_invalid_recovery(current, evidence, data):
    original = evidence.get("previous_environment", {})
    if (
        original.get("status") != "VALID"
        or original.get("state") not in {"ENABLED", "DISABLED"}
        or not current.get("computeEnvironmentArn")
        or original.get("computeEnvironmentArn") != current["computeEnvironmentArn"]
        or original.get("ecsClusterArn") != current["ecsClusterArn"]
        or not evidence.get("candidate_ami")
        or data.get("ImageId") != evidence["candidate_ami"]
        or not evidence["selected_template"].get("version", "").isdigit()
        or current["computeResources"].get("launchTemplate", {}).get("version")
        != evidence["selected_template"]["version"]
    ):
        raise ValueError("Cannot match invalid GPU fleet to the original activation receipt")


def activate(aws, evidence, output, rollback=False):
    batch, ec2 = aws["batch"], aws["ec2"]
    current = compute_environment(batch, "ff-gpu-spot")
    recovering = rollback and current["status"] == "INVALID"
    if current["status"] != "VALID" and not recovering:
        raise RuntimeError("Wait for the GPU fleet to become valid before changing its AMI")
    policy = _rollout_policy(current)
    previous, data = _idle_template(aws, current)
    if rollback:
        if evidence.get("rollback") is not False:
            raise ValueError("Rollback requires the original activation receipt")
        if previous != evidence["selected_template"]:
            raise ValueError(
                "The active template changed since activation; inspect before rollback"
            )
        target = evidence["previous_template"]
        policy = _rollout_policy(evidence.get("previous_environment", current))
        if recovering:
            _verify_invalid_recovery(current, evidence, data)
    else:
        live_types = current["computeResources"].get("instanceTypes")
        if not live_types or not set(live_types).issubset(TYPES):
            raise ValueError("GPU fleet includes instance types without paired canary evidence")
        if evidence.get("smoke") or not assess(evidence)["passed"]:
            raise ValueError("Full paired canary gates have not passed")
        validate_bake(evidence["bake"], aws)
        if "execution" in evidence:
            execution = evidence["execution"]
            if execution_image(evidence["bake"], aws, execution["source_sha"]) != execution:
                raise ValueError("GPU executable differs from the measured canary")
        current_gpu = freshness(evidence["bake"], aws["ecr"], ssm=aws["ssm"])
        if not current_gpu["fresh"]:
            raise ValueError("Base AMI or training dependencies changed; rebuild and canary first")
        _verify_worker_settings(aws, evidence, current_gpu["current_image"])
        if template_identity(data) != evidence.get("template_identity"):
            raise ValueError("Launch-template settings differ from the measured canary")
        changes = {"ImageId": evidence["bake"]["candidate_ami"]}
        # A new launch template version does not inherit explicit snapshot
        # IDs from the source. Reproduce every measured mapping verbatim.
        if "BlockDeviceMappings" in data:
            changes["BlockDeviceMappings"] = copy.deepcopy(data["BlockDeviceMappings"])
        expected_template = evidence["template_identity"]
        # Adding a version to a live $Latest template would change its
        # resolved target before the receipt is saved or Batch is updated.
        live_version = current["computeResources"].get("launchTemplate", {}).get("version")
        if previous and live_version != "$Latest":
            row = ec2.create_launch_template_version(
                LaunchTemplateId=previous["launchTemplateId"],
                SourceVersion=previous["version"],
                LaunchTemplateData=changes,
            )["LaunchTemplateVersion"]
            target = {
                "launchTemplateId": row["LaunchTemplateId"],
                "version": str(row["VersionNumber"]),
            }
        else:
            row = ec2.create_launch_template(
                LaunchTemplateName="ff-warm-" + uuid.uuid4().hex[:12],
                LaunchTemplateData={**data, **changes},
            )["LaunchTemplate"]
            target = {
                "launchTemplateId": row["LaunchTemplateId"],
                "version": str(row["LatestVersionNumber"]),
            }
    receipt = {
        "previous_environment": current,
        "previous_template": previous,
        "selected_template": target,
        "candidate_ami": evidence.get("candidate_ami")
        if rollback
        else evidence["bake"]["candidate_ami"],
        "rollback": rollback,
    }
    save(output, receipt)
    if not rollback:
        resolved, created = template(ec2, {"launchTemplate": target})
        if (
            resolved != target
            or created.get("ImageId") != receipt["candidate_ami"]
            or template_identity(created) != expected_template
        ):
            raise RuntimeError("Created launch template differs from the measured AMI and settings")
    _recheck_idle_fleet(aws, current, previous, data)
    if recovering and current["state"] != "DISABLED":
        batch.update_compute_environment(computeEnvironment="ff-gpu-spot", state="DISABLED")
        disabled = wait_until(
            lambda: compute_environment(batch, "ff-gpu-spot"),
            lambda c: c["state"] == "DISABLED" and c["status"] in {"VALID", "INVALID"},
            300,
            "GPU AMI recovery disable",
            allow_invalid=True,
        )
        _check_fleet_resources(current, disabled)
        if _idle_template(aws, disabled) != (previous, data):
            raise RuntimeError("GPU launch template changed during recovery")
        _verify_invalid_recovery(disabled, evidence, data)
    batch.update_compute_environment(
        computeEnvironment="ff-gpu-spot",
        computeResources={
            "launchTemplate": target or {"launchTemplateId": ""},
            "updateToLatestImageVersion": True,
        },
        updatePolicy=policy,
    )

    def selected(c):
        resources = c["computeResources"]
        live = resources.get("launchTemplate", {})
        if target and live.get("version") != target["version"]:
            return False
        return template(ec2, resources)[0] == target

    final = wait_until(
        lambda: compute_environment(batch, "ff-gpu-spot"),
        lambda c: (
            c["status"] == "VALID" and (not recovering or c["state"] == "DISABLED") and selected(c)
        ),
        1800,
        "GPU AMI rollout",
        allow_invalid=recovering,
    )
    _check_fleet_resources(current, final, expected_policy=policy)
    check_template_ami(final["computeResources"])
    if not selected(final):
        raise RuntimeError("Batch did not select the pinned launch-template version")
    if recovering:
        if final.get("computeEnvironmentArn") != current["computeEnvironmentArn"]:
            raise RuntimeError("GPU fleet changed during recovery")
        if evidence["previous_environment"]["state"] == "ENABLED":
            batch.update_compute_environment(computeEnvironment="ff-gpu-spot", state="ENABLED")
            enabled = wait_until(
                lambda: compute_environment(batch, "ff-gpu-spot"),
                lambda c: c["status"] == "VALID" and c["state"] == "ENABLED" and selected(c),
                300,
                "GPU AMI recovery enable",
            )
            _check_fleet_resources(current, enabled, expected_policy=policy)
    if not rollback:
        _, installed = template(ec2, final["computeResources"])
        if (
            installed.get("ImageId") != evidence["bake"]["candidate_ami"]
            or template_identity(installed) != expected_template
        ):
            raise RuntimeError("Activated template does not match the measured AMI and settings")
    receipt["verified"] = True
    save(output, receipt)


def main(argv=None):
    global _UPLOAD_STATE
    _UPLOAD_STATE = None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("check", "canary", "assess", "activate", "rollback", "cleanup")
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--bucket", default=os.getenv("S3_BUCKET", ""))
    parser.add_argument("--data-release", default="")
    parser.add_argument("--image-sha", default="")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-instance", choices=TYPES, default=TYPES[0])
    parser.add_argument(
        "--template-revision",
        type=int,
        help="For a branch canary only, copy worker settings from this ff-training-job revision",
    )
    parser.add_argument(
        "--checkpoint-prefix",
        help="Optional experiments/warm-ami/ S3 prefix for controller recovery",
    )
    args = parser.parse_args(argv)
    if args.template_revision is not None and (
        args.action != "canary" or args.template_revision < 1
    ):
        parser.error("--template-revision requires canary and a positive revision")
    value = json.loads(args.input.read_text())
    if args.action == "assess":
        print(json.dumps(assess(value), indent=2))
        return 0 if assess(value)["passed"] else 1
    if args.action in {"canary", "activate", "rollback"} and (
        args.output is None or args.output.exists()
    ):
        parser.error("Choose a new --output path to preserve existing evidence")
    if args.timeout < 60:
        parser.error("--timeout must be at least 60 seconds")
    if (args.action == "canary" or args.checkpoint_prefix) and not args.bucket.strip():
        parser.error("Set --bucket or S3_BUCKET for canaries and recovery checkpoints")
    aws = clients(args.region)
    if args.checkpoint_prefix:
        if not args.checkpoint_prefix.startswith(
            "experiments/warm-ami/"
        ) or ".." in args.checkpoint_prefix.split("/"):
            parser.error("Controller checkpoints must use an experiments/warm-ami/ prefix")

        def upload(name, body):
            aws["s3"].put_object(
                Bucket=args.bucket,
                Key=f"{args.checkpoint_prefix.rstrip('/')}/{name}",
                Body=body,
                ContentType="application/json",
            )

        _UPLOAD_STATE = upload
    if args.action == "check":
        validate_bake(value, aws)
        result = freshness(value, aws["ecr"], args.image_sha, ssm=aws["ssm"])
        print(json.dumps(result, indent=2))
        return 0 if result["fresh"] else 1
    if args.action == "canary":
        return canary(
            aws,
            value,
            args.output,
            args.bucket,
            args.data_release,
            args.timeout,
            args.smoke,
            args.smoke_instance,
            template_revision=args.template_revision,
            image_sha=args.image_sha,
        )
    if args.action == "cleanup":
        cleanup_run(aws, value, args.input)
    else:
        activate(aws, value, args.output, rollback=args.action == "rollback")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
