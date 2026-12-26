"""Launch parallel AWS Batch training jobs for all positions.

Usage:
    python src/batch/launch.py                         # all positions
    python src/batch/launch.py --positions RB WR       # subset
    python src/batch/launch.py --wait false            # fire and forget
    python src/batch/launch.py --dry-run               # print plan, touch nothing
    python src/batch/launch.py --wait-timeout 1800     # override 3h default
    python src/batch/launch.py --skip-upload           # assume S3 current (CI)

Publishing requires FF_BUILD_PLAN_ID or an explicit FF_LEGACY_RUN_ID, together
with FF_TRAIN_GIT_SHA (the actual image's full 40-character source SHA). Register
the source with src.scripts.register_training_source before launching legacy jobs.

Config (other environment variables are optional):
    FF_S3_BUCKET        (or S3_BUCKET, required for remote operations)
    FF_JOB_QUEUE        (default: ff-training-queue)
    FF_JOB_QUEUE_CPU    (optional)                          CPU split queue
    FF_JOB_DEFINITION   (default: ff-training-job)          GPU job definition
    FF_JOB_DEFINITION_CPU  (optional)                       CPU split job definition
    FF_JOB_DEFINITION_REVISION       (optional)             GPU job-def revision pin
    FF_JOB_DEFINITION_CPU_REVISION   (optional)             CPU job-def revision pin
    FF_WAIT_TIMEOUT     (default: 10800, i.e. 3h)
    FF_BATCH_LIFECYCLE_FILE  (optional)   write per-job orchestration-vs-run
                                          timing ledger JSON to this path
    FF_BATCH_COMPACT_MERGE=1  test 2 vCPU / 3584 MiB on merge jobs only
    FF_BATCH_SHARED_PREPARED=1  opt into reuse across pinned split branches
    FF_FEATURE_CACHE_DISABLE / FF_FEATHER_CACHE_DISABLE  override worker defaults
"""

import argparse
import json
import os
import re
import sys
import tempfile
import time
import urllib.parse
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3

from src.batch import run_history
from src.batch.job_definition import RETRY_STRATEGY, cpu_branch_environment
from src.shared.registry import ALL_POSITIONS, CPU_ONLY_POSITIONS

# --- Configuration (env-var overridable) ---------------------------------
JOB_QUEUE = os.environ.get("FF_JOB_QUEUE", "ff-training-queue")
JOB_QUEUE_CPU = os.environ.get("FF_JOB_QUEUE_CPU", "") or None
JOB_DEFINITION = os.environ.get("FF_JOB_DEFINITION", "ff-training-job")
# CPU job definition used by split cpu/merge branches. Legacy full-mode K/DST
# routing still honors it when explicitly set, but production leaves it unset
# unless --split is active so the full path remains GPU-backed.
JOB_DEFINITION_CPU = os.environ.get("FF_JOB_DEFINITION_CPU", "") or None
JOB_DEFINITION_CPU_REVISION = os.environ.get("FF_JOB_DEFINITION_CPU_REVISION", "") or None
# Pin job submissions to a specific job-definition revision. batch-image.yml
# registers a new revision each time it pushes an image and stashes the
# revision number at s3://$S3_BUCKET/job-def-revisions/{sha}.txt;
# train-batch.yml resolves that file and exports the value here. Without this
# pinning, AWS Batch resolves bare job-definition names to the latest active
# revision at submission time, so two concurrent train-batch runs (image A
# and image B, both registered in the same window) end up submitting jobs
# against the same revision — the latest one — which means a workflow run
# triggered by image A can silently train image B's code.
JOB_DEFINITION_REVISION = os.environ.get("FF_JOB_DEFINITION_REVISION", "") or None
# Optional breadcrumb file recording the submitted Batch job ids. Set by
# train-batch.yml so its post-timeout recovery step can re-check the SAME jobs
# via `aws batch describe-jobs` after wait_for_jobs gives up — on 2026-06-08
# (run 27161472255) Spot capacity starvation held all six jobs RUNNABLE past
# the 3h wait; they SUCCEEDED 0.5-3.5 min after the workflow stopped looking,
# and the benchmark-history append was silently skipped. Unset (the default,
# workstation runs) writes nothing.
JOB_IDS_FILE = os.environ.get("FF_BATCH_JOB_IDS_FILE", "") or None
AWS_REGION = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
BATCH_LOG_GROUP = "/aws/batch/job"

POLL_INTERVAL_SECONDS = 10
# Hard cap so a stuck RUNNABLE job (Spot capacity, bad IAM, etc.) can't pin
# this script forever. ~3h is generous for a 6-position GPU sweep.
WAIT_TIMEOUT_SECONDS = int(os.environ.get("FF_WAIT_TIMEOUT", 3 * 60 * 60))
TERMINAL_STATES = {"SUCCEEDED", "FAILED"}


def launch_bucket(*, required: bool = True) -> str:
    """Resolve the operator override or the S3_BUCKET supplied by CI."""
    bucket = os.environ.get("FF_S3_BUCKET", "").strip() or os.environ.get("S3_BUCKET", "").strip()
    if not bucket and required:
        raise RuntimeError("Set FF_S3_BUCKET or S3_BUCKET before accessing AWS")
    return bucket or "<unset>"


def _job_label(key) -> str:
    if isinstance(key, tuple):
        return "/".join(str(part) for part in key)
    return str(key)


def _console_encode(s: str) -> str:
    # AWS console fragment path components are double-URL-encoded: `/` ->
    # `%2F` -> `$252F` (the `$` is how the console escapes `%`). Percent-
    # encode once, then replace each literal `%` with `$25`; replacing with
    # a bare `$` yields `$2F`, which the console fails to parse.
    return urllib.parse.quote(s, safe="").replace("%", "$25")


def _cloudwatch_url(log_stream_name: str) -> str:
    """Build a console URL that opens the CloudWatch stream for a failed job."""
    group = _console_encode(BATCH_LOG_GROUP)
    stream = _console_encode(log_stream_name)
    return (
        f"https://{AWS_REGION}.console.aws.amazon.com/cloudwatch/home"
        f"?region={AWS_REGION}#logsV2:log-groups/log-group/{group}/log-events/{stream}"
    )


def upload_data(s3_bucket, s3_client=None):
    """Publish sealed raw dependencies and splits as one verified release.

    Existing unversioned S3 objects are retained for explicitly selected legacy
    readers; new data never updates those independently mutable objects.
    """
    from src.data.release import publish_release

    s3 = s3_client or boto3.client("s3", region_name=AWS_REGION)
    release_id = publish_release(s3, s3_bucket)
    from src.orchestration.datasets import bind_data_release

    return bind_data_release(release_id)


def pin_data_release(s3_client=None, *, prefix="data", source_ref=None):
    """Pin this checkout's recipe, or honor an explicitly selected remote image pin."""
    from src.data.release import (
        DataReleaseError,
        data_producer_hashes,
        resolve_compatible_release,
        resolve_release,
    )

    selected = os.environ.get("FF_DATA_RELEASE")
    dataset = os.environ.get("FF_DATASET_ID")
    if dataset and selected != dataset:
        raise RuntimeError("FF_DATA_RELEASE and FF_DATASET_ID disagree")
    if selected == "legacy":
        print("WARNING: explicit legacy data selected; raw/split generation is unverified")
        from src.orchestration.datasets import bind_data_release

        return bind_data_release("legacy")
    bucket = launch_bucket()
    s3 = s3_client or boto3.client("s3", region_name=AWS_REGION)
    if source_ref:
        from src.scripts.wait_data_release import producer_hashes_at_revision

        expected = producer_hashes_at_revision(source_ref)
    else:
        expected = data_producer_hashes(Path(__file__).resolve().parents[2])
    if selected:
        # CI may launch image A while its bookkeeping checkout has advanced to B.
        release_id, manifest = resolve_release(s3, bucket, prefix=prefix, release_id=selected)
        if source_ref and any(
            manifest.get("producer", {}).get(name) != digest for name, digest in expected.items()
        ):
            raise DataReleaseError(
                f"Pinned data release is incompatible with selected image {source_ref}"
            )
    else:
        release_id, _ = resolve_compatible_release(s3, bucket, expected, prefix=prefix)
    from src.orchestration.datasets import bind_data_release

    return bind_data_release(release_id)


def resolve_launch_binding(batch, s3, positions, *, split=False, gpu_only=False):
    """Snapshot all selected job revisions and require one actual source image."""
    from src.scripts.resolve_training_image import resolve_batch

    bucket = launch_bucket()
    batch = batch or boto3.client("batch", region_name=AWS_REGION)
    s3 = s3 or boto3.client("s3", region_name=AWS_REGION)

    cpu_routed = bool(JOB_DEFINITION_CPU and JOB_QUEUE_CPU) and not gpu_only
    use_cpu = split or (cpu_routed and any(pos in CPU_ONLY_POSITIONS for pos in positions))
    only_cpu = not split and cpu_routed and all(pos in CPU_ONLY_POSITIONS for pos in positions)
    selected = resolve_batch(
        batch,
        s3,
        bucket,
        sha=os.environ.get("FF_TRAIN_GIT_SHA", ""),
        split=use_cpu and not only_cpu,
        name=JOB_DEFINITION_CPU if only_cpu else JOB_DEFINITION,
        cpu_name=JOB_DEFINITION_CPU or "ff-training-cpu-job",
        revision=(JOB_DEFINITION_CPU_REVISION if only_cpu else JOB_DEFINITION_REVISION) or "",
        cpu_revision=JOB_DEFINITION_CPU_REVISION or "",
        primary_cpu=only_cpu,
        include_definition=True,
    )
    return {
        "image_sha": selected["image_sha"],
        "gpu_image": selected["image"] if not only_cpu else "",
        "cpu_image": selected["image"] if only_cpu else selected.get("cpu_image", ""),
        "gpu_definition": selected["job_definition"] if not only_cpu else "",
        "cpu_definition": (
            selected["job_definition"]
            if only_cpu
            else selected["cpu_job_definition"]
            if use_cpu
            else ""
        ),
    }


def validate_local_publish(source_ref):
    """Reject local recipe B before any publication for remotely selected image A."""
    from src.data.release import DataReleaseError, data_producer_hashes
    from src.scripts.wait_data_release import producer_hashes_at_revision

    expected = producer_hashes_at_revision(source_ref)
    if data_producer_hashes(Path.cwd()) != expected:
        raise DataReleaseError(
            f"Local data producer differs from selected image {source_ref}; "
            "rebuild using that source revision or use --skip-upload to select its published release"
        )


def _release_variables():
    from src.orchestration.datasets import bind_data_release

    selected = os.environ.get("FF_DATA_RELEASE")
    if not selected:
        return {}
    bind_data_release(selected)
    variables = {"FF_DATA_RELEASE": selected}
    if selected != "legacy":
        variables.update(FF_DATASET_ID=selected, FF_DATA_FORMAT=os.environ["FF_DATA_FORMAT"])
    return variables


def data_release_environment() -> list[dict[str, str]]:
    """Forward the same canonical release to tuning and A/B workers."""
    return [{"name": k, "value": v} for k, v in _release_variables().items()]


def _use_cpu(position: str, branch: str) -> bool:
    """Split CPU/merge always use CPU. Full jobs need a complete CPU queue/definition pair."""
    return branch in {"cpu", "merge"} or (
        branch == "full"
        and position in CPU_ONLY_POSITIONS
        and bool(JOB_DEFINITION_CPU and JOB_QUEUE_CPU)
    )


def _job_definition_for(position: str, branch: str = "full") -> str:
    if _use_cpu(position, branch):
        if not JOB_DEFINITION_CPU:
            raise RuntimeError("FF_JOB_DEFINITION_CPU is required for split CPU/merge jobs")
        name, revision = JOB_DEFINITION_CPU, JOB_DEFINITION_CPU_REVISION
    else:
        name, revision = JOB_DEFINITION, JOB_DEFINITION_REVISION
    return f"{name}:{revision}" if revision else name


def _job_queue_for(position: str, branch: str = "full") -> str:
    if not _use_cpu(position, branch):
        return JOB_QUEUE
    if not JOB_QUEUE_CPU:
        raise RuntimeError("FF_JOB_QUEUE_CPU is required for split CPU/merge jobs")
    return JOB_QUEUE_CPU


def require_training_identity(*, allow_unresolved_source=False):
    """Reject anonymous publication before uploads/submissions can have effects."""
    plan_id = os.environ.get("FF_BUILD_PLAN_ID")
    run_id = os.environ.get("FF_LEGACY_RUN_ID")
    source_sha = os.environ.get("FF_TRAIN_GIT_SHA", "")
    if plan_id and run_id:
        raise RuntimeError("Select FF_BUILD_PLAN_ID or FF_LEGACY_RUN_ID, not both")
    if os.environ.get("FF_REQUIRE_BUILD_PLAN") == "1" and not plan_id:
        raise RuntimeError("FF_BUILD_PLAN_ID is required before Batch submission")
    if plan_id and not re.fullmatch(r"[0-9a-f]{40}", source_sha):
        raise RuntimeError("Build-plan training requires its full FF_TRAIN_GIT_SHA source identity")
    if not plan_id:
        if (
            not run_id
            or not run_id.strip()
            or (
                not re.fullmatch(r"[0-9a-f]{40}", source_sha)
                and not (allow_unresolved_source and not source_sha)
            )
        ):
            raise RuntimeError(
                "Training requires FF_BUILD_PLAN_ID or explicit FF_LEGACY_RUN_ID "
                "and FF_TRAIN_GIT_SHA (full 40-character image source SHA)"
            )
        if (
            os.environ.get("FF_DATASET_ID")
            and os.environ.get("FF_DATA_RELEASE") != os.environ["FF_DATASET_ID"]
        ):
            raise RuntimeError("FF_DATA_RELEASE and FF_DATASET_ID disagree")
    return plan_id, run_id, source_sha


def validate_submission_source(positions, *, split=False, binding=None, branch=None):
    """Require an identified request and pinned executable before allocating jobs."""
    plan_id, _, source_sha = require_training_identity()
    if plan_id:
        # The immutable plan supplies and authenticates exact job definitions
        # during submission, rather than consulting mutable launcher defaults.
        return
    if binding is not None and binding["image_sha"] != source_sha:
        raise RuntimeError("Selected Batch image differs from the declared source SHA")
    branches = (branch,) if branch is not None else ("nn", "cpu", "merge") if split else ("full",)
    for position in positions:
        for branch in branches:
            definition = (
                binding["cpu_definition" if _use_cpu(position, branch) else "gpu_definition"]
                if binding
                else _job_definition_for(position, branch=branch)
            )
            if not definition.rsplit(":", 1)[-1].isdigit():
                raise RuntimeError(
                    "Training requires an immutable Batch job-definition revision. "
                    "Set FF_JOB_DEFINITION_REVISION (and FF_JOB_DEFINITION_CPU_REVISION "
                    "for CPU/split jobs) from job-def-revisions/{FF_TRAIN_GIT_SHA}.txt "
                    "before launching; bare latest job-definition names are not safe."
                )


def register_submission_source(s3_client):
    """Register the selected executable's full ancestry before legacy jobs start."""
    plan_id, _, source_sha = require_training_identity()
    if not plan_id:
        from src.artifacts.source import register_source

        register_source(
            s3_client,
            launch_bucket(),
            os.environ.get("FF_MODEL_S3_PREFIX", "models").strip("/"),
            source_sha,
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
        )


def prepare_submission(
    positions,
    s3_client,
    batch_client,
    *,
    split=False,
    skip_upload=True,
    expected_source=None,
):
    """Bind actual image and one data release before registration/submission."""
    plan_id, _, _ = require_training_identity(allow_unresolved_source=True)
    if plan_id:
        from src.orchestration.build_plan import load_plan, verify_plan_data_environment

        plan = load_plan(s3_client, launch_bucket(), plan_id)
        verify_plan_data_environment(plan)
        return plan
    binding = resolve_launch_binding(batch_client, s3_client, positions, split=split)
    if expected_source and binding["image_sha"] != expected_source:
        raise RuntimeError("Requested history SHA differs from the selected image")
    os.environ["FF_TRAIN_GIT_SHA"] = binding["image_sha"]
    validate_submission_source(positions, split=split, binding=binding)
    if not skip_upload:
        if os.environ.get("FF_DATA_RELEASE"):
            raise RuntimeError("An explicit release is already pinned; use --skip-upload")
        validate_local_publish(binding["image_sha"])
        upload_data(launch_bucket(), s3_client=s3_client)
    pin_data_release(s3_client, source_ref=binding["image_sha"])
    return binding


def _worker_options(branch, *, pinned_split):
    """Keep tuning, legacy publication and unrelated job shapes independent."""
    flags = {}
    resources = {}
    if branch != "merge":
        for name in ("FF_FEATURE_CACHE_DISABLE", "FF_FEATHER_CACHE_DISABLE"):
            value = os.environ.get(name)
            if value in {"0", "1"}:
                flags[name] = value
    if pinned_split and branch in {"nn", "cpu"}:
        # An unset switch must also disable stale job-definition overrides.
        flags["FF_BATCH_SHARED_PREPARED"] = (
            "1" if os.getenv("FF_BATCH_SHARED_PREPARED") == "1" else "0"
        )
    if branch == "merge" and os.getenv("FF_BATCH_COMPACT_MERGE") == "1":
        # Two concurrent merges can fit on one four-core, 8 GiB CPU host.
        # Retain room for the ECS agent and the model-load/predict smoke test.
        resources["resourceRequirements"] = [
            {"type": "VCPU", "value": "2"},
            {"type": "MEMORY", "value": "3584"},
        ]
        flags.update(FF_CPU_BRANCH_CORES="2", LOKY_MAX_CPU_COUNT="2")
    return flags, resources


def submit_job(
    position,
    seed=42,
    batch_client=None,
    *,
    branch: str = "full",
    split_run_id: str | None = None,
    depends_on: list[dict] | None = None,
    history_run_id: str | None = None,
    binding: dict | None = None,
):
    """Submit a single Batch job. Returns (position-or-branch-key, job_id)."""
    plan_id, run_id, source_sha = require_training_identity()
    bucket = launch_bucket()
    batch = batch_client or boto3.client("batch", region_name=AWS_REGION)
    job_queue = _job_queue_for(position, branch=branch)
    environment = {
        "S3_BUCKET": bucket,
        "S3_DATA_PREFIX": "data",
        "LOG_EVERY": "1",
        "FF_TRAIN_GIT_SHA": source_sha,
        "FF_BENCHMARK_RUN_ID": history_run_id,
        "FF_CUDA_GRAPH": os.environ.get("FF_CUDA_GRAPH"),
        "FF_CUDA_GRAPH_FULL": os.environ.get("FF_CUDA_GRAPH_FULL"),
        "FF_MODEL_S3_PREFIX": os.environ.get("FF_MODEL_S3_PREFIX", "").strip(),
    }
    role = "cpu" if _use_cpu(position, branch) else "gpu"
    if plan_id:
        from src.artifacts.storage import content_id
        from src.orchestration.build_plan import (
            load_plan,
            plan_data_format,
            verify_plan_data_environment,
        )
        from src.orchestration.datasets import DATA_RELEASE_FORMAT

        # The CLI loads one immutable plan before it starts the submission pool.
        plan = binding if binding is not None else load_plan(boto3.client("s3"), bucket, plan_id)
        verify_plan_data_environment(plan)
        if (
            content_id(plan) != plan_id
            or plan["git_sha"] != source_sha
            or seed != plan["seed"]
            or position not in plan["positions"]
        ):
            raise RuntimeError("Submission code, seed or position does not match build plan")
        definition = plan["job_definitions"][role]
        job_definition = definition["arn"]
        environment.update(
            FF_BUILD_PLAN_ID=plan_id,
            FF_DATASET_ID=plan["dataset_id"],
            FF_TRAIN_IMAGE_ID=definition["image"],
            FF_REQUIRE_BUILD_PLAN="1",
        )
        if plan_data_format(plan) == DATA_RELEASE_FORMAT:
            environment.update(_release_variables())
    else:
        binding = binding or resolve_launch_binding(
            batch, boto3.client("s3"), [position], split=branch != "full"
        )
        validate_submission_source([position], binding=binding, branch=branch)
        if not os.environ.get("FF_DATA_RELEASE"):
            raise RuntimeError("Select a compatible FF_DATA_RELEASE before submitting training")
        job_definition = binding[role + "_definition"]
        image_id = binding.get(role + "_image")
        declared_image = os.environ.get("FF_TRAIN_IMAGE_ID")
        if declared_image and declared_image != image_id:
            raise RuntimeError("Declared training image differs from the selected Batch revision")
        environment.update(
            _release_variables(), FF_TRAIN_IMAGE_ID=image_id, FF_LEGACY_RUN_ID=run_id
        )

    command = ["--position", position, "--seed", str(seed)]
    key = position
    if branch != "full":
        if not split_run_id:
            raise RuntimeError("split_run_id is required for split branch jobs")
        environment["FF_SPLIT_RUN_ID"] = split_run_id
        command.extend(["--branch", branch, "--split-run-id", split_run_id])
        key = (position, branch)
    if branch == "cpu":
        environment.update(cpu_branch_environment(4))
    flags, resources = _worker_options(
        branch, pinned_split=bool(plan_id and os.environ.get("FF_DATA_FORMAT") == "data-release-v1")
    )
    environment.update(flags)

    label = _job_label(key)
    submit_kwargs = dict(
        jobName=f"ff-{label.lower().replace('/', '-')}-{int(time.time())}-{uuid.uuid4().hex[:6]}",
        jobQueue=job_queue,
        jobDefinition=job_definition,
        retryStrategy=RETRY_STRATEGY,
        containerOverrides={
            "command": command,
            "environment": [{"name": k, "value": v} for k, v in environment.items() if v],
            **resources,
        },
    )
    if depends_on:
        submit_kwargs["dependsOn"] = depends_on
    job_id = batch.submit_job(**submit_kwargs)["jobId"]
    print(f"[{label}] Submitted job {job_id} (queue: {job_queue}, definition: {job_definition})")
    return key, job_id


def _submit_split_for_position(
    position: str,
    seed: int,
    split_run_id: str,
    batch_client=None,
    *,
    history_run_id=None,
    binding=None,
):
    """Submit NN, CPU, and merge jobs for one split position."""
    jobs = dict(
        submit_job(
            position,
            seed,
            batch_client,
            branch=branch,
            split_run_id=split_run_id,
            binding=binding,
        )
        for branch in ("nn", "cpu")
    )
    key, job_id = submit_job(
        position,
        seed,
        batch_client,
        branch="merge",
        split_run_id=split_run_id,
        binding=binding,
        history_run_id=history_run_id,
        depends_on=[{"jobId": value} for value in jobs.values()],
    )
    jobs[key] = job_id
    return jobs


def submit_positions(positions, submit, *args, **kwargs):
    """Submit one job or one split graph per position, retaining all submit failures."""
    job_ids, failures = {}, []
    with ThreadPoolExecutor(max_workers=len(positions)) as pool:
        futures = {pool.submit(submit, pos, *args, **kwargs): pos for pos in positions}
        for future in as_completed(futures):
            try:
                result = future.result()
                if isinstance(result, dict):
                    job_ids.update(result)
                else:
                    key, job_id = result
                    job_ids[key] = job_id
            except Exception as error:
                pos = futures[future]
                print(f"[{pos}] FAILED to submit: {error}")
                failures.append(pos)
    return job_ids, failures


def register_history(s3, positions, *, run_id, pr_number, seed, note="AWS Batch training run"):
    """Snapshot the resolved training identity before workers can finish."""
    return run_history.create_run(
        s3,
        launch_bucket(),
        positions,
        run_id=run_id,
        git_sha=os.environ["FF_TRAIN_GIT_SHA"],
        pr_number=pr_number,
        seed=seed,
        note=note,
        build_plan_id=os.environ.get("FF_BUILD_PLAN_ID"),
        dataset_id=os.environ.get("FF_DATASET_ID"),
        legacy_run_id=os.environ.get("FF_LEGACY_RUN_ID"),
        data_release=os.environ.get("FF_DATA_RELEASE"),
    )


def _job_lifecycle(label, status, created_at, started_at, stopped_at):
    """Decompose a terminal Batch job's wall-clock into orchestration vs run.

    Batch exposes three epoch-ms timestamps on a job: ``createdAt`` (job
    submitted), ``startedAt`` (container reached RUNNING — i.e. AFTER Spot
    provision + image pull) and ``stoppedAt`` (container finished). So:

        queue_provision = startedAt - createdAt   # queue + provision + image-pull
        run             = stoppedAt - startedAt   # actual training

    Image pull has no distinct Batch timestamp — it happens between RUNNABLE
    and RUNNING, so it's folded into the queue+provision span. That's exactly
    the span a warm pre-pulled AMI shrinks, so this split is the baseline a
    before/after AMI comparison measures against (production training is
    orchestration-bound, not GPU-bound). Emits a ``[timing] phase=batch_lifecycle``
    line read from CloudWatch / Actions logs and returns the breakdown dict. The
    line shares the ``[timing] phase=`` anchor of ``src.shared.utils.timed`` but
    deliberately carries structured fields (queue_provision_s/run_s/total_s)
    instead of that helper's single ``seconds=`` — no automated scraper parses
    ``seconds=`` (``src/batch/train.py`` already emits non-conforming ``[timing]``
    lines), so the richer shape breaks no consumer. None-safe: a job that never
    started a container leaves ``startedAt`` unset.
    """

    def _span(a, b):
        if a is None or b is None:
            return None
        return round((b - a) / 1000.0, 1)

    queue_provision_s = _span(created_at, started_at)
    run_s = _span(started_at, stopped_at)
    total_s = _span(created_at, stopped_at)
    print(
        f"[timing] phase=batch_lifecycle job={label} status={status} "
        f"queue_provision_s={queue_provision_s} run_s={run_s} total_s={total_s}",
        flush=True,
    )
    return {
        "status": status,
        "created_at_ms": created_at,
        "started_at_ms": started_at,
        "stopped_at_ms": stopped_at,
        "queue_provision_s": queue_provision_s,
        "run_s": run_s,
        "total_s": total_s,
    }


def _record_image_pulls(lifecycle, task_arns):
    """Collect final-attempt pull times with one best-effort ECS call per cluster.

    Cluster-qualified task ARNs are supplied by Batch. Leave the field absent
    for short ARNs, expired tasks or missing permissions. Zero is a cache hit
    measurement and must remain distinguishable from missing telemetry.
    """
    from botocore.config import Config

    clusters = {}
    for key, arn in task_arns.items():
        if arn and len(parts := arn.split("/")) == 3:
            clusters.setdefault(parts[1], {})[arn] = key
    if not clusters:
        return
    config = Config(connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 1})
    for cluster, keys in clusters.items():
        try:
            client = boto3.client("ecs", region_name=AWS_REGION, config=config)
            response = client.describe_tasks(cluster=cluster, tasks=list(keys))
            for task in response["tasks"]:
                start, stop = task.get("pullStartedAt"), task.get("pullStoppedAt")
                if start and stop and stop >= start:
                    entry = lifecycle[keys[task["taskArn"]]]
                    entry["image_pull_s"] = round((stop - start).total_seconds(), 3)
        except Exception as exc:  # best effort, never affect publication
            print(f"[batch-lifecycle] ECS pull timing unavailable: {type(exc).__name__}")


def _emit_batch_lifecycle_ledger(lifecycle):
    """Print the aggregate orchestration-vs-run summary and best-effort write
    the per-job ledger JSON if ``FF_BATCH_LIFECYCLE_FILE`` is set.

    Measure the observed span from first submission to last stop. A dependent
    merge waits for both trainers. Adding unrelated queue and run maxima
    double-counts that wait and can exceed the entire fan-out.
    """
    if not lifecycle:
        return
    for key, row in lifecycle.items():
        if not isinstance(key, tuple) or key[1:] != ("merge",):
            continue
        parents = [lifecycle.get((key[0], b), {}).get("stopped_at_ms") for b in ("cpu", "nn")]
        start, submitted = row["started_at_ms"], row["created_at_ms"]
        if None not in (*parents, start, submitted):
            ready = max(*parents, submitted)
            row["dependency_wait_s"] = round((ready - submitted) / 1000, 3)
            row["ready_to_start_s"] = round(max(0, start - ready) / 1000, 3)
    starts = [v["created_at_ms"] for v in lifecycle.values() if v.get("created_at_ms") is not None]
    stops = {
        k: v["stopped_at_ms"] for k, v in lifecycle.items() if v.get("stopped_at_ms") is not None
    }
    if len(starts) == len(stops) == len(lifecycle):
        last = max(stops, key=stops.get)
        print(
            f"[timing] phase=batch_lifecycle_summary jobs={len(lifecycle)} "
            f"observed_span_s={(stops[last] - min(starts)) / 1000:.1f} "
            f"last_stop={_job_label(last)}",
            flush=True,
        )
    else:
        print(f"[timing] phase=batch_lifecycle_summary jobs={len(lifecycle)} partial=true")
    path = os.environ.get("FF_BATCH_LIFECYCLE_FILE", "").strip()
    if not path:
        return
    try:
        with open(path, "w") as f:
            json.dump(
                {_job_label(pos): entry for pos, entry in lifecycle.items()},
                f,
                indent=2,
                default=str,
            )
        print(f"[batch-lifecycle] wrote {path}")
    except Exception as e:  # instrumentation must never break the wait loop
        print(f"[batch-lifecycle] could not write {path}: {e!r}")


def _observed_job(job):
    """Retain timing and termination evidence without container environment data."""
    return {
        "job_id": job["jobId"],
        "last_observed_status": job["status"],
        "created_at_ms": job.get("createdAt"),
        "started_at_ms": job.get("startedAt"),
        # Attempt numbers join against batch_resources[_start] logs.
        # A reclaim or OOM may prevent the final sample from arriving.
        "attempts": [
            {
                "attempt": i,
                "started_at_ms": attempt.get("startedAt"),
                "stopped_at_ms": attempt.get("stoppedAt"),
                "exit_code": (attempt.get("container") or {}).get("exitCode"),
                "reason": attempt.get("statusReason")
                or (attempt.get("container") or {}).get("reason"),
            }
            for i, attempt in enumerate(job.get("attempts", []), 1)
        ],
    }


def wait_for_jobs(job_ids, timeout_seconds=None, batch_client=None):
    """Poll Batch until all jobs reach a terminal state (or timeout).

    Args:
        job_ids: dict mapping position -> job_id
        timeout_seconds: wall-clock cap; remaining jobs reported as TIMED_OUT.
            Defaults to the module-level WAIT_TIMEOUT_SECONDS.
        batch_client: optional shared boto3 Batch client.

    Returns:
        dict mapping position -> (status, stopped_at_ms)
        status is "SUCCEEDED", "FAILED", or "TIMED_OUT".
        stopped_at_ms is the Batch `stoppedAt` epoch-ms, or None.

    On FAILED, prints a CloudWatch console URL and an `aws logs` command so
    the log stream is one click or one paste away.
    """
    if timeout_seconds is None:
        timeout_seconds = WAIT_TIMEOUT_SECONDS
    batch = batch_client or boto3.client("batch", region_name=AWS_REGION)
    remaining = dict(job_ids)  # position -> job_id
    results = {}  # position -> (status, stopped_at_ms)
    lifecycle = {}  # position -> orchestration-vs-run breakdown (instrumentation)
    task_arns = {}
    last_status = {}  # job_id -> last printed status
    deadline = time.monotonic() + timeout_seconds

    while remaining:
        if time.monotonic() > deadline:
            print(f"\nTimeout after {timeout_seconds}s; giving up on {list(remaining.keys())}")
            for pos in remaining:
                results[pos] = ("TIMED_OUT", None)
                observed = lifecycle.get(pos, {"job_id": remaining[pos]})
                lifecycle[pos] = _job_lifecycle(
                    _job_label(pos),
                    "TIMED_OUT",
                    observed.get("created_at_ms"),
                    observed.get("started_at_ms"),
                    None,
                )
                lifecycle[pos].update(observed)
            break

        ids = list(remaining.values())
        response = batch.describe_jobs(jobs=ids)

        for job in response["jobs"]:
            job_id = job["jobId"]
            status = job["status"]
            # Find position for this job_id
            pos = next(p for p, jid in remaining.items() if jid == job_id)

            label = _job_label(pos)
            if last_status.get(job_id) != status:
                print(f"[{label}] {status}")
                last_status[job_id] = status

            lifecycle[pos] = _observed_job(job)
            task_arns[pos] = (job.get("container") or {}).get("taskArn")
            if status in TERMINAL_STATES:
                stopped_at = job.get("stoppedAt")  # ms since epoch or None
                results[pos] = (status, stopped_at)
                lifecycle[pos].update(
                    _job_lifecycle(
                        label,
                        status,
                        job.get("createdAt"),  # ms; job submitted
                        job.get("startedAt"),  # ms; container RUNNING (post provision+pull)
                        stopped_at,
                    )
                )
                if status == "FAILED":
                    reason = job.get("statusReason") or ""
                    container = job.get("container") or {}
                    stream = container.get("logStreamName")
                    print(f"[{label}] FAILED reason: {reason}")
                    if stream:
                        print(f"[{label}] log stream: {stream}")
                        print(f"[{label}] console:    {_cloudwatch_url(stream)}")
                        print(
                            f"[{label}] cli:        aws logs get-log-events "
                            f"--log-group-name {BATCH_LOG_GROUP} "
                            f"--log-stream-name '{stream}' --region {AWS_REGION}"
                        )
                    else:
                        print(f"[{label}] (no log stream — job never started a container)")
                del remaining[pos]

        if remaining:
            time.sleep(POLL_INTERVAL_SECONDS)

    if os.getenv("FF_BATCH_LIFECYCLE_FILE"):
        _record_image_pulls(lifecycle, task_arns)
    _emit_batch_lifecycle_ledger(lifecycle)
    return results


def download_position(s3, bucket, position, *, model_dir=None):
    """Resolve one model for local install or benchmark collection.

    An identified request must use its own verified receipt. With no run selected,
    use the same approved pointers and isolated extraction as model consumers.
    Rejected candidates remain visible in their explicitly identified run history.
    """
    from src.artifacts.model_sync import _extract_tarball, _resolve_manifest_extract
    from src.artifacts.receipts import download_receipt_artifact, download_run_artifact

    prefix = os.environ.get("FF_MODEL_S3_PREFIX", "models").strip("/") or "models"
    plan = os.environ.get("FF_BUILD_PLAN_ID")
    run = os.environ.get("FF_LEGACY_RUN_ID")
    if not plan and not run:
        try:
            result = _resolve_manifest_extract(s3, bucket, prefix, position, model_dir)
            return result.get("metrics")
        except (RuntimeError, FileNotFoundError) as error:
            print(f"[{position}] WARNING: approved artifact unavailable: {error}")
            return None

    with tempfile.TemporaryDirectory(prefix="batch-output-") as temp:
        archive = Path(temp) / "model.tar.gz"
        if run:
            _, _, source = require_training_identity()
            release = os.environ.get("FF_DATA_RELEASE")
            metrics = download_run_artifact(
                s3,
                bucket,
                prefix,
                source,
                position,
                run,
                archive,
                expected_dataset_id=None if release == "legacy" else release,
            )
        else:
            metrics = download_receipt_artifact(s3, bucket, plan, position, archive)
        if model_dir is not None:
            _extract_tarball(archive.read_bytes(), model_dir)
        return metrics


def download_artifacts(positions, s3_client=None):
    """Install complete model generations without retaining old sidecars."""
    bucket = launch_bucket()
    s3 = s3_client or boto3.client("s3", region_name=AWS_REGION)
    for pos in positions:
        download_position(s3, bucket, pos, model_dir=Path(pos.lower()) / "outputs/models")


def _print_plan(positions, seed, *, split: bool = False, split_run_id: str | None = None):
    """--dry-run: print what would be submitted, touch nothing."""
    print("DRY RUN — no AWS calls will be made.")
    print(f"  region:       {AWS_REGION}")
    print(f"  bucket:       {launch_bucket(required=False)}")
    print(f"  queue:        {JOB_QUEUE}")
    print(f"  definition:   {JOB_DEFINITION}")
    if JOB_DEFINITION_REVISION:
        print(f"  definition rev: {JOB_DEFINITION_REVISION}")
    if JOB_DEFINITION_CPU:
        # Render the actual cpu-only set (the same one driving _job_*_for at
        # L192/206) rather than a hardcoded "(K, DST)" that silently goes stale
        # if a position's cpu_only flag changes (#351 F21).
        _cpu_route = "split cpu/merge branches" if split else ", ".join(sorted(CPU_ONLY_POSITIONS))
        _cpu_route = _cpu_route or "none"
        if JOB_QUEUE_CPU:
            print(f"  cpu queue:    {JOB_QUEUE_CPU} ({_cpu_route} route here)")
        print(f"  cpu def:      {JOB_DEFINITION_CPU} ({_cpu_route} route here)")
        if JOB_DEFINITION_CPU_REVISION:
            print(f"  cpu def rev:  {JOB_DEFINITION_CPU_REVISION}")
    print(f"  wait timeout: {WAIT_TIMEOUT_SECONDS}s")
    print(f"  seed:         {seed}")
    if split:
        print("  split:        true")
        print(f"  split run id: {split_run_id}")
        for branch in ("nn", "cpu", "merge"):
            flags, resources = _worker_options(
                branch,
                pinned_split=bool(
                    os.environ.get("FF_BUILD_PLAN_ID")
                    and os.environ.get("FF_DATA_FORMAT") == "data-release-v1"
                ),
            )
            if flags or resources:
                print(f"  {branch} overrides: {flags} {resources}")
    print("  jobs:")
    for pos in positions:
        if not split:
            print(f"    - {pos:<4} -> definition {_job_definition_for(pos)}")
            continue
        for branch in ("nn", "cpu", "merge"):
            dependencies = "dependsOn nn+cpu, " if branch == "merge" else ""
            print(
                f"    - {pos:<4} {branch:<5} -> queue {_job_queue_for(pos, branch)}, "
                f"definition {_job_definition_for(pos, branch)}, {dependencies}"
                f"command --position {pos} --seed {seed} --branch {branch} "
                f"--split-run-id {split_run_id}"
            )


def _write_job_ids_file(path, expected_positions, job_ids):
    """Record submitted job ids + the expected position set as JSON.

    Best-effort breadcrumb for train-batch.yml's recovery step (and operator
    forensics after a crash): the workflow re-checks these exact job ids when
    wait_for_jobs exits non-zero, so a wait that expired minutes before the
    jobs reached SUCCEEDED no longer skips the benchmark append. Split-mode
    tuple keys serialize as "POS/branch" labels. Never raises — losing the
    breadcrumb must not fail a launch whose jobs are already submitted.
    """
    payload = {
        "expected_positions": list(expected_positions),
        "jobs": {_job_label(key): job_id for key, job_id in job_ids.items()},
    }
    if os.environ.get("FF_BUILD_PLAN_ID"):
        payload.update(
            build_plan_id=os.environ["FF_BUILD_PLAN_ID"], dataset_id=os.environ["FF_DATASET_ID"]
        )
    elif os.environ.get("FF_LEGACY_RUN_ID"):
        payload.update(
            legacy_run_id=os.environ["FF_LEGACY_RUN_ID"],
            git_sha=os.environ["FF_TRAIN_GIT_SHA"],
        )
    if os.environ.get("FF_DATA_RELEASE"):
        payload["data_release"] = os.environ["FF_DATA_RELEASE"]
    try:
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"Wrote submitted job ids to {path}")
    except OSError as e:
        print(f"WARNING: could not write job-ids file {path}: {e!r}")


def _append_benchmark_history(positions, *, note, run_id=None):
    """Collect this run locally; completing jobs publish its S3 row independently.

    This convenience copy is not required for late results to reach the website
    and never affects the launch exit code.
    """
    if not positions:
        return
    try:
        # Local import: src/batch/benchmark.py imports from this module, so a
        # module-level import here would be circular.
        from src.batch.benchmark import record_benchmark_run

        _, _, source_sha = require_training_identity()
        record_benchmark_run(
            positions,
            backend="batch",
            note=note,
            git_hash=source_sha,
            run_id=run_id,
            data_release=os.environ.get("FF_DATA_RELEASE"),
        )
    except Exception as e:  # noqa: BLE001 — append is a convenience, not a gate
        print(f"[benchmark_history] auto-append skipped: {e!r}")


def training_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--positions", nargs="+", default=ALL_POSITIONS, choices=ALL_POSITIONS)
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--pr-number", type=int, help="Associate this history row with a PR")
    parser.add_argument(
        "--wait-timeout",
        type=int,
        default=WAIT_TIMEOUT_SECONDS,
        help=f"Wait timeout in seconds (default: {WAIT_TIMEOUT_SECONDS})",
    )
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Use the selected image-compatible published release",
    )
    parser.set_defaults(note="", git_hash=None)
    return parser


def launch_training(parser, args, *, split_run_id=None, wait=True, append_history=True):
    """Bind, register and submit the same training request for both operator CLIs.

    Return the history ID, downloadable positions and failure flag. Only the
    launcher installs partial successes. A benchmark requires the entire run.
    """
    try:
        _, _, source_sha = require_training_identity(allow_unresolved_source=True)
        launch_bucket()
    except RuntimeError as error:
        parser.error(str(error))
    if args.git_hash and source_sha and args.git_hash != source_sha:
        parser.error("--git-hash must match FF_TRAIN_GIT_SHA when submitting training")
    s3 = boto3.client("s3", region_name=AWS_REGION)
    batch = boto3.client("batch", region_name=AWS_REGION)
    binding = prepare_submission(
        args.positions,
        s3,
        batch,
        split=bool(split_run_id),
        skip_upload=args.skip_upload,
        expected_source=args.git_hash,
    )
    register_submission_source(s3)
    run_id = None
    if append_history:
        run_id = register_history(
            s3,
            args.positions,
            run_id=args.run_id,
            pr_number=args.pr_number,
            seed=args.seed,
            note=args.note or "AWS Batch training run",
        )
        print(f"Training history run: {run_id}")

    start = time.monotonic()
    print(f"Submitting Batch jobs: {args.positions}")
    job_ids, submit_failures = submit_positions(
        args.positions,
        _submit_split_for_position if split_run_id else submit_job,
        args.seed,
        batch_client=batch,
        history_run_id=run_id,
        binding=binding,
        **({"split_run_id": split_run_id} if split_run_id else {}),
    )
    if JOB_IDS_FILE:
        _write_job_ids_file(JOB_IDS_FILE, args.positions, job_ids)
    if not wait:
        print("\nJobs submitted. Use 'aws batch describe-jobs' to check status.")
        if submit_failures:
            print(f"ERROR: {len(submit_failures)} positions failed to submit: {submit_failures}")
        return run_id, [], bool(submit_failures)

    print(f"Waiting for {len(job_ids)} jobs (timeout {args.wait_timeout}s)...")
    results = wait_for_jobs(job_ids, timeout_seconds=args.wait_timeout, batch_client=batch)
    print(f"Batch wait finished after {time.monotonic() - start:.0f}s wall time")
    # Every branch must succeed. Only full and merge jobs publish artifacts.
    succeeded = []
    for key, (status, _) in results.items():
        if status == "SUCCEEDED" and (not split_run_id or key[1] == "merge"):
            succeeded.append(key[0] if split_run_id else key)
    failed = [k for k in job_ids if k not in results or results[k][0] == "FAILED"]
    timed_out = [k for k, (status, _) in results.items() if status == "TIMED_OUT"]
    if failed:
        print(f"Failed positions: {failed}")
    if timed_out:
        print(f"Timed-out positions: {timed_out}")
    return (
        run_id,
        succeeded,
        bool(submit_failures or failed or timed_out or set(succeeded) != set(args.positions)),
    )


def main():
    parser = training_parser("Launch AWS Batch training jobs")
    parser.add_argument("--wait", default="true", help="Wait for jobs to complete (true/false)")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without touching AWS")
    parser.add_argument(
        "--append-history",
        default="true",
        help=(
            "Publish one history row when all training jobs finish, even if "
            "this process stops waiting (true/false, default true)."
        ),
    )
    parser.add_argument(
        "--history-run-id",
        dest="run_id",
        default=os.environ.get("FF_BENCHMARK_RUN_ID"),
        help="Unique history namespace; generated by default, pinned by CI per workflow attempt.",
    )
    parser.add_argument(
        "--collect-history",
        default="true",
        help="Also save the completed row locally after waiting (true/false); CI collects after rebasing.",
    )
    parser.add_argument(
        "--split",
        action="store_true",
        help="Submit split NN/GPU + Ridge/LGBM CPU branch jobs plus a merge job per position.",
    )
    parser.add_argument(
        "--split-run-id",
        default=os.environ.get("FF_SPLIT_RUN_ID"),
        help="Namespace for staged split artifacts. Auto-generated when --split is set.",
    )
    args = parser.parse_args()
    wait = args.wait.lower() == "true"
    append_history = args.append_history.lower() == "true"
    split_run_id = args.split_run_id
    if args.split:
        if not split_run_id:
            split_run_id = f"{int(time.time())}-{uuid.uuid4().hex[:8]}"
        if not JOB_DEFINITION_CPU or not JOB_QUEUE_CPU:
            parser.error("--split requires FF_JOB_DEFINITION_CPU and FF_JOB_QUEUE_CPU")

    if args.dry_run:
        _print_plan(args.positions, args.seed, split=args.split, split_run_id=split_run_id)
        return

    run_id, succeeded, failed = launch_training(
        parser,
        args,
        split_run_id=split_run_id if args.split else None,
        wait=wait,
        append_history=append_history,
    )
    if succeeded:
        print(f"Downloading model artifacts for {succeeded}")
        download_artifacts(succeeded)
        if append_history and args.collect_history.lower() == "true":
            _append_benchmark_history(args.positions, note="Standalone Batch run", run_id=run_id)

    if failed:
        sys.exit(1)
    print("All done.")


if __name__ == "__main__":
    main()
