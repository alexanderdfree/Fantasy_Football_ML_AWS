"""Let a newer automatic main build cover a pending Batch submission.

The dataset gate can release several commits together, newest first. Advertise
each automatic plan *after* that gate. This index is only a discovery hint:
skip requires a verified successor that already published all requested models,
the serving generation and the normal training success marker. Never cancel an
in-flight job or count a skipped run as having published anything.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import UTC, datetime, timedelta

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from src.artifacts import serving_snapshot
from src.artifacts.model_sync import load_manifest_snapshot
from src.artifacts.receipts import load_receipt
from src.artifacts.source import read_source
from src.artifacts.storage import content_id, optional_object
from src.orchestration.build_plan import load_plan
from src.orchestration.datasets import DATA_RELEASE_FORMAT, read_json

_MAX_AGE = timedelta(minutes=30)
_WAIT_SECONDS = 600
_EXECUTION_ENV = (
    "FF_CUDA_GRAPH",
    "FF_CUDA_GRAPH_FULL",
    "FF_BATCH_SHARED_PREPARED",
    "FF_BATCH_COMPACT_MERGE",
    "FF_FEATURE_CACHE_DISABLE",
    "FF_FEATHER_CACHE_DISABLE",
)
# launch.submit_job sets these for every canonical build-plan submission.
# Compare the plan and source ancestry directly, never an inherited default
# that cannot reach the worker (or the necessarily different run IDs).
_PINNED_OVERRIDES = {
    "S3_BUCKET",
    "S3_DATA_PREFIX",
    "LOG_EVERY",
    "FF_TRAIN_GIT_SHA",
    "FF_BUILD_PLAN_ID",
    "FF_DATASET_ID",
    "FF_TRAIN_IMAGE_ID",
    "FF_REQUIRE_BUILD_PLAN",
    "FF_DATA_RELEASE",
    "FF_DATA_FORMAT",
}


def _image_roles(plan):
    """Compare the actual repositories, not just the 'gpu' and 'cpu' keys.

    Definition revisions and SHA tags change with each source commit. A move
    between the CUDA and CPU-only repositories is an independent change.
    """
    roles = {}
    if set(plan["job_definitions"]) not in ({"gpu"}, {"gpu", "cpu"}):
        raise ValueError("Unsupported Batch execution roles")
    for role, definition in plan["job_definitions"].items():
        repo, _, sha = definition["image"].rpartition(":")
        if not repo or sha != plan["git_sha"]:
            raise ValueError("Unpinned training image")
        roles[role] = repo
    return roles


def _execution_id(plan, revisions):
    """Fingerprint the worker settings in memory. Never log or persist operator values."""
    from src.batch.job_definition import cpu_branch_environment
    from src.batch.launch import _worker_options

    split = "cpu" in plan["job_definitions"]
    branches = {"gpu": ("nn",), "cpu": ("cpu", "merge")} if split else {"gpu": ("full",)}
    workers = {}
    for role, jobs in branches.items():
        pin = plan["job_definitions"][role]
        revision = revisions[pin["arn"]]
        container = dict(revision["containerProperties"])
        if (
            revision["status"] != "ACTIVE"
            or revision["type"] != "container"
            or type(revision["revision"]) is not int
            or revision["revision"] < 1
            or not pin["arn"].endswith(f"/{revision['jobDefinitionName']}:{revision['revision']}")
            or container.pop("image") != pin["image"]
            or container.get("secrets")
        ):
            raise ValueError("Cannot verify pinned Batch execution settings")
        # Ignore only metadata and values replaced at submission. The image
        # repositories and SHA pins are checked separately by _image_roles.
        excluded = {"jobDefinitionArn", "revision", "containerProperties", "retryStrategy", "tags"}
        definition = {key: value for key, value in revision.items() if key not in excluded}
        container.pop("command", None)
        entries = container.pop("environment", [])
        inherited = {entry["name"]: entry["value"] for entry in entries}
        if len(inherited) != len(entries):
            raise ValueError("Ambiguous Batch worker environment")
        for name in _PINNED_OVERRIDES:
            inherited.pop(name, None)
        if split:
            inherited.pop("FF_SPLIT_RUN_ID", None)
        # Empty overrides are filtered by submit_job. Preserve the inherited
        # value when the launcher sends nothing.
        if prefix := os.getenv("FF_MODEL_S3_PREFIX", "").strip():
            inherited["FF_MODEL_S3_PREFIX"] = prefix
        for name in ("FF_CUDA_GRAPH", "FF_CUDA_GRAPH_FULL"):
            if value := os.getenv(name):
                inherited[name] = value
        for branch in jobs:
            flags, resources = _worker_options(branch, pinned_split=split)
            cpu = cpu_branch_environment(4) if branch == "cpu" else {}
            effective = {**inherited, **cpu, **flags}
            # CI always registers history, but only the publishing branch
            # receives the history run ID. CPU and NN inherit their defaults.
            if branch in {"full", "merge"}:
                effective.pop("FF_BENCHMARK_RUN_ID", None)
            workers[branch] = {
                "definition": definition,
                "container": {**container, **resources},
                "environment": effective,
            }
    return content_id(workers)


def _same_execution(batch, plan, candidate):
    """Resolve both immutable plans in a single call, never by family/latest."""
    pins = {
        pin["arn"] for selected in (plan, candidate) for pin in selected["job_definitions"].values()
    }
    response = batch.describe_job_definitions(jobDefinitions=sorted(pins))
    rows = response["jobDefinitions"]
    revisions = {row["jobDefinitionArn"]: row for row in rows}
    if response.get("nextToken") or revisions.keys() != pins or len(rows) != len(pins):
        raise ValueError("Batch did not return the exact pinned revisions")
    return _execution_id(plan, revisions) == _execution_id(candidate, revisions)


def _covers(plan, candidate):
    return (
        candidate["git_sha"] != plan["git_sha"]
        and candidate["model_prefix"] == "models"
        and candidate["data_format"] == DATA_RELEASE_FORMAT
        and candidate["dataset_id"] == plan["dataset_id"]
        and candidate["source_id"] == plan["source_id"]
        and candidate["seed"] == plan["seed"]
        and _image_roles(candidate) == _image_roles(plan)
        and set(plan["positions"]).issubset(candidate["positions"])
        and all(
            candidate["publication_revisions"][pos] == plan["publication_revisions"][pos]
            for pos in plan["positions"]
        )
    )


def _successor(s3, bucket, plan_id, plan, batch):
    # Distinct execution regimes are separate production runs. Manual experiments
    # do not advertise or consult this index. Expired hints cannot cause waits.
    regime = content_id({key: os.getenv(key, "") for key in _EXECUTION_ENV})
    prefix = f"train-candidates/v1/{plan['dataset_id']}/{regime}/"
    s3.put_object(Bucket=bucket, Key=prefix + plan_id, Body=b"")
    cutoff = datetime.now(UTC) - _MAX_AGE
    lineage = read_source(s3, bucket, "models", plan["git_sha"])["lineage"]
    best = None
    newest = len(lineage)
    pages = s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
    for page in pages:
        for item in page.get("Contents", []):
            other_id = item["Key"].removeprefix(prefix)
            if other_id == plan_id or item["LastModified"] < cutoff:
                continue
            candidate = load_plan(s3, bucket, other_id)
            if not _covers(plan, candidate):
                continue
            # The local checkout may predate the newer image. Use its registered
            # first-parent chain, never workflow start order or downstream SHA.
            other = read_source(s3, bucket, "models", candidate["git_sha"])["lineage"]
            if len(other) > newest and other[-len(lineage) :] == lineage:
                if batch is None:
                    batch = boto3.client("batch")
                if not _same_execution(batch, plan, candidate):
                    continue
                newest = len(other)
                best = other_id, candidate
    return best


def _marked(s3, bucket, plan_id, plan):
    # The success marker is written only after verifying receipts, building the
    # snapshot and pushing history. Its metadata distinguishes workflow retries.
    marker = optional_object(s3, bucket, f"train-success-markers/{plan['git_sha']}.txt")
    return (
        marker is not None
        and marker.get("Metadata", {}).get("build-plan-id") == plan_id
        and marker["Body"].read().decode().strip() == plan["run_id"].split("-")[0]
    )


def _published(s3, bucket, plan_id, plan, positions):
    pointer, snapshot = serving_snapshot.verify_remote(
        s3, bucket, expected_dataset_id=plan["dataset_id"]
    )
    if snapshot["build_plan_id"] != plan_id:
        return False
    for pos in positions:
        receipt = load_receipt(s3, bucket, plan_id, pos)
        manifest, _ = load_manifest_snapshot(s3, bucket, "models", pos)
        if (
            not manifest
            or manifest.get("promotion_mode") != "automatic"
            or manifest.get("rollback_epoch") != plan["publication_revisions"][pos]
            or manifest.get("intent_frontier") != plan["intents"][pos]
            or manifest.get("stable") != receipt
            or snapshot["models"][pos] != receipt["key"]
        ):
            return False
    return read_json(s3, bucket, "models/predictions_cache/current.json") == pointer


def coalesce(s3, bucket, plan_id, *, batch=None, clock=time.monotonic, sleep=time.sleep):
    """Return the covering plan ID, or None to proceed with normal validation."""
    plan = load_plan(s3, bucket, plan_id)
    if plan["model_prefix"] != "models" or plan.get("data_format") != DATA_RELEASE_FORMAT:
        return None
    try:
        successor = _successor(s3, bucket, plan_id, plan, batch)
        if not successor:
            return None
        other_id, candidate = successor
        print(f"Checking newer plan {other_id} for up to {_WAIT_SECONDS}s", flush=True)
        deadline = clock() + _WAIT_SECONDS
        while not _marked(s3, bucket, other_id, candidate):
            remaining = deadline - clock()
            if remaining <= 0:
                print("No verified covering publication in time. Submitting the original plan.")
                return None
            sleep(min(15, remaining))
        if _published(s3, bucket, other_id, candidate, plan["positions"]):
            return other_id
        print("Covering plan is no longer current. Submitting the original plan.")
        return None
    except (
        BotoCoreError,
        ClientError,
        RuntimeError,
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ) as e:
        # Advisory only. The launcher and workers still enforce every existing
        # contract, even when the index is unavailable or a candidate is corrupt.
        print(f"::warning::Cannot prove Batch supersession ({type(e).__name__}). Proceeding.")
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--plan-id", required=True)
    args = parser.parse_args(argv)
    successor = coalesce(boto3.client("s3"), args.bucket, args.plan_id)
    if successor:
        print(f"Skipping duplicate work. Plan {args.plan_id} was covered by {successor}.")
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"superseded_by={successor}", file=output)


if __name__ == "__main__":
    main()
