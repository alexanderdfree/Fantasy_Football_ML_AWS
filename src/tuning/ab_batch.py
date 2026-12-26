"""AWS Batch container entry for the shared A/B harness ([ab_harness.py](ab_harness.py)).

Reached via ``FF_TUNE_AB_SPEC=<dotted spec module>`` in the Batch job
environment: the training image's ENTRYPOINT is pinned to ``src.batch.train``,
whose ``--mode=tune`` forwards a fixed argv into ``src.tuning.tune_nn.main``,
which dispatches here before any Optuna work — the same env-flag route as
``FF_TUNE_ENSEMBLE_AB`` / [ab_ensemble_seeds.py](ab_ensemble_seeds.py)
(``containerOverrides.environment`` passes through the entrypoint untouched,
and editing ``src/batch/train.py`` would fire a 6-position retrain).

One Batch job == one position's slice of the A/B grid. The job runs that
position's variant × seed cells **sequentially** through the harness's
:func:`~src.tuning.ab_harness.run_cell` (chdir + tmp-dir isolated, identical
to local execution — served ``{pos}/outputs`` are never written, no model
artifact is uploaded, ``benchmark_history/`` is untouched) and uploads each
cell's small result JSON to::

    s3://$S3_BUCKET/$FF_AB_S3_PREFIX/$FF_AB_RUN_ID/cells/{POS}-{variant}-{seed}.json

immediately on completion. A Spot reclaim therefore loses at most the
in-flight cell: Batch's RETRY_STRATEGY reruns the job and the resume scan
skips every cell whose JSON already landed (the same checkpoint philosophy as
tune_nn's S3 study DB). Position-level fan-out is the parallel axis — one
g6/L4 (g5/A10G fallback) Spot host per position, mirroring ADR-0015; cells
stay sequential in-container because each cell is a *full* pipeline run
(Ridge + LightGBM + both NNs) and the 4-vCPU job shape has no headroom for
concurrent cells the way the 16-core local boxes do.

Env contract (set by [launch_ab.py](launch_ab.py)):

==================  =========================================================
``FF_TUNE_AB_SPEC``  dotted spec module (required), e.g. ``src.tuning.ab_example``
``FF_AB_RUN_ID``     run namespace under the S3 prefix (required)
``FF_AB_S3_PREFIX``  S3 prefix for A/B runs (default ``ab_runs``)
``FF_AB_SEEDS``      comma-separated seed override (default: spec ``SEEDS``)
``FF_AB_ONLY``       comma-separated variant names (default: all variants;
                     the baseline is always kept, mirroring ``--only``)
``S3_BUCKET``        results + data bucket (required; same convention as the
                     train/tune paths — also drives ``_ensure_data_from_s3``)
==================  =========================================================

Aggregation happens on the launcher via the harness's own ``aggregate()`` /
``print_report()`` over the collected per-cell JSONs.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.tuning.ab_harness import (  # noqa: E402
    DEFAULT_STACKED_EPOCHS,
    Cell,
    Group,
    build_cells,
    build_stacked_units,
    resolve_spec,
    run_unit,
)

ENV_SPEC = "FF_TUNE_AB_SPEC"
ENV_RUN_ID = "FF_AB_RUN_ID"
ENV_S3_PREFIX = "FF_AB_S3_PREFIX"
ENV_SEEDS = "FF_AB_SEEDS"
ENV_ONLY = "FF_AB_ONLY"
ENV_STACKED = "FF_AB_STACKED"
ENV_STACKED_EPOCHS = "FF_AB_STACKED_EPOCHS"
DEFAULT_S3_PREFIX = "ab_runs"


def cell_result_key(s3_prefix: str, run_id: str, cell_key: str) -> str:
    """S3 key for one cell's result JSON. Single source of truth — the
    launcher's collector builds the same keys from the same grid."""
    return f"{s3_prefix.strip('/')}/{run_id}/cells/{cell_key}.json"


def _split_env_csv(name: str) -> list[str] | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit(f"[ab-batch] {name} is required in the job environment")
    return value


def _campaign_metadata(body):
    return {
        "manifest": _require_env("FF_CAMPAIGN_MANIFEST_ID"),
        "step": _require_env("FF_CAMPAIGN_STEP"),
        "sha256": hashlib.sha256(body).hexdigest(),
    }


def _upload_result(s3, bucket, key, result):
    body = json.dumps(result).encode()
    kwargs = {"Metadata": _campaign_metadata(body)} if os.environ.get("FF_CAMPAIGN_ID") else {}
    s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="application/json", **kwargs)


def _list_done_cells(
    s3, bucket: str, s3_prefix: str, run_id: str, *, successful_only=False
) -> set[str]:
    """Cell keys whose result JSON already exists under the run prefix —
    completed by a prior Spot attempt; the retry skips them."""
    prefix = f"{s3_prefix.strip('/')}/{run_id}/cells/"
    done: set[str] = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            name = obj["Key"][len(prefix) :]
            if name.endswith(".json"):
                if successful_only:
                    saved = s3.get_object(Bucket=bucket, Key=obj["Key"])
                    body = saved["Body"].read()
                    if saved.get("Metadata") != _campaign_metadata(body):
                        continue
                    row = json.loads(body)
                    expected = f"{row['position']}-{row['variant']}-{row['seed']}.json"
                    if row.get("ok") is not True or name != expected:
                        continue
                done.add(name[: -len(".json")])
    return done


def _provenance() -> dict:
    """GPU + capture facts stamped into every cell JSON so the aggregated
    report records which metric path actually ran (mirrors train.py's
    ``_hardware_metadata``)."""
    from src.shared.platform_detect import detect_platform
    from src.shared.utils import cuda_graph_enabled

    info = detect_platform()
    return {
        "git_sha": os.environ.get("FF_TRAIN_GIT_SHA", "").strip(),
        "gpu_name": info.gpu_name,
        "sm": info.sm,
        "cuda_graph_active": cuda_graph_enabled(),
    }


def run_batch_entry(position: str) -> None:
    """Run one position's A/B cells and checkpoint each result JSON to S3.

    Cell failures are recorded and
    uploaded like successes so the launcher's aggregation can surface them;
    the job still exits non-zero at the end so the Batch console shows red.
    RETRY_STRATEGY exits (no retry) on task failures, so a deterministic
    cell error doesn't burn Spot retries.
    """
    import boto3

    spec_dotted = _require_env(ENV_SPEC)
    run_id = _require_env(ENV_RUN_ID)
    bucket = _require_env("S3_BUCKET")
    s3_prefix = os.environ.get(ENV_S3_PREFIX, "").strip() or DEFAULT_S3_PREFIX
    seeds = _split_env_csv(ENV_SEEDS)
    only = _split_env_csv(ENV_ONLY)

    # Match the default local A/B cache policy unless explicitly overridden.
    os.environ.setdefault("FF_FEATURE_CACHE_DISABLE", "1")

    from src.tuning.tune_nn import _ensure_data_from_s3

    _ensure_data_from_s3()

    spec = resolve_spec(spec_dotted, positions=[position], seeds=seeds, only=only)
    s3 = boto3.client("s3")
    done = _list_done_cells(
        s3, bucket, s3_prefix, run_id, successful_only=bool(os.environ.get("FF_CAMPAIGN_ID"))
    )
    provenance = _provenance()
    data_dir = os.path.abspath("data")

    stacked = os.environ.get(ENV_STACKED, "").strip() == "1"
    stacked_epochs = int(os.environ.get(ENV_STACKED_EPOCHS) or DEFAULT_STACKED_EPOCHS)
    if stacked:
        groups, cells = build_stacked_units(spec)
        units = [*groups, *cells]
    else:
        units = build_cells(spec)
    print(
        f"[ab-batch] {position}: spec={spec_dotted} run_id={run_id} "
        f"variants={list(spec.variants)} seeds={spec.seeds} stacked={stacked} "
        f"epochs={stacked_epochs} -> {len(units)} units",
        flush=True,
    )

    failures = 0
    for i, work in enumerate(units, 1):
        # Partial groups cannot be spliced. Resume only if every member landed.
        keys = (
            {Cell(work.position, work.variant, seed).key for seed in work.seeds}
            if isinstance(work, Group)
            else {work.key}
        )
        prefix = f"[ab-batch] {i}/{len(units)} {work.key}"
        if keys <= done:
            print(f"{prefix}: resume-skip", flush=True)
            continue
        print(f"{prefix}: running", flush=True)
        t0 = time.time()
        results = run_unit(spec, work, data_dir, stacked_epochs)
        elapsed = round(time.time() - t0, 1)
        for row in results:
            row["elapsed_sec"] = elapsed
            row["provenance"] = provenance
            if not row["ok"]:
                failures += 1
            key = cell_result_key(
                s3_prefix, run_id, Cell(work.position, work.variant, row["seed"]).key
            )
            _upload_result(s3, bucket, key, row)
            tag = "ok" if row["ok"] else "FAILED"
            print(f"{prefix} {tag} in {elapsed}s -> s3://{bucket}/{key}", flush=True)

    print(f"[ab-batch] {position}: done, {failures} cell failure(s)", flush=True)
    if failures:
        raise SystemExit(f"[ab-batch] {position}: {failures} cell(s) failed; results are in S3")
