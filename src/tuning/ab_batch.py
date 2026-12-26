"""Batch execution and per-cell checkpointing for A/B and eager ablation jobs.

Both launchers submit one position per job. Preserve each launcher’s environment,
per-seed JSON and prefix. Stacked groups resume only when all members landed.
Failures are reported to the collector and make the job exit nonzero.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
import time
from dataclasses import asdict
from types import ModuleType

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

ENV_MOD = "FF_TUNE_ABLATE_MOD"
ABLATE_RUN_ID = "FF_ABLATE_RUN_ID"
ABLATE_PREFIX = "FF_ABLATE_S3_PREFIX"
ABLATE_SEEDS = "FF_ABLATE_SEEDS"
ABLATE_VARIANTS = "FF_ABLATE_VARIANTS"
DEFAULT_ABLATE_PREFIX = "ablation_runs"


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


def _list_done_cells(s3, bucket: str, s3_prefix: str, run_id: str) -> set[str]:
    """Cell keys whose result JSON already exists under the run prefix —
    completed by a prior Spot attempt; the retry skips them."""
    prefix = f"{s3_prefix.strip('/')}/{run_id}/cells/"
    done: set[str] = set()
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            name = obj["Key"][len(prefix) :]
            if name.endswith(".json"):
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


def load_ablation_module(dotted: str) -> ModuleType:
    """Reject incompatible local-only grids before submitting any paid work."""
    module = importlib.import_module(dotted)
    try:
        inspect.signature(module._build_jobs).bind(position="RB", seeds=[], variants=[])
        inspect.signature(module.print_summary).bind([], [], [])
        if module.BASELINE not in module.VARIANTS or not module.ABLATION_NAME:
            raise ValueError("missing baseline or name")
    except (AttributeError, TypeError, ValueError) as exc:
        raise SystemExit(f"{dotted} is not Batch-runnable: {exc}") from exc
    return module


def selected_variants(module: ModuleType, only: list[str] | None) -> list[str]:
    """Use the same baseline-first grid in the job, manifest and collector."""
    requested = only or list(module.VARIANTS)
    unknown = [name for name in requested if name not in module.VARIANTS]
    if unknown:
        raise SystemExit(f"unknown variant(s) {unknown}; choose from {sorted(module.VARIANTS)}")
    return [module.BASELINE, *(name for name in requested if name != module.BASELINE)]


def run_batch_entry(position: str) -> None:
    """Resolve the grid before data hydration and checkpoint each completed unit."""
    import boto3

    from src.tuning._execution import ensure_data_from_s3

    dotted = os.environ.get(ENV_SPEC, "").strip()
    if dotted:
        run_id = _require_env(ENV_RUN_ID)
        s3_prefix = os.environ.get(ENV_S3_PREFIX, "").strip() or DEFAULT_S3_PREFIX
        os.environ.setdefault("FF_FEATURE_CACHE_DISABLE", "1")
        spec = resolve_spec(
            dotted,
            positions=[position],
            seeds=_split_env_csv(ENV_SEEDS),
            only=_split_env_csv(ENV_ONLY),
        )
        stacked_epochs = int(os.environ.get(ENV_STACKED_EPOCHS) or DEFAULT_STACKED_EPOCHS)
        if os.environ.get(ENV_STACKED, "").strip() == "1":
            groups, cells = build_stacked_units(spec)
            units = [*groups, *cells]
        else:
            units = build_cells(spec)
    elif os.environ.get(ENV_MOD, "").strip():
        from src.tuning.ablation_runner import _run_job, parse_seed_list

        spec = None
        dotted = _require_env(ENV_MOD)
        run_id = _require_env(ABLATE_RUN_ID)
        s3_prefix = os.environ.get(ABLATE_PREFIX, "").strip() or DEFAULT_ABLATE_PREFIX
        module = load_ablation_module(dotted)
        variants = selected_variants(module, _split_env_csv(ABLATE_VARIANTS))
        seeds = parse_seed_list(_require_env(ABLATE_SEEDS))
        units = module._build_jobs(position=position, seeds=seeds, variants=variants)
        os.makedirs(".cache", exist_ok=True)
    else:
        raise SystemExit(f"Set {ENV_SPEC} or {ENV_MOD} for a Batch experiment")

    bucket = _require_env("S3_BUCKET")
    ensure_data_from_s3()
    s3 = boto3.client("s3")
    done = _list_done_cells(s3, bucket, s3_prefix, run_id)
    provenance = _provenance()
    data_dir = os.path.abspath("data")
    print(f"[ab-batch] {position}: {dotted} run_id={run_id} -> {len(units)} units", flush=True)

    failures = 0
    for i, work in enumerate(units, 1):
        if isinstance(work, Group):
            keys = {Cell(work.position, work.variant, seed).key for seed in work.seeds}
            name = work.key
        else:
            name = Cell(work.position, work.variant, work.seed).key
            keys = {name}
        prefix = f"[ab-batch] {i}/{len(units)} {name}"
        if keys <= done:
            print(f"{prefix}: resume-skip", flush=True)
            continue
        print(f"{prefix}: running", flush=True)
        t0 = time.time()
        if spec is None:
            results = [asdict(_run_job(work, None, data_dir))]
        else:
            results = run_unit(spec, work, data_dir, stacked_epochs)
        elapsed = round(time.time() - t0, 1)
        for row in results:
            row["elapsed_sec"] = elapsed
            row["provenance"] = provenance
            ok = not row["error"] if spec is None else row["ok"]
            if not ok:
                failures += 1
            key = cell_result_key(
                s3_prefix, run_id, Cell(work.position, work.variant, row["seed"]).key
            )
            s3.put_object(
                Bucket=bucket,
                Key=key,
                Body=json.dumps(row).encode(),
                ContentType="application/json",
            )
            tag = "ok" if ok else "FAILED"
            print(f"{prefix} {tag} in {elapsed}s -> s3://{bucket}/{key}", flush=True)

    print(f"[ab-batch] {position}: done, {failures} cell failure(s)", flush=True)
    if failures:
        raise SystemExit(f"[ab-batch] {position}: {failures} cell(s) failed; results are in S3")
