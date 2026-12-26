"""One-shot Batch worker defaults and per-attempt CloudWatch resource records."""

import contextlib
import json
import math
import os

from src.shared import shared_prepared
from src.tuning.resource_probe import ResourceProbe


def record_gpu_samples(record, path):
    """Collect device-wide samples across epochs despite PyTorch peak resets."""
    if record is None:
        return
    try:
        from src.scripts.analyze_gpu_profile import _read_profile_csv

        samples = _read_profile_csv(path)
        util = [v for v in samples["util_gpu"] if math.isfinite(v)]
        memory = [v for v in samples["mem_used_gb"] if math.isfinite(v)]
        record["gpu_samples"] = len(util)
        if util:
            record["gpu_util_avg_pct"] = round(sum(util) / len(util), 2)
            record["gpu_util_peak_pct"] = max(util)
        if memory:
            record["gpu_device_peak_mib"] = round(max(memory) * 1024)
    except Exception:  # noqa: BLE001 — telemetry may never fail a job
        record["gpu_profile_unavailable"] = True


@contextlib.contextmanager
def batch_execution(args):
    """Measure preflight through upload, including failed attempts.

    An ordinary Batch training container has no second reader for its
    prepared-feature pickle or split Feather files. Keep the input stability
    checks in the pipeline. Persistent EC2, tuning and diagnostics retain
    their cache policy, and explicit container overrides take precedence.
    """
    job_id = os.environ.get("AWS_BATCH_JOB_ID")
    if not job_id or args.mode != "train" or args.ablation or args.dry_run:
        yield None
        return

    record = {
        "event": "batch_resources",
        "job_id": job_id,
        "attempt": os.environ.get("AWS_BATCH_JOB_ATTEMPT"),
        "build_plan_id": os.environ.get("FF_BUILD_PLAN_ID"),
        "position": args.position,
        "branch": args.branch,
        "status": "failed",
    }
    defaults = {}
    if args.branch != "merge":
        for name in ("FF_FEATURE_CACHE_DISABLE", "FF_FEATHER_CACHE_DISABLE"):
            if name not in os.environ:
                defaults[name] = "1"
            record[name.lower()] = os.environ.get(name, "1") == "1"
    # An OOM kill or Spot interruption can prevent the final record entirely.
    with contextlib.suppress(OSError, ValueError):
        print(
            json.dumps({**record, "event": "batch_resources_start", "status": "started"}),
            flush=True,
        )
    os.environ.update(defaults)
    probe = None
    try:
        try:
            # Even a rejected image must emit a report, without initializing
            # CUDA or disturbing the trainer's allocator counters at preflight.
            probe = ResourceProbe(reset_gpu_peak=False).start()
        except Exception:  # noqa: BLE001
            record["probe_error"] = "start"
        yield record
        record["status"] = "succeeded"
    finally:
        # A preflight failure can precede the first (consuming) pipeline call.
        shared_prepared.clear_handoff()
        for name in defaults:
            os.environ.pop(name, None)
        if probe is not None:
            try:
                record.update(probe.stop())
            except Exception:  # noqa: BLE001
                record["probe_error"] = "stop"
        with contextlib.suppress(OSError, TypeError, ValueError):
            print(json.dumps(record, allow_nan=False), flush=True)
