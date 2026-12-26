"""Measure concurrent production positions on one isolated Linux NVIDIA GPU.

    python -m src.analysis.benchmark_gpu_packing --dry-run
    python -m src.analysis.benchmark_gpu_packing --positions RB --seeds 42 --widths 1 --output /tmp/one
    python -m src.analysis.benchmark_gpu_packing --output /tmp/packed

Run against a release materialized by python -m src.data.release. Both the
raw release marker and split seal must match every input file. Default to
the split NN workload.
Use --branch full to include Ridge and LightGBM in every arm. Each pack runs on
the same host in turn, with fresh spawned workers sharing a GPU via NVIDIA MPS.
Width one measures an isolated process without MPS. Summed pack time measures
GPU-seconds on this host. The slowest pack is a projection for parallel hosts,
excluding provisioning, data hydration, merge and publication. Neither is a
measurement of production Batch turnaround. No model or history is published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.shared.position import Position
from src.tuning._execution import isolated_outputs, run_tasks


def _groups(positions, width):
    # Distribute the expensive positions among different hosts.
    hosts = len(positions) // width
    return [positions[i::hosts] for i in range(hosts)]


def _check_mps(width, timeout=60):
    """Validate simultaneous membership. CUDA can silently run outside MPS."""
    deadline = time.monotonic() + timeout
    while True:
        snapshot = subprocess.run(
            ["nvidia-cuda-mps-control"],
            input="ps\n",
            text=True,
            capture_output=True,
            check=False,
            timeout=5,
        )
        # The daemon can reject simultaneous 'ps' commands from clients
        # that attached successfully. Retry inside the membership deadline
        # and never trust output from a command that failed.
        # The same PID namespace hosts the daemon and the spawned clients.
        clients = {
            int(line.split()[0])
            for line in snapshot.stdout.splitlines()
            if line.strip() and line.split()[0].isdigit()
        }
        if snapshot.returncode == 0 and os.getpid() in clients and len(clients) == width:
            return
        if time.monotonic() >= deadline:
            detail = snapshot.stderr.strip() or f"observed {len(clients)}"
            raise RuntimeError(f"Could not verify {width} concurrent MPS clients ({detail})")
        time.sleep(0.1 + (os.getpid() % 7) * 0.02)


def _fit(position, branch, context):
    import pandas as pd

    from src.batch.train import _branch_config
    from src.shared.registry import accepts_dataframes, get_runner
    from src.shared.training import MultiHeadTrainer

    frames = ()
    if accepts_dataframes(position):
        # Match Batch's explicit frame injection. K and DST have native loaders.
        from src.data.release import SPLIT_NAMES

        frames = tuple(pd.read_parquet(context.splits_dir / name) for name in SPLIT_NAMES)
    config = _branch_config(position, branch) if branch == "nn" else None
    captures = []
    train = MultiHeadTrainer.train

    def observed(trainer, *args, **kwargs):
        history = train(trainer, *args, **kwargs)
        # Capture eligibility alone cannot detect a fallback. Observe only
        # after training, once per model, never in the hot path.
        captures.append(
            {
                "trainer": type(trainer).__name__,
                "model": trainer._graphed,
                "step": trainer._graphed_step is not None,
                "optimizer": trainer._graphed_opt is not None,
                "validation": trainer._graphed_val is not None,
                "amp": str(trainer._amp_dtype),
            }
        )
        return history

    with patch.object(MultiHeadTrainer, "train", observed):
        result = get_runner(position)(*frames, seed=context.seed, context=context, config=config)
    execution = result["execution"]
    if not str(execution["device"]).startswith("cuda") or len(captures) != 2:
        raise RuntimeError("Expected fresh base and attention CUDA fits")
    models = ("nn", "attn_nn") if branch == "nn" else ("nn", "attn_nn", "ridge", "lgbm")
    metrics = {
        f"{model}/{target}/{key}": float(values[key])
        for model in models
        for target, values in result[f"{model}_metrics"].items()
        for key in ("mae", "rmse")
    }
    if not all(f"{model}/total/mae" in metrics for model in models) or not all(
        math.isfinite(v) for v in metrics.values()
    ):
        raise ValueError("Missing or non-finite training metrics")
    return {
        "data_id": result["data_id"],
        "execution": execution,
        "captures": captures,
        "metrics": metrics,
        "cohorts": result["cohorts"],
        "phase_seconds": result["phase_seconds"],
    }


def _worker(task):
    position, width, seed, branch, data, log = task
    with log.open("w") as stream, redirect_stdout(stream), redirect_stderr(stream):
        import torch

        from src.data.release import require_cached_sources
        from src.tuning.resource_probe import ResourceProbe

        probe = ResourceProbe().start()
        try:
            torch.empty(1, device="cuda")  # establish a client before querying MPS
            if width > 1:
                _check_mps(width)
            with (
                isolated_outputs(str(data), seed=seed) as ctx,
                require_cached_sources(ctx.raw_root),
            ):
                result = _fit(position, branch, ctx)
                torch.cuda.synchronize()
        finally:
            resources = probe.stop()
        return {"position": position, "ok": True, "resources": resources, **result}


def _run_pack(positions, seed, args, cores):
    from src.batch.train import _start_nvidia_smi_sidecar, _stop_nvidia_smi_sidecar
    from src.scripts.analyze_gpu_profile import _read_profile_csv, _stats
    from src.shared.core_pool import start_coordinator
    from src.tuning.ab_harness import _init_spec_worker
    from src.tuning.tune_nn import _NvidiaMPS

    width = len(positions)
    dest = args.output / f"seed-{seed}" / f"{width}-{'-'.join(positions)}"
    dest.mkdir(parents=True)
    profile = dest / "gpu.csv"
    tasks = [
        (pos, width, seed, args.branch, args.data_root, dest / f"{pos}.log") for pos in positions
    ]
    env = {
        "FF_DEVICE": "cuda",
        "FF_FRESH": "1",
        "FF_FEATURE_CACHE_DISABLE": "1",
        "FF_RESULT_CACHE_BUCKET": "",
        "FF_CACHE_DIR": str(args.data_root / "raw"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    with tempfile.TemporaryDirectory() as tmp:
        if width == 1:
            # Keep the control arm off even a pre-existing default daemon.
            env["CUDA_MPS_PIPE_DIRECTORY"] = tmp
        addr, set_active, stop = start_coordinator(cores, tmp)
        active = width

        def finished(_index, _row):
            nonlocal active
            active -= 1
            set_active(active)

        try:
            set_active(width)
            sidecar = _start_nvidia_smi_sidecar(str(profile))
            if sidecar is None:
                raise RuntimeError("nvidia-smi sampling is required")
            try:
                start = time.monotonic()
                with _NvidiaMPS(enabled=width > 1):
                    rows = run_tasks(
                        tasks,
                        _worker,
                        # The harness executes inline with max_workers=1.
                        # Force spawn even for the lone control task.
                        max_workers=max(2, width),
                        environment=env,
                        initializer=_init_spec_worker,
                        initargs=(cores, 0, addr),
                        on_result=finished,
                        on_error=lambda task, exc: {
                            "position": task[0],
                            "ok": False,
                            "error": repr(exc),
                        },
                    )
                elapsed = time.monotonic() - start
            finally:
                _stop_nvidia_smi_sidecar(sidecar)
        finally:
            stop()
    stats = _stats(_read_profile_csv(profile))
    return {
        "seed": seed,
        "width": width,
        "wall_s": elapsed,
        "gpu": stats,
        "cells": rows,
        "ok": bool(stats["n_samples"]) and all(row["ok"] for row in rows),
    }


def _cohort_identity(pos, cohorts):
    """Compare selection, truth and coverage, never the predictions being tested."""
    from src.shared.evaluation_cohorts import build_cohorts

    # The canonical empty result names every mandatory cohort, including
    # slices with no members and those whose inputs were unavailable.
    mandatory = build_cohorts(pos, None).keys()
    if not cohorts or not mandatory <= cohorts.keys():
        raise ValueError(f"{pos} missing cohort evidence")
    identity = {}
    for name, entry in cohorts.items():
        status = entry.get("status")
        n, weeks = entry.get("n"), entry.get("n_weeks")
        if status == "unavailable":
            if not entry.get("reason") or n is not None or weeks is not None or entry["models"]:
                raise ValueError(f"{pos} invalid unavailable cohort {name}")
        elif (
            status not in {"available", "partial"}
            or not entry.get("cohort_hash")
            or not isinstance(n, int)
            or not isinstance(weeks, int)
            or not 0 <= weeks <= n
            or bool(n) != bool(weeks)
        ):
            raise ValueError(f"{pos} missing cohort identity for {name}")
        identity[name] = {k: v for k, v in entry.items() if k != "models"}
        # Rankings count qualifying weeks only. Error metrics also record
        # scored and missing forecasts, which can vary at equal cohort size.
        ranking = name == "weekly_actual_top24"
        fields = ("n_weeks",) if ranking else ("n", "n_weeks", "missing")
        coverage = {}
        for model, scores in entry["models"].items():
            if (
                any(not isinstance(scores.get(k), int) or scores[k] < 0 for k in fields)
                or scores["n_weeks"] > weeks
                or (not ranking and scores["n"] + scores["missing"] != n)
            ):
                raise ValueError(f"{pos} invalid cohort coverage for {name}/{model}")
            coverage[model] = {k: scores[k] for k in fields}
        identity[name]["coverage"] = coverage
    return identity


def _summary(packs, args):
    """Compare only like-for-like fresh fits. Preserve paired seed variation."""
    cells = {(p["width"], row["position"], p["seed"]): row for p in packs for row in p["cells"]}
    summary = {}
    for width in args.widths:
        groups = {}
        for seed in args.seeds:
            times = [p["wall_s"] for p in packs if (p["width"], p["seed"]) == (width, seed)]
            groups[seed] = {"gpu_seconds": sum(times), "slowest_pack_s": max(times)}
        comparisons = {}
        incomplete = {}
        for pos in args.positions:
            reference = [cells[1, pos, seed] for seed in args.seeds]
            candidates = [cells[width, pos, seed] for seed in args.seeds]
            first = reference[0]
            identity = _cohort_identity(pos, first.get("cohorts"))
            incomplete[pos] = {
                name: block
                for name, block in identity.items()
                if block["status"] != "available"
                or not block["n"]
                or not block["coverage"]
                or any(
                    counts.get("missing") or counts["n_weeks"] != block["n_weeks"]
                    for counts in block["coverage"].values()
                )
            }
            for row in reference + candidates:
                if (
                    row["data_id"] != first["data_id"]
                    or row["captures"] != first["captures"]
                    or row["metrics"].keys() != first["metrics"].keys()
                ):
                    raise ValueError(f"{pos} input, graph regime or metric set changed")
                if _cohort_identity(pos, row.get("cohorts")) != identity:
                    raise ValueError(f"{pos} cohort availability or population changed")
            comparisons[pos] = {}
            for metric in first["metrics"]:
                base = [r["metrics"][metric] for r in reference]
                deltas = [r["metrics"][metric] - v for r, v in zip(candidates, base, strict=True)]
                comparisons[pos][metric] = {
                    "baseline_mean": statistics.mean(base),
                    "baseline_sd": statistics.stdev(base) if len(base) > 1 else None,
                    "paired_delta_mean": statistics.mean(deltas),
                    "paired_delta_sd": statistics.stdev(deltas) if len(base) > 1 else None,
                    "max_abs_delta": max(map(abs, deltas)),
                }
        summary[width] = {
            "timings": groups,
            "metrics": comparisons,
            "incomplete_cohorts": incomplete,
        }
    return summary


def _preflight(width):
    import torch

    from src.benchmarking.parallel_train import physical_cores
    from src.shared.platform_detect import detect_platform
    from src.tuning.tune_nn import (
        _cgroup_memory_limit_bytes,
        _is_batch_mps_gpu_linux,
        _ram_safe_n_jobs,
    )

    info = detect_platform()
    model = (info.gpu_name or "").strip().upper().removeprefix("NVIDIA ")
    if (
        not _is_batch_mps_gpu_linux(info)
        or model not in {"L4", "A10G"}
        or torch.cuda.device_count() != 1
    ):
        raise RuntimeError("Use a dedicated native Linux host with one L4 or A10G GPU")
    # nvidia-smi can see devices hidden from PyTorch.
    devices = subprocess.check_output(["nvidia-smi", "-L"], text=True)
    if len(devices.splitlines()) != 1:
        raise RuntimeError("The device-wide sampler requires exactly one visible GPU")
    limit, reason = _ram_safe_n_jobs(width, _cgroup_memory_limit_bytes())
    if limit < width:
        raise RuntimeError(reason)
    available = os.sched_getaffinity(0)
    cores = sorted(set(physical_cores()) & available) or sorted(available)
    return info.summary(), cores


def _verified_release(root):
    """Enforce the materialized release contract before timing any fit."""
    from src.data import release

    raw, splits = root / "raw", root / "splits"
    marker, seal = raw / ".release.json", splits / release.SEAL_NAME
    if not marker.is_file() or not seal.is_file():
        raise ValueError("Missing raw release marker or split seal")
    body = seal.read_bytes()
    release_id = hashlib.sha256(body).hexdigest()
    manifest = json.loads(body)
    if manifest.get("schema_version") != release.SCHEMA_VERSION:
        raise ValueError("Unsupported split seal schema")
    if json.loads(marker.read_bytes()).get("release_id") != release_id:
        raise ValueError("Raw release marker disagrees with split seal")
    # The data producer is a subset of the broader snapshot provenance. Match
    # create_plan's compatibility rule even in an image without a Git checkout.
    expected = release.data_producer_hashes(Path(release.__file__).resolve().parents[2])
    producer = manifest.get("producer")
    if (
        not expected
        or not isinstance(producer, dict)
        or release.producer_fingerprint(expected) != manifest.get("data_producer_sha256")
        or any(producer.get(name) != digest for name, digest in expected.items())
    ):
        raise ValueError("Release producer differs from the executing training code")
    for name in ("FF_DATA_RELEASE", "FF_DATASET_ID"):
        if os.environ.get(name) and os.environ[name] != release_id:
            raise ValueError(f"{name} disagrees with materialized release")
    # Enumerate real paths using the producer's allowlist, never paths
    # supplied by the manifest. Detect missing and extra raw inputs too.
    files = release._input_files(raw, splits)
    if manifest.get("files") != {k: release._record(p) for k, p in files.items()}:
        raise ValueError("Training input files disagree with split seal")
    return release_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--positions",
        nargs="+",
        type=str.upper,
        choices=Position.values(),
        default=["WR", "RB", "TE", "QB", "DST", "K"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--widths", type=int, nargs="+", choices=(1, 2, 3, 6), default=[1, 2, 3, 6])
    parser.add_argument("--branch", choices=("nn", "full"), default="nn")
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if any(len(v) != len(set(v)) for v in (args.positions, args.seeds, args.widths)):
        parser.error("Duplicate positions, seeds or widths")
    if args.widths[0] != 1 or any(len(args.positions) % w for w in args.widths):
        parser.error("Start with width 1 and use widths dividing the position count")
    plan = {width: _groups(args.positions, width) for width in args.widths}
    if args.dry_run:
        print(json.dumps({"packs": plan, "seeds": args.seeds, "branch": args.branch}))
        return 0
    if args.output is None or args.output.exists():
        parser.error("Specify a new --output directory")
    args.data_root = args.data_root.resolve()
    from src.artifacts.source import image_source_sha
    from src.training.context import RunContext
    from src.training.reuse_identity import data_identity

    context = RunContext(output_root=args.output, data_root=args.data_root)
    baseline = data_identity(context)
    release_id = _verified_release(args.data_root)
    platform, cores = _preflight(max(args.widths))
    if data_identity(context) != baseline:
        raise ValueError("Raw inputs or splits changed during preflight")
    args.output.mkdir(parents=True)
    # Check the actual bytes outside timed windows, including raw kick/defense
    # histories. A release marker alone cannot detect modified local inputs.
    report = {
        "platform": platform,
        "cores": cores,
        "source": image_source_sha(),
        "release_id": release_id,
        "data": baseline,
        "branch": args.branch,
        "packs": [],
        "ok": False,
    }
    out = args.output / "report.json"
    for index, seed in enumerate(args.seeds):
        # Rotate arm order across seeds to spread host warm-up effects.
        start = index % len(args.widths)
        for width in args.widths[start:] + args.widths[:start]:
            for positions in plan[width]:
                pack = _run_pack(positions, seed, args, cores)
                report["packs"].append(pack)
                out.write_text(json.dumps(report, allow_nan=False))
                print(f"{seed} {positions} {pack['wall_s']:.2f}s ok={pack['ok']}", flush=True)
                if not pack["ok"]:
                    return 1
                if data_identity(context) != report["data"]:
                    raise ValueError("Raw inputs or splits changed during benchmark")
    report["comparison"] = _summary(report["packs"], args)
    report["ok"] = True  # measurement completion, never a promotion verdict
    out.write_text(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
