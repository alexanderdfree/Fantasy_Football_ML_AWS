"""Local eager ablations share one CLI, grid executor and history format.

Each experiment supplies a worker and its own decision table. Batch also uses
the same job and result types and runs one position's jobs sequentially.
"""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import traceback
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, dataclass, replace
from typing import Any

from src.shared.registry import ALL_POSITIONS, get_config
from src.tuning._execution import isolated_outputs, run_tasks
from src.tuning.development import development_split
from src.tuning.history import append_ablation_run

_THREAD_CAP_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class AblationJob:
    """One seed x variant x position ablation run."""

    position: str
    seed: int
    variant: str
    run_fn: Callable[[AblationJob], dict[str, Any] | AblationResult]
    base_cfg: dict[str, Any]
    metadata: dict[str, Any]
    context_aware: bool = False


@dataclass(frozen=True)
class AblationResult:
    """Normalised output from one ablation job."""

    position: str
    seed: int
    variant: str
    metrics: dict[str, Any]
    timings: dict[str, Any]
    metadata: dict[str, Any]
    error: str | None = None


def parse_seed_list(raw: str) -> list[int]:
    """Parse a comma-separated seed list."""

    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def ablation_parser(
    description: str,
    variants: dict,
    *,
    log_dir: str | None,
    positions=ALL_POSITIONS,
    choices=ALL_POSITIONS,
    seeds="42",
    required_baseline: str | None = None,
) -> argparse.ArgumentParser:
    """Parse shared options before the experiment builds or dispatches jobs."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    if positions is not None:
        parser.add_argument(
            "--positions",
            nargs="+",
            type=str.upper,
            choices=choices,
            default=list(positions),
            help=f"Default: {' '.join(positions)}",
        )

    def selection(raw):
        names = (
            list(variants)
            if not raw.strip() or raw.strip().lower() == "all"
            else [name.strip() for name in raw.split(",") if name.strip()]
        )
        unknown = [name for name in names if name not in variants]
        if unknown or not names:
            raise argparse.ArgumentTypeError(f"choose from {list(variants)}, got {names}")
        if required_baseline and required_baseline not in names:
            raise argparse.ArgumentTypeError(
                f"include baseline {required_baseline!r} for paired deltas"
            )
        return names

    parser.add_argument(
        "--seeds",
        type=parse_seed_list,
        default=seeds,
        help=f"Comma-separated seeds (default: {seeds})",
    )
    parser.add_argument(
        "--variants",
        type=selection,
        default="all",
        help=f"Comma-separated subset of {list(variants)} or all",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without training")
    parser.add_argument(
        "--no-history", action="store_true", help="Skip benchmark_history/ablations/"
    )
    parser.add_argument(
        "--max-workers", default="auto", help="Worker count or auto. Use 1 for clean timings."
    )
    parser.add_argument(
        "--log-dir", default=log_dir, help=f"Per-job log directory (default: {log_dir})"
    )
    return parser


def build_jobs(positions, seeds, variants, run_fn, **metadata) -> list[AblationJob]:
    """Keep production configs separate from the experiment's run metadata."""
    jobs = []
    for position in positions:
        cfg = get_config(position)
        for seed in seeds:
            for variant in variants:
                jobs.append(
                    AblationJob(
                        position,
                        seed,
                        variant,
                        run_fn,
                        cfg,
                        {"run_kind": "experiment", **metadata},
                        context_aware=True,
                    )
                )
    return jobs


def mean_std(values: list[float]) -> dict[str, float | int | None]:
    """Mean/sample-std summary for decision tables."""

    if not values:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": float(statistics.mean(values)),
        "std": float(statistics.stdev(values)) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def fmt_mean_std(values: list[float]) -> str:
    """Format a ``mean±std`` summary string for decision tables."""

    summary = mean_std(values)
    if not summary["n"]:
        return "n/a"
    return f"{summary['mean']:.4f}±{summary['std']:.4f}"


def _metric_value(result: AblationResult, metric_key: str) -> float:
    cur: Any = result.metrics
    for part in metric_key.split("."):
        cur = cur[part]
    return float(cur)


def paired_deltas(
    results: list[AblationResult],
    *,
    variant: str,
    baseline_variant: str,
    metric_key: str,
    position: str | None = None,
) -> list[float]:
    """Per-seed ``variant - baseline`` deltas for a metric."""

    by_key = {
        (result.position, result.seed, result.variant): result
        for result in results
        if result.error is None and (position is None or result.position == position)
    }
    pairs = []
    for pos, seed, var in sorted(by_key):
        if var != variant:
            continue
        baseline = by_key.get((pos, seed, baseline_variant))
        current = by_key[(pos, seed, var)]
        if baseline is not None:
            pairs.append(_metric_value(current, metric_key) - _metric_value(baseline, metric_key))
    return pairs


def format_dry_run_table(jobs: list[AblationJob]) -> str:
    """Return a compact table describing planned jobs."""

    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for job in jobs:
        run_kind = str(job.metadata.get("run_kind", "experiment"))
        key = (job.position, run_kind)
        rec = rows.setdefault(key, {"seeds": set(), "variants": set(), "jobs": 0})
        rec["seeds"].add(job.seed)
        rec["variants"].add(job.variant)
        rec["jobs"] += 1

    lines = [f"Planned ablation jobs: {len(jobs)}"]
    lines.append(f"{'position':<8} {'kind':<20} {'seeds':<18} {'variants':<42} {'jobs':>5}")
    lines.append("-" * 99)
    for (position, run_kind), rec in sorted(rows.items()):
        seed_text = ",".join(str(seed) for seed in sorted(rec["seeds"]))
        variant_text = ",".join(sorted(rec["variants"]))
        lines.append(
            f"{position:<8} {run_kind:<20} {seed_text:<18} {variant_text:<42} {rec['jobs']:>5}"
        )
    return "\n".join(lines)


def _cap_worker_threads(lgbm_n_jobs: int | None = None) -> None:
    for name in _THREAD_CAP_VARS:
        os.environ[name] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = "1"
    # LightGBM has its own ``LGBM_N_JOBS`` (not covered by the BLAS/OMP caps). When fanning
    # out (``max_workers > 1``) each worker must get a bounded share or N workers × an
    # env-set ``LGBM_N_JOBS`` (e.g. 16 via wsl-env.sh) oversubscribes the box — the doc's
    # "physical cores ÷ per-run thread budget" rule. Serial runs leave it untouched so one
    # ablation still uses every core for LightGBM.
    if lgbm_n_jobs is not None:
        os.environ["LGBM_N_JOBS"] = str(max(1, lgbm_n_jobs))


def resolve_max_workers(raw: str | int, *, job_count: int) -> int:
    """Resolve a CLI worker count, sharing the A/B harness's device autodetect.

    ``auto`` delegates to :func:`src.tuning.ab_harness.resolve_jobs` so the ablation
    runner and the A/B harness agree on parallelism on every box: CUDA ⇒ up to 6 jobs
    sharing the one GPU (#670); the 9950X3D CPU box ⇒ one job per physical core (per-worker
    BLAS pinned to 1, never SMT); MPS / small hosts ⇒ serial. ``FF_AB_JOBS`` overrides. An
    explicit integer is honoured (clamped to ``job_count``); ``< 1`` raises.

    Note ``auto`` now **parallelises on CPU too** (it used to stay serial there). A
    timing-sensitive ablation that needs clean per-run wall-clock should pass an explicit
    ``--max-workers 1`` rather than relying on ``auto``.
    """
    from src.tuning.ab_harness import resolve_jobs

    job_count = max(1, int(job_count))
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return resolve_jobs(job_count, None)  # shared autodetect (reads FF_AB_JOBS)
    workers = int(raw)
    if workers < 1:
        raise ValueError("max_workers must be >= 1")
    return resolve_jobs(job_count, workers)


def _error_result(job: AblationJob, exc: BaseException, *, tb: str | None = None) -> AblationResult:
    metadata = dict(job.metadata)
    if tb:
        metadata["traceback"] = tb
    return AblationResult(
        position=job.position,
        seed=job.seed,
        variant=job.variant,
        metrics={},
        timings={},
        metadata=metadata,
        error=f"{type(exc).__name__}: {exc}",
    )


def _coerce_result(job: AblationJob, payload: dict[str, Any] | AblationResult) -> AblationResult:
    if isinstance(payload, AblationResult):
        return payload
    metadata = {**job.metadata, **dict(payload.get("metadata") or {})}
    # Campaign jobs carry their own phase and origin. Only legacy screen
    # jobs use the single-origin development default.
    if metadata.get("run_kind") in ("experiment", "sentinel_preflight"):
        metadata.setdefault("evaluation_split", development_split())
    return AblationResult(
        position=job.position,
        seed=job.seed,
        variant=job.variant,
        metrics=dict(payload.get("metrics") or {}),
        timings=dict(payload.get("timings") or {}),
        metadata=metadata,
        error=payload.get("error"),
    )


def _safe_log_name(job: AblationJob, idx: int) -> str:
    parts = [
        f"{idx:04d}",
        job.position.upper(),
        str(job.seed),
        job.variant,
        str(job.metadata.get("run_kind", "experiment")),
    ]
    return "_".join(part.replace(os.sep, "-") for part in parts) + ".log"


def _with_log_path(result: AblationResult, log_path: str | None) -> AblationResult:
    if not log_path:
        return result
    metadata = dict(result.metadata)
    metadata["log_path"] = log_path
    return replace(result, metadata=metadata)


def _append_error_to_log(log_path: str | None, tb: str) -> None:
    if not log_path:
        return
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a") as logf:
        print("\n=== Job error ===", file=logf)
        print(tb, file=logf)


def _run_job(
    job: AblationJob,
    log_path: str | None = None,
    data_dir: str | None = None,
    lgbm_n_jobs: int | None = None,
) -> AblationResult:
    """Run one job, capturing failures. When ``data_dir`` points at a real ``data/`` dir,
    the job runs output-isolated (``log_path`` must be absolute so the log still lands in
    the orchestrator's log dir, which ``run_grid`` guarantees). ``lgbm_n_jobs`` bounds
    LightGBM's per-worker threads under fan-out (``run_grid`` sets it; ``None`` = serial)."""
    _cap_worker_threads(lgbm_n_jobs)

    def _body() -> AblationResult:
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "w") as logf, redirect_stdout(logf), redirect_stderr(logf):
                return _coerce_result(job, job.run_fn(job))
        return _coerce_result(job, job.run_fn(job))

    try:
        if data_dir and os.path.isdir(data_dir):
            with isolated_outputs(
                data_dir, share_cache=True, legacy_cwd=not job.context_aware, seed=job.seed
            ):
                result = _body()
        else:
            result = _body()
        return _with_log_path(result, log_path)
    except Exception as exc:  # noqa: BLE001 - ablation runners should capture per-job failures
        tb = traceback.format_exc()
        _append_error_to_log(log_path, tb)
        return _with_log_path(_error_result(job, exc, tb=tb), log_path)


def _execute_job_task(task) -> AblationResult:
    return _run_job(*task)


def run_grid(
    jobs: list[AblationJob],
    *,
    max_workers: int = 1,
    preserve_order: bool = True,
    log_dir: str | None = None,
    progress: bool = False,
) -> list[AblationResult]:
    """Adapt eager jobs and their detailed reports to the shared grid executor."""
    log_paths = [
        os.path.abspath(os.path.join(log_dir, _safe_log_name(job, idx))) if log_dir else None
        for idx, job in enumerate(jobs)
    ]
    data_dir = os.path.abspath("data")
    lgbm_n_jobs = None
    if max_workers > 1:
        from src.benchmarking.parallel_train import physical_cores

        lgbm_n_jobs = max(1, len(physical_cores()) // max_workers)
    tasks = [(job, log_paths[i], data_dir, lgbm_n_jobs) for i, job in enumerate(jobs)]

    def failed(task, exc):
        return _with_log_path(_error_result(task[0], exc), task[1])

    def report(index, result):
        if progress:
            job = jobs[index]
            status = "ERROR" if result.error else "ok"
            suffix = f" log={log_paths[index]}" if log_paths[index] else ""
            print(
                f"[ablation] {index + 1}/{len(jobs)} {job.position} "
                f"seed={job.seed} variant={job.variant} {status}{suffix}",
                flush=True,
            )

    return run_tasks(
        tasks,
        _execute_job_task,
        max_workers=max_workers,
        preserve_order=preserve_order,
        on_error=failed,
        on_result=report,
    )


def run_experiment(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    jobs: list[AblationJob],
    *,
    preflight: list[AblationJob] | None = None,
    prime_cache: Callable | None = None,
) -> list[AblationResult] | None:
    """Resolve concurrency once for the plan, execution and history."""
    try:
        workers = resolve_max_workers(args.max_workers, job_count=len(jobs))
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(format_dry_run_table((preflight or []) + jobs))
        print(f"\nExperiment workers: {workers} ({args.max_workers})")
        if args.log_dir:
            print(f"Job logs: {args.log_dir}")
        return None

    args.max_workers = workers
    results = []
    if preflight:
        print("\nRunning Ridge sentinel preflight serially...")
        results = run_grid(preflight, max_workers=1, log_dir=args.log_dir, progress=True)
    if workers > 1 and prime_cache:
        for position in args.positions:
            prime_cache(position, log_dir=args.log_dir)
    results.extend(run_grid(jobs, max_workers=workers, log_dir=args.log_dir, progress=True))
    return results


def finish_experiment(
    name: str, args: argparse.Namespace, results: list[AblationResult], **metadata
):
    """Record successes and errors, then propagate any cell failure to the CLI."""
    if not args.no_history:
        entry = {
            "results": [asdict(result) for result in results],
            "seeds": args.seeds,
            "max_workers": args.max_workers,
            **metadata,
        }
        if args.log_dir:
            entry["log_dir"] = args.log_dir
        if hasattr(args, "position"):
            entry.update(position=args.position, variants_run=args.variants)
        else:
            entry.update(positions=args.positions, variants=args.variants)
        append_ablation_run(name, entry)

    failures = [result for result in results if result.error]
    for result in failures:
        print(
            f"ERROR {result.position} seed={result.seed} variant={result.variant}: {result.error}",
            file=sys.stderr,
        )
    if failures:
        raise SystemExit(1)
