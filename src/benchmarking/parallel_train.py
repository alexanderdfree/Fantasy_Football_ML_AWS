"""Parallel local trainer — fan all six positions across the box's physical cores.

The benchmark CLI selects this executor automatically on many-core CUDA hosts.
The standalone command and scripts/train-local-parallel.sh always use subprocesses,
even at -j 1. Each worker leases its share of physical cores for CPU-bound stages,
leaving other workers free to overlap GPU work. Rolling-origin workers score one
position/season each. Only the orchestrator publishes history.
"""

import argparse
import contextlib
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict, deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.benchmarking import benchmark
from src.scripts.bench_fingerprint import collect_code_fingerprints
from src.shared.core_pool import ENV_ADDR, ENV_POS, start_coordinator  # noqa: E402

# Fallback heaviest-first dispatch order, used only when ``benchmark_history`` carries no
# usable per-position ``elapsed_sec`` for ``_history_cost_order`` to derive a measured order
# from. A heuristic — it only seeds the ``-j < N`` dispatch order; the core pool balances
# core counts mid-run regardless of who starts first.
_COST_ORDER = ("WR", "RB", "QB", "TE", "DST", "K")


# --------------------------------------------------------------------------- cores


def physical_cores() -> list[int]:
    """Return one logical CPU id per physical core (first sibling of each core).

    LightGBM/BLAS regress under SMT (see ``scripts/wsl-env.sh``), so we pin to physical
    cores only — 16 on the 9950X3D, not the 32 logical. Falls back to the lower half of
    the logical ids if ``lscpu -p`` isn't parseable.
    """
    try:
        out = subprocess.run(
            ["lscpu", "-p=CPU,CORE"], capture_output=True, text=True, check=True
        ).stdout
        first_cpu_of_core: dict[int, int] = {}
        for line in out.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cpu_s, core_s = line.split(",")[:2]
            core = int(core_s)
            if core not in first_cpu_of_core:
                first_cpu_of_core[core] = int(cpu_s)
        cores = sorted(first_cpu_of_core.values())
        if cores:
            return cores
    except Exception:  # noqa: BLE001 — best-effort; fall through to the heuristic
        pass
    n = os.cpu_count() or 2
    return list(range(max(1, n // 2)))


def _pin_self(cores: list[int]):
    """Return an affinity ``preexec_fn`` only on platforms supporting that API."""
    if not hasattr(os, "sched_setaffinity"):
        return None
    cset = set(cores)

    def _fn():
        # non-Linux or restricted — env thread-caps still bound the fan-out
        with contextlib.suppress(AttributeError, OSError):
            os.sched_setaffinity(0, cset)

    return _fn


def _history_cost_order(history_dir: str = benchmark.HISTORY_DIR) -> list[str] | None:
    """Heaviest-first order from the most recent history entry with per-position timings.

    Reads the newest ``benchmark_history/*.json`` whose ``results`` carry ``elapsed_sec``
    and returns positions sorted slowest-first. ``None`` when no usable entry exists (the
    caller falls back to ``_COST_ORDER``). Parallel-run times are *contended* wall-clock, so
    this is a rough heavy-first signal — but it only seeds dispatch; the pool self-balances.
    """
    try:
        files = sorted(
            glob.glob(os.path.join(history_dir, "*.json")), key=os.path.getmtime, reverse=True
        )
    except OSError:
        return None
    for path in files:
        entry = _read_summary(path)
        results = (entry or {}).get("results")
        if not isinstance(results, list):
            continue
        timed = [
            (r.get("position"), r.get("elapsed_sec"))
            for r in results
            if r.get("position") and isinstance(r.get("elapsed_sec"), int | float)
        ]
        if len(timed) >= 2:
            return [p for p, _ in sorted(timed, key=lambda x: x[1], reverse=True)]
    return None


def _sort_by_cost(positions: list[str]) -> list[str]:
    """Order positions heaviest-first — measured ``elapsed_sec`` if history has it, else
    the static ``_COST_ORDER`` fallback."""
    order = _history_cost_order() or list(_COST_ORDER)
    rank = {p: i for i, p in enumerate(order)}
    return sorted(positions, key=lambda p: rank.get(p, len(order)))


def _default_jobs(n_positions: int) -> int:
    """Auto concurrency: all positions on a many-core CUDA box, else 1 (sequential)."""
    try:
        from src.shared.platform_detect import detect_platform

        plat = detect_platform()
        if plat.backend == "cuda" and (plat.cpu_count or 0) >= 12:
            return n_positions
        print(
            f"[parallel_train] {plat.backend} host with {plat.cpu_count} CPUs — defaulting "
            "to -j 1 (sequential). Pass -j N to force concurrency.",
            file=sys.stderr,
        )
        return 1
    except Exception:  # noqa: BLE001 — detection is best-effort
        return 1


# ----------------------------------------------------------------------- worker


def _run_worker(pos, summary_out, *, significance, origin=None) -> int:
    """Write one cell summary. The orchestrator owns combined results and history."""
    if origin is not None:
        from src.tuning._execution import isolated_outputs

        # Keep relative-path outputs from concurrent folds apart as well.
        with isolated_outputs(os.path.abspath("data"), legacy_cwd=True):
            _, summary = benchmark.score_one_origin(pos, origin)
    else:
        summary = benchmark.score_single_split(pos, significance=significance)
    with open(summary_out, "w") as f:
        json.dump(summary, f, indent=2)
    tag = f"{pos}:{origin}" if origin is not None else pos
    print(f"[{tag}] worker complete — summary -> {summary_out}")
    return 0


# ------------------------------------------------------------------- orchestrator


def _cell_slug(cell_key: str) -> str:
    """Filesystem-safe slug for a cell key (``"RB:2025"`` -> ``"RB-2025"``)."""
    return cell_key.replace(":", "-")


def _launch(cell_key, pos, origin, cores, tmpdir, logdir, significance, pool_addr):
    """Launch one work-unit worker (a position, or a (position × origin) cell).

    ``cell_key`` is the orchestrator's bookkeeping key (``"RB"`` for a single-split
    position, ``"RB:2025"`` for a rolling-origin cell); it names the summary/log files
    so concurrent cells of the SAME position never collide. ``pos`` is the real
    position (passed to ``--worker`` and the core-pool label); ``origin`` (a test
    season string or ``None``) becomes ``--origin`` so the worker scores one origin.
    """
    slug = _cell_slug(cell_key)
    summary_path = os.path.join(tmpdir, f"{slug}.json")
    log_path = os.path.join(logdir, f"local-train-{slug}.log")
    env = dict(os.environ)
    # Each CPU stage leases its thread count from the core pool at runtime (see
    # src/shared/core_pool.py), so we no longer freeze LGBM_N_JOBS/LOKY_MAX_CPU_COUNT per
    # slice — that was immutable post-spawn and stranded freed cores. The worker is pinned
    # to all physical cores at launch (``cores``); the pool narrows affinity per CPU stage.
    # BLAS stays single-threaded so the leased joblib/LightGBM axis owns the fan-out.
    env[ENV_ADDR] = pool_addr
    env[ENV_POS] = cell_key
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env.setdefault(k, "1")
    argv = [
        sys.executable,
        "-m",
        "src.benchmarking.parallel_train",
        "--worker",
        pos,
        "--summary-out",
        summary_path,
    ]
    if significance:
        argv.append("--significance")
    if origin is not None:
        argv += ["--origin", str(origin)]
    # Kept open for the subprocess's lifetime (closed in the orchestrator on exit), so a
    # `with` block can't own it here.
    logf = open(log_path, "w")  # noqa: SIM115
    proc = subprocess.Popen(
        argv, env=env, stdout=logf, stderr=subprocess.STDOUT, preexec_fn=_pin_self(cores)
    )
    return {
        "cell_key": cell_key,
        "pos": pos,
        "origin": origin,
        "proc": proc,
        "cores": cores,
        "summary_path": summary_path,
        "log_path": log_path,
        "logf": logf,
        "t0": time.time(),
    }


def _read_summary(path: str):
    try:
        with open(path) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _build_cells(positions, rolling_origin):
    """Flatten the run into ``[(cell_key, pos, origin), ...]`` work units, heaviest-first.

    Single-split: one cell per position (``origin`` None, ``cell_key == pos``).
    Rolling-origin: one cell per (position × origin) — for each position
    (heaviest-first), its origins in reverse-chronological order so the latest year
    (the heaviest origin, training on the most seasons) dispatches first. The cell key
    is ``f"{pos}:{ts}"`` so concurrent cells of the same position never collide.
    """
    order = _sort_by_cost(positions)
    if not rolling_origin:
        return [(pos, pos, None) for pos in order]
    from src.config import ROLLING_ORIGIN_TEST_SEASONS

    return [
        (f"{pos}:{ts}", pos, ts) for pos in order for ts in reversed(ROLLING_ORIGIN_TEST_SEASONS)
    ]


def orchestrate(positions, jobs, significance, note, no_sync, dry_run, rolling_origin=False) -> int:
    phys = physical_cores()
    cells = _build_cells(positions, rolling_origin)
    cell_keys = [ck for ck, _, _ in cells]
    # Concurrency caps at the cell count: an active cell is one concurrent training run
    # (the core pool's fair-share is over cells, since each is its own GPU+CPU workload).
    jobs = max(1, min(jobs, len(cells)))
    # "6 positions" for a single-split run (one cell per position); "6 positions, 18
    # cells" for a rolling-origin run (each position × origin is its own cell).
    cells_desc = (
        f"{len(positions)} positions, {len(cells)} cells"
        if rolling_origin
        else f"{len(positions)} positions"
    )

    if dry_run:
        first = cell_keys[:jobs]
        from src.shared.core_pool import CoreAllocator

        cap = CoreAllocator.fair_cap(len(phys), jobs)
        print(f"[dry-run] physical cores ({len(phys)}): {phys}")
        print(f"[dry-run] -j {jobs}; {cells_desc}; dispatch order {cell_keys}")
        print(
            f"[dry-run] core pool: each CPU stage leases up to ceil({len(phys)}/active) cores; "
            "the cap widens as cells finish"
        )
        print(f"[dry-run] initial cells {first}, up to {cap} cores per stage")
        if len(cell_keys) > jobs:
            print(f"[dry-run] queued (dispatched as cells finish): {cell_keys[jobs:]}")
        return 0

    # Fingerprint the code BEFORE dispatch so a mid-run edit can't be
    # laundered into benchmark evidence for code that never trained.
    code_fps = collect_code_fingerprints(positions)

    logdir = "logs"
    os.makedirs(logdir, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix="ff-parallel-")
    pool_addr, set_active_count, pool_stop = start_coordinator(phys, tmpdir)
    queue = deque(cells)
    active: OrderedDict = OrderedDict()
    results: dict = {}  # cell_key -> summary | None

    print(
        f"[parallel_train] {cells_desc}, -j {jobs}, "
        f"{len(phys)} physical cores {phys}; core pool {pool_addr}; "
        f"logs -> {logdir}/local-train-<CELL>.log",
        flush=True,
    )

    run_t0 = time.time()
    try:
        while queue or active:
            if queue and len(active) < jobs:
                while queue and len(active) < jobs:
                    cell_key, pos, origin = queue.popleft()
                    active[cell_key] = _launch(
                        cell_key, pos, origin, phys, tmpdir, logdir, significance, pool_addr
                    )
                    print(f"[{cell_key}] launched (pid {active[cell_key]['proc'].pid})", flush=True)
                # Tell the pool how many cells now contend so its per-stage fair-share
                # cap (ceil(cores / active)) is right.
                set_active_count(len(active))

            finished = [ck for ck, info in active.items() if info["proc"].poll() is not None]
            if not finished:
                time.sleep(0.5)
                continue

            for cell_key in finished:
                info = active.pop(cell_key)
                info["logf"].close()
                rc = info["proc"].returncode
                elapsed = time.time() - info["t0"]
                summary = _read_summary(info["summary_path"]) if rc == 0 else None
                if summary is not None:
                    summary.setdefault("elapsed_sec", round(elapsed, 1))
                results[cell_key] = summary
                tag = "ok" if summary is not None else f"FAILED (rc={rc})"
                print(
                    f"[{cell_key}] {tag} in {elapsed:.1f}s  (log: {info['log_path']})", flush=True
                )
            # A finished cell lowers the active count, so survivors' next CPU-stage
            # leases widen — and the next queued cell dispatches into the freed slot.
            set_active_count(len(active))
    finally:
        pool_stop()

    total_wall_sec = round(time.time() - run_t0, 1)
    print(
        f"[parallel_train] total wall-clock: {total_wall_sec}s ({cells_desc}, -j {jobs})",
        flush=True,
    )

    summaries, ordered, failed = _merge_cell_results(positions, cells, results, rolling_origin)
    if not ordered:
        print("[parallel_train] all positions failed — nothing recorded.", file=sys.stderr)
        return 1
    benchmark._record_and_sync(
        summaries,
        ordered,
        note,
        no_sync,
        total_wall_sec,
        rolling_origin=rolling_origin,
        code_fingerprints=code_fps,
    )
    if failed:
        print(f"\n[parallel_train] FAILED positions (not recorded): {failed}", file=sys.stderr)
        for p in failed:
            print(f"  see logs/local-train-{p}*.log", file=sys.stderr)
        return 2
    return 0


def _merge_cell_results(positions, cells, results, rolling_origin):
    """Fold per-cell summaries back into one summary per position.

    Returns ``(summaries, ordered_positions, failed_positions)`` in the ORIGINAL
    ``positions`` order. Single-split: each position is its own cell, so this is a
    straight pass-through. Rolling-origin: gather a position's per-origin summaries
    and call ``finalize_rolling_origin`` — but a position is "complete" (and recorded)
    only when EVERY origin landed; one missing origin fails the whole position rather
    than recording a partial mean±std.
    """
    if not rolling_origin:
        ordered = [p for p in positions if results.get(p) is not None]
        failed = [p for p in positions if results.get(p) is None]
        return [results[p] for p in ordered], ordered, failed

    from src.config import ROLLING_ORIGIN_TEST_SEASONS

    by_cell = {(pos, origin): results.get(ck) for ck, pos, origin in cells}
    summaries, ordered, failed = [], [], []
    for pos in positions:
        per_origin = [
            (ts, by_cell[(pos, ts)])
            for ts in ROLLING_ORIGIN_TEST_SEASONS
            if (pos, ts) in by_cell and by_cell[(pos, ts)] is not None
        ]
        if len(per_origin) == len(ROLLING_ORIGIN_TEST_SEASONS):
            summaries.append(benchmark.finalize_rolling_origin(pos, per_origin))
            ordered.append(pos)
        else:
            failed.append(pos)
    return summaries, ordered, failed


# -------------------------------------------------------------------------- cli


def main(argv=None) -> int:
    parser = benchmark._build_parser()
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--summary-out", help=argparse.SUPPRESS)
    parser.add_argument("--origin", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        return _run_worker(
            args.worker.upper(),
            args.summary_out,
            significance=args.significance,
            origin=args.origin,
        )
    return orchestrate(
        args.positions,
        args.jobs or _default_jobs(len(args.positions)),
        args.significance,
        args.note,
        args.no_sync,
        args.dry_run,
        rolling_origin=args.rolling_origin,
    )


if __name__ == "__main__":
    sys.exit(main())
