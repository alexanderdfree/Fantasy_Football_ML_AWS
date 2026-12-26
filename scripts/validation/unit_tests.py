#!/usr/bin/env python3
"""Stdlib parallel pytest shard runner with AST serial/deadline lane separation.

Launches duration-balanced file shards as independent pytest processes (passing
``-n 0`` to override inner xdist so each process runs deterministically with
bounded native BLAS/OpenMP/Polars threads), runs ``exclusive`` / ``deadline``
tests in a post-parallel serial lane, and updates a local rolling 3-run median
JUnit duration cache under ``.cache/shard_weights_<suite>.json``.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests import file_shards  # noqa: E402

MIN_TARGETED_SHARD_SECONDS = 8.0
_THREAD_POOL_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "POLARS_MAX_THREADS",
    "LGBM_N_JOBS",
)


def host_worker_capacity() -> int:
    cpus = os.cpu_count() or 2
    return max(1, min(cpus, 6))


def bounded_env(base: Mapping[str, str], *, threads: int = 1) -> dict[str, str]:
    env = dict(base)
    value = str(max(1, threads))
    for var in _THREAD_POOL_VARS:
        env[var] = value
    return env


def stop_child_group(process: subprocess.Popen[Any], *, grace_s: float = 3.0) -> None:
    if process.poll() is not None:
        return
    with suppress(OSError):
        if os.name != "nt":
            os.killpg(process.pid, signal.SIGTERM)
        else:  # pragma: no cover
            process.terminate()
    deadline = time.monotonic() + grace_s
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    if process.poll() is None:
        with suppress(OSError):
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGKILL)
            else:  # pragma: no cover
                process.kill()


def _local_weights_cache_path(suite: str) -> Path | None:
    override = os.environ.get("FF_SHARD_WEIGHTS_CACHE")
    if override is not None:
        return Path(override).expanduser().resolve() if override.strip() else None
    if "PYTEST_CURRENT_TEST" in os.environ:
        return None
    return ROOT / ".cache" / f"shard_weights_{suite}.json"


def _parse_jobs(value: str) -> int | str:
    if value == "auto":
        return "auto"
    if re.fullmatch(r"[0-9]+", value) and int(value) >= 1:
        return int(value)
    raise argparse.ArgumentTypeError(f"--jobs must be auto or a positive integer, got {value!r}")


def _shard_summary(log_path: Path) -> str:
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in reversed(lines):
        stripped = line.strip()
        if stripped.startswith("=") and stripped.endswith("=") and " in " in stripped:
            return stripped.strip("= ")
    return "no pytest summary"


def _resolve_tests(
    parser: argparse.ArgumentParser, entries: list[str], all_files: list[str]
) -> list[str]:
    if not entries:
        return all_files
    resolved_root = ROOT.resolve()
    all_files_set = set(all_files)
    selected: set[str] = set()
    for entry in entries:
        if not entry.strip():
            parser.error("empty test selector")
        for token in entry.split():
            file_part, separator, node_suffix = token.partition("::")
            target = (resolved_root / file_part).resolve()
            if not target.is_relative_to(resolved_root):
                parser.error(f"test path is outside repository: {token}")
            relative_path = target.relative_to(resolved_root).as_posix()
            if separator or target.is_file():
                if not target.is_file() or relative_path not in all_files_set:
                    parser.error(f"not a collected test file: {token}")
                if separator and not node_suffix:
                    parser.error(f"empty test nodeid suffix: {token}")
                selected.add(relative_path + separator + node_suffix)
            elif target.is_dir():
                matched = [
                    name for name in all_files if (resolved_root / name).is_relative_to(target)
                ]
                if not matched:
                    parser.error(f"no test files found under directory: {token}")
                selected.update(matched)
            else:
                parser.error(f"test path not found: {token}")
    return sorted(selected)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("unit", "all"), default="unit")
    parser.add_argument("--scope", choices=file_shards.SCOPES, default="all")
    parser.add_argument("--jobs", type=_parse_jobs, default="auto")
    parser.add_argument("--tests", action="append", default=[])
    for flag in ("--junit-dir", "--cov-dir", "--weights-file"):
        parser.add_argument(flag, type=Path.cwd().joinpath)
    args = parser.parse_args(argv)

    all_files = file_shards.suite_files(ROOT, scope=args.scope)
    selected = _resolve_tests(parser, args.tests, all_files)
    if not selected:
        print("no test files selected", flush=True)
        return 0

    weights_source = (
        args.weights_file if args.weights_file is not None else file_shards.SHARD_WEIGHTS_PATH
    )
    base_weights = (
        file_shards.load_weights(weights_source)
        if (args.weights_file is not None or weights_source.is_file())
        else {}
    )
    cache_path = _local_weights_cache_path(args.suite) if args.weights_file is None else None
    weights = (
        file_shards.overlay_history(base_weights, file_shards.load_history(cache_path), all_files)
        if cache_path is not None
        else base_weights
    )
    requested_jobs = host_worker_capacity() if args.jobs == "auto" else int(args.jobs)

    lanes = file_shards.lane_files(ROOT, selected)
    parallel_weights, _ = file_shards.split_lane_weights(weights, lanes)
    serial_files = lanes.serial
    parallel_files = [name for name in selected if name not in lanes.serial_only]
    jobs = min(requested_jobs, len(parallel_files))
    if args.tests and args.jobs == "auto" and jobs > 1:
        default_w = statistics.fmean(parallel_weights.values()) if parallel_weights else 0.0
        est_s = sum(
            parallel_weights.get(name.partition("::")[0], default_w) + file_shards.FILE_OVERHEAD_S
            for name in parallel_files
        )
        jobs = min(jobs, max(1, math.ceil(est_s / MIN_TARGETED_SHARD_SECONDS)))
    shards = file_shards.partition(parallel_files, parallel_weights, jobs) if jobs else []

    for directory in (args.junit_dir, args.cov_dir):
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    temp_root = Path(tempfile.mkdtemp(prefix="ff-u-"))
    record_local = cache_path is not None and not os.environ.get("PYTEST_ADDOPTS", "").strip()
    effective_junit_dir = (
        args.junit_dir
        if args.junit_dir is not None
        else (temp_root / "junit" if record_local else None)
    )
    if effective_junit_dir is not None:
        effective_junit_dir.mkdir(parents=True, exist_ok=True)

    processes: list[subprocess.Popen[Any]] = []
    outcomes: list[tuple[str, int, Path]] = []
    started = time.monotonic()

    def spawn_worker(
        label: str, lane: str, files: list[str]
    ) -> tuple[str, Path, subprocess.Popen[Any]]:
        worker_tmp = temp_root / label
        worker_tmp.mkdir()
        log_path = temp_root / f"{label}.log"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-n",
            "0",
            "-p",
            "tests.shard_plugin",
            f"--lane={lane}",
            "-p",
            "no:cacheprovider",
            f"--basetemp={worker_tmp / 'bt'}",
        ]
        if args.suite == "unit":
            command.extend(["-m", "unit"])
        if effective_junit_dir is not None:
            command.extend(
                [
                    f"--junitxml={effective_junit_dir / f'{label}.xml'}",
                    "-o",
                    "junit_family=xunit1",
                    "-o",
                    "junit_duration_report=total",
                ]
            )
        if args.cov_dir is not None:
            command.extend(["--cov=src", "--cov-report="])
        command.extend(files)

        env = bounded_env(os.environ, threads=1)
        env["TMPDIR"] = str(worker_tmp)
        env["PYTHONPATH"] = str(ROOT)
        if args.cov_dir is not None:
            env["COVERAGE_FILE"] = str(args.cov_dir / f".coverage.{label}")
        with log_path.open("wb") as stream:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt",
            )
        processes.append(process)
        return label, log_path, process

    def run_batch(queue: Iterable[tuple[str, str, list[str]]], max_active: int) -> None:
        pending = list(queue)
        active: list[tuple[str, Path, subprocess.Popen[Any]]] = []
        while pending or active:
            while pending and len(active) < max_active:
                lane, label, files = pending.pop(0)
                active.append(spawn_worker(label, lane, files))
            finished = False
            for item in list(active):
                label, log_path, proc = item
                if proc.poll() is not None:
                    code = proc.wait()
                    outcomes.append((label, code, log_path))
                    print(f"{label}: exit {code}, {_shard_summary(log_path)}", flush=True)
                    active.remove(item)
                    finished = True
            if active and not finished:
                time.sleep(0.05)

    try:
        parallel_jobs = [("parallel", f"p{i}", shard) for i, shard in enumerate(shards, 1)]
        run_batch(parallel_jobs, max(1, requested_jobs))
        if serial_files:
            run_batch([("serial", "serial", serial_files)], 1)

        if record_local and cache_path is not None and effective_junit_dir is not None:
            passed_reports = [
                effective_junit_dir / f"{label}.xml" for label, code, _ in outcomes if code == 0
            ]
            clean, failed_files, _ = file_shards.junit_report_timings(passed_reports)
            updates = {k: v for k, v in clean.items() if k not in failed_files}
            if updates:
                with suppress(OSError):
                    file_shards.update_history_cache(cache_path, updates)

        # pytest exit code 5 means "no tests collected" (e.g. a file with only integration tests under -m unit).
        failed = [(lbl, code, log) for lbl, code, log in outcomes if code not in (0, 5)]
        for lbl, code, log_path in failed:
            print(f"--- {lbl} failed (exit {code}) ---", flush=True)
            sys.stdout.write(log_path.read_text(encoding="utf-8", errors="replace"))
            sys.stdout.flush()
        elapsed = time.monotonic() - started
        trailing = " + serial lane" if serial_files else ""
        print(f"completed {len(shards)} parallel shard(s){trailing} in {elapsed:.1f}s", flush=True)
        return failed[0][1] if failed else 0
    except BaseException:
        for process in processes:
            stop_child_group(process, grace_s=3.0)
        raise
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
