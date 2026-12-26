"""Profile uncached feature preparation using production splits and callbacks.

    python -m src.analysis.profile_feature_build RB WR TE -j 3 --output-dir /tmp/features
    python -m pstats /tmp/features/RB.prof

Times include the position's input loader and profiling overhead. Nested
functions overlap. Use fresh production benchmarks for end-to-end timings.
"""

from __future__ import annotations

import argparse
import cProfile
import importlib
import io
import pstats
from pathlib import Path

from src.shared.registry import ALL_POSITIONS, accepts_dataframes, get_config
from src.tuning._execution import run_tasks
from src.tuning.ab_harness import _load_general_splits, resolve_jobs


def _prepare(position, cfg):
    from src.shared.pipeline import _prepare_position_data_uncached

    if accepts_dataframes(position):
        frames = _load_general_splits()
    else:
        runner = importlib.import_module(f"src.{position.lower()}.run_pipeline")
        dataset = runner.provide_dataset(cfg)
        cfg.update(dataset.bindings)
        frames = dataset.frames
    return _prepare_position_data_uncached(position, cfg, *frames)


def _profile(task):
    position, directory = task
    cfg = dict(get_config(position))
    profiler = cProfile.Profile()
    data = profiler.runcall(_prepare, position, cfg)
    if directory:
        profiler.dump_stats(str(directory / f"{position}.prof"))
    output = io.StringIO()
    print(f"{position} · {len(data.train)} training rows", file=output)
    stats = pstats.Stats(profiler, stream=output).sort_stats("cumulative")
    stats.print_stats(r"[/\\]src[/\\].+\.py:", 15)
    return output.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions", nargs="+", choices=ALL_POSITIONS, type=str.upper)
    parser.add_argument("-j", "--jobs", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(pos, args.output_dir) for pos in dict.fromkeys(args.positions)]
    reports = run_tasks(
        tasks,
        _profile,
        max_workers=resolve_jobs(len(tasks), args.jobs),
        on_error=lambda task, exc: RuntimeError(f"{task[0]} preparation failed: {exc}"),
    )
    for report in reports:
        print(report)
    return int(any(isinstance(report, Exception) for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
