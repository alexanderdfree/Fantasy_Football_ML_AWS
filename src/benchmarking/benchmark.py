"""Benchmark script: runs the QB, RB, WR, TE, K, DST pipelines and prints a comparison table.

By default this autodetects concurrency: on a many-core CUDA box (e.g. the 9950X3D / RTX
5080 dev machine) it fans the requested positions out in parallel via
``src.benchmarking.parallel_train`` — the measured-optimal local regime, since the small
attention NN is GPU launch-bound and stacking processes fills the GPU's idle gaps
(``todo/gpu_launch_bound_levers.md``). On any other host it runs the positions sequentially.
Pass ``-j N`` to cap concurrency or ``--sequential`` to force the in-process loop.

Usage:
    python benchmark.py                          # all 6; parallel on a capable box, else sequential
    python benchmark.py RB                       # run one position (always sequential)
    python benchmark.py -j 3                      # cap concurrency at 3
    python benchmark.py --sequential             # force the in-process sequential loop
    python benchmark.py --note "tuned WR dropout" # annotate the run
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.contracts.api import MODEL_SOURCES
from src.scripts.bench_fingerprint import collect_code_fingerprints
from src.shared.benchmark_utils import (
    append_to_history,
    get_git_hash,
    print_comparison_table,
    print_history_comparison,
    summarize_pipeline_result,
    utc_now_iso,
)
from src.shared.position import Position

RESULTS_FILE = "benchmark_results.json"
HISTORY_DIR = "benchmark_history"


def collect_global_config():
    from src import config

    return {
        "train_seasons": config.TRAIN_SEASONS,
        "val_seasons": config.VAL_SEASONS,
        "test_seasons": config.TEST_SEASONS,
        "development_seasons": config.DEVELOPMENT_SEASONS,
        "retrospective_confirmation_seasons": config.CONFIRMATION_SEASONS,
        "nn_epochs": config.NN_EPOCHS,
        "nn_batch_size": config.NN_BATCH_SIZE,
        "nn_patience": config.NN_PATIENCE,
        "nn_dropout": config.NN_DROPOUT,
        "nn_lr": config.NN_LR,
    }


def collect_pos_config(pos):
    """Record the actual objectives from the registered position configuration."""
    from src.shared.registry import position_config

    cfg = position_config(pos)
    return {
        "lgbm_objective": cfg.lgbm_objective,
        "head_losses": dict(cfg.head_losses),
        "loss_weights": dict(cfg.loss_weights),
    }


def score_single_split(position, *, significance=False):
    """Train and summarize one position identically in-process and in a worker."""
    from src.shared.registry import get_runner
    from src.shared.utils import seed_everything
    from src.training.context import RunContext, use_context

    seed_everything(42)
    with use_context(RunContext.defaults()):
        result = get_runner(position)()
    summary = summarize_pipeline_result(position, result)
    if significance:
        block = _significance_block(result)
        if block is not None:
            summary["significance"] = block
    return summary


def upload_history(local_path: str, *, strict: bool = False) -> None:
    """Mirror the local row to the dashboard. Only CI treats upload errors as fatal."""
    bucket = os.environ.get("FF_MODEL_S3_BUCKET", "").strip()
    if not bucket:
        if not strict:
            print(
                "FF_MODEL_S3_BUCKET unset — skipping cloud sync. "
                "Set it and AWS credentials or pass --no-sync to silence."
            )
        return
    prefix = os.environ.get("FF_MODEL_S3_PREFIX", "models").strip("/")
    key = f"{prefix}/benchmark_history/{os.path.basename(local_path)}"
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or "us-east-1"
    try:
        import boto3

        s3 = boto3.client("s3", region_name=region)
        s3.upload_file(local_path, bucket, key)
        print(f"Uploaded benchmark to s3://{bucket}/{key}")
    except Exception as exc:
        if strict:
            raise
        print(f"WARNING: benchmark S3 sync failed ({exc}); local JSON kept at {local_path}")


def _significance_block(result):
    """Compact within-season bootstrap CI on the best model's RMSE gaps, for history fold-in.

    Schema-safe: the website History tab (``src/serving/benchmark_history.py::_benchmark_row``) and
    ``print_history_comparison`` read only known keys, so this extra ``significance`` key is
    ignored by old readers. Returns None if the result lacks per-row test predictions.
    """
    test_df = result.get("test_df")
    if test_df is None:
        return None
    from src.analysis.significance import (
        compact_significance,
        paired_bootstrap,
        pred_columns_from_test_df,
    )

    pred_cols = pred_columns_from_test_df(test_df)
    if "Ridge" not in pred_cols:
        return None
    boot = paired_bootstrap(test_df, pred_cols, n_boot=2000)
    return compact_significance(boot)


_RO_METRICS = ("rmse", "mae", "bias", "r2", "top12", "top24_lineup_regret")


def _slice_origin(df, test_season, min_train_season=None, *, position=None):
    """Apply the shared calendar to a native regular-season K or D/ST frame."""
    from src.data.split import origin_seasons

    partitions = origin_seasons(test_season, position=position, min_train_season=min_train_season)
    return tuple(df[df["season"].isin(seasons)].copy() for seasons in partitions)


def _rolling_origin_inputs(position):
    """Return ``[(test_season, train_df, val_df, test_df), ...]`` for one position.

    QB/RB/WR/TE re-slice the on-disk splits via ``rolling_origin_folds``; K/DST
    self-load their frame and season-slice it. The second element of the returned
    tuple is the cfg to pass to ``run_pipeline`` for self-loading positions
    (``None`` for dataframe positions, which go through ``get_runner``).
    """
    from src.config import ROLLING_ORIGIN_TEST_SEASONS
    from src.data.split import read_featured_frame, rolling_origin_folds
    from src.shared.registry import accepts_dataframes

    if accepts_dataframes(position):
        full_df = read_featured_frame()
        folds = rolling_origin_folds(full_df)
        origins = [(ROLLING_ORIGIN_TEST_SEASONS[i], tr, va, te) for (i, tr, va, te) in folds]
        return origins, None

    from src.shared.position_data import native_frame_and_config
    from src.shared.registry import get_config

    full_df, cfg = native_frame_and_config(position, get_config(position))
    origins = [
        (ts, *_slice_origin(full_df, ts, position=position)) for ts in ROLLING_ORIGIN_TEST_SEASONS
    ]
    return origins, cfg


def _score_origin(position, train_df, val_df, test_df, cfg, seed=42):
    """Train + score one origin; return its flat ``summarize_pipeline_result`` summary.

    Factored out so the rolling-origin driver's iteration/aggregation can be
    unit-tested by monkeypatching this single call.
    """
    from dataclasses import replace
    from tempfile import TemporaryDirectory

    from src.shared.registry import accepts_dataframes, get_runner
    from src.shared.utils import seed_everything
    from src.training.context import RunContext, use_context

    seed_everything(seed)
    with TemporaryDirectory(prefix=f"ff-origin-{position.lower()}-") as output_root:
        context = replace(RunContext.defaults(seed=seed), output_root=output_root)
        with use_context(context):
            if accepts_dataframes(position):
                result = get_runner(position)(
                    train_df=train_df, val_df=val_df, test_df=test_df, seed=seed
                )
            else:
                from src.shared.pipeline import run_pipeline

                result = run_pipeline(position, cfg, train_df, val_df, test_df, seed)
    summary = summarize_pipeline_result(position, result)
    summary["seed"] = seed
    prepared = getattr(result, "prepared", None)
    if prepared is not None:
        summary["split_counts"] = {
            name: {int(y): int(n) for y, n in frame.groupby("season").size().items()}
            for name, frame in (
                ("train", prepared.train),
                ("validation", prepared.val),
                ("score", prepared.test),
            )
        }
    return summary


def _mean_std(xs):
    import statistics

    # Never average a different set of seasons for each metric.
    if not xs or any(x is None or not math.isfinite(x) for x in xs):
        return None, None
    mean = round(statistics.mean(xs), 4)
    std = round(statistics.stdev(xs), 4) if len(xs) >= 2 else 0.0
    return mean, std


def _season_statistics(rows):
    """Use every season once. Counts describe coverage and never act as weights."""
    aggregate = {}
    for model in MODEL_SOURCES:
        if not all(f"{model}_mae" in row for row in rows):
            continue
        stats = {}
        for metric in _RO_METRICS:
            values = [row.get(f"{model}_{metric}") for row in rows]
            stats[f"{metric}_mean"], stats[f"{metric}_std"] = _mean_std(values)
            if metric in ("mae", "rmse"):
                worst = None
                if stats[f"{metric}_mean"] is not None:
                    worst = rows[values.index(max(values))]["test_season"]
                stats[f"worst_{metric}_season"] = worst
        counts = [row.get(f"{model}_n") for row in rows]
        stats["n"] = sum(counts) if None not in counts else None
        aggregate[model] = stats
    return aggregate


def _origin_role(season):
    """Historical replays alone can never establish a prospective result."""
    from src.config import CONFIRMATION_SEASONS, DEVELOPMENT_SEASONS

    if season in DEVELOPMENT_SEASONS:
        return "development"
    if season in CONFIRMATION_SEASONS:
        return "retrospective_confirmation"
    return "historical_replay"


def _aggregate_rolling_origin(per_origin):
    """Summarize a frozen baseline by origin, phase and across all scored seasons.

    The pooled summary is descriptive. Keep the two phases visible so a
    development result cannot be mistaken for a confirmation experiment.
    """
    from src.contracts.api import SERVED_MODEL
    from src.data.split import origin_seasons

    if not per_origin or len({year for year, _ in per_origin}) != len(per_origin):
        raise ValueError("Rolling reports require distinct scoring seasons")
    position = per_origin[0][1]["position"]
    if any(s["position"] != position for _, s in per_origin):
        raise ValueError("Cannot combine different positions in one rolling report")
    if len({s.get("shared_actual_basis") for _, s in per_origin}) != 1:
        raise ValueError("Cannot combine different scoring definitions in one rolling report")
    served = SERVED_MODEL[position]
    per_origin_rows = []
    for ts, s in sorted(per_origin):
        train, val, _ = origin_seasons(ts, position=position)
        row = {
            "test_season": ts,
            "train_seasons": train,
            "val_seasons": val,
            "role": _origin_role(ts),
            "seed": s.get("seed"),
            "evaluation_record": s.get("evaluation_record"),
            "actual_basis": s.get("shared_actual_basis"),
        }
        if "split_counts" in s:
            counts = s["split_counts"]
            for name, years in (("train", train), ("validation", val), ("score", [ts])):
                # Parallel workers pass these maps through JSON (string keys).
                if sorted(map(int, counts[name])) != years:
                    raise ValueError(f"{position} {ts} missing or unexpected {name} seasons")
            row["split_counts"] = counts
        if "cohorts" in s:
            row["cohorts"] = s["cohorts"]
        row["incomplete_cohorts"] = [
            name
            for name in ("weekly_depth_starters", "elite_top24", "weekly_reference_top24")
            if (s.get("cohorts") or {}).get(name, {}).get("status") != "available"
        ]
        for m in MODEL_SOURCES:
            for suff in (*_RO_METRICS, "n", "n_weeks", "missing"):
                key = f"{m}_{suff}"
                # Keep legacy flat History keys separate from ADR-0024 comparisons.
                # A missing shared total never falls back to the full score.
                source = (
                    f"{m}_shared_{suff}"
                    if "shared_actual_basis" in s and suff in ("mae", "rmse", "r2", "bias")
                    else key
                )
                if source in s:
                    value = s[source]
                    row[key] = value if value is not None and math.isfinite(value) else None
        per_origin_rows.append(row)
    phases = {}
    for role in dict.fromkeys(row["role"] for row in per_origin_rows):
        rows = [row for row in per_origin_rows if row["role"] == role]
        phases[role] = {
            "test_seasons": [row["test_season"] for row in rows],
            "aggregate": _season_statistics(rows),
        }
    return {
        "test_seasons": [row["test_season"] for row in per_origin_rows],
        "n_origins": len(per_origin),
        "served_model": served,
        "incomplete_served_seasons": [
            row["test_season"]
            for row in per_origin_rows
            if row.get(f"{served}_rmse") is None
            or row.get(f"{served}_mae") is None
            or not row.get(f"{served}_n")
            or row.get(f"{served}_missing") != 0
            or row.get(f"{served}_n_weeks") != (18 if row["test_season"] >= 2021 else 17)
            or row.get("cohorts", {}).get("all", {}).get("actual_rows_unavailable", 0) > 0
        ],
        "weighting": "equal_season",
        "prospective": False,
        "aggregate": _season_statistics(per_origin_rows),
        "by_role": phases,
        "per_origin": per_origin_rows,
    }


def score_one_origin(position, test_season, seed=42):
    """Train + score a SINGLE rolling origin; return ``(test_season, summary)``.

    The (position × origin) unit the flattened parallel orchestrator dispatches:
    it loads the position's folds, selects the origin whose test season ==
    ``test_season``, and scores just that one. ``run_rolling_origin`` keeps the
    in-process loop (loading the frame once); this is the per-cell entry point so
    a single position's origins can fan out concurrently.
    """
    origins, cfg = _rolling_origin_inputs(position)
    for ts, tr, va, te in origins:
        if ts == test_season:
            return ts, _score_origin(position, tr, va, te, cfg, seed)
    available = [ts for ts, *_ in origins]
    raise ValueError(
        f"score_one_origin: test_season {test_season} is not a rolling origin for "
        f"{position} (have {available})"
    )


def finalize_rolling_origin(position, per_origin):
    """Assemble one position's per-origin summaries into its final benchmark record.

    ``per_origin`` is ``[(test_season, summary), ...]``. Returns the production
    origin's (test == ``TEST_SEASONS[0]``) flat summary augmented with a
    ``rolling_origin`` mean±std block — so a rolling-origin run stays comparable
    to a normal single-split run in the History tab. Same result as the tail of the
    old ``run_rolling_origin``, factored out so the parallel merge can call it after
    gathering per-cell summaries.
    """
    from src.config import TEST_SEASONS

    prod_season = TEST_SEASONS[0]
    final = next((dict(s) for ts, s in per_origin if ts == prod_season), None)
    if final is None or final["position"] != position:
        raise ValueError(f"Missing {position} regression origin {prod_season}")
    final["rolling_origin"] = _aggregate_rolling_origin(per_origin)
    return final


def run_rolling_origin(position):
    """Score all rolling origins for one position; return the production-origin summary
    augmented with a ``rolling_origin`` block.

    The returned dict keeps the flat keys (``ridge_mae`` etc.) of the production
    origin (test == ``TEST_SEASONS[0]``), so a rolling-origin run is comparable to
    a normal single-split run in the History tab; the mean±std lives under
    ``summary["rolling_origin"]``.

    The in-process ``-j 1`` / non-CUDA fallback (and the path tests monkeypatch):
    loads the position's frame ONCE via ``_rolling_origin_inputs`` and loops the
    origins, then defers to ``finalize_rolling_origin`` for the production-origin
    selection + aggregation.
    """
    origins, cfg = _rolling_origin_inputs(position)
    per_origin = []
    for test_season, tr, va, te in origins:
        summary = _score_origin(position, tr, va, te, cfg)
        per_origin.append((test_season, summary))
    return finalize_rolling_origin(position, per_origin)


def _print_rolling_origin_table(summaries):
    def fmt(value):
        return f"{value:.4f}" if value is not None else "—"

    print(f"\n{'=' * 72}")
    print("Historical walk-forward baseline (equal-season mean +/- season SD)")
    print("=" * 72)
    for s in summaries:
        ro = s.get("rolling_origin")
        if not ro:
            continue
        served = ro["served_model"]
        print(f"\n{s['position']} — {ro['n_origins']} seasons, served model {served}")
        for row in ro["per_origin"]:
            incomplete = row["test_season"] in ro["incomplete_served_seasons"]
            n = row.get(f"{served}_n")
            print(
                f"  {row['test_season']} {row['role']:<28} "
                f"RMSE {fmt(row.get(f'{served}_rmse'))}  "
                f"MAE {fmt(row.get(f'{served}_mae'))}  "
                f"bias {fmt(row.get(f'{served}_bias'))}  "
                f"n={n if n is not None else '—'}"
                + ("  [incomplete coverage]" if incomplete else "")
            )
            if row["incomplete_cohorts"]:
                print("    Incomplete cohorts — " + ", ".join(row["incomplete_cohorts"]))
        for model, agg in ro["aggregate"].items():
            print(
                f"    {model:<12} RMSE {fmt(agg['rmse_mean'])} +/- {fmt(agg['rmse_std'])}  "
                f"MAE {fmt(agg['mae_mean'])} +/- {fmt(agg['mae_std'])}  "
                f"worst RMSE season {agg['worst_rmse_season'] or '—'}"
            )
    print("=" * 72)


def _record_and_sync(
    summaries: list[dict],
    positions: list[str],
    note: str,
    no_sync: bool,
    total_wall_sec: float | None = None,
    rolling_origin: bool = False,
    code_fingerprints: dict[str, str] | None = None,
) -> None:
    """Publish one local history entry, omitting partial or stale training evidence."""
    if rolling_origin:
        _print_rolling_origin_table(summaries)
    print_comparison_table(
        summaries, header="Model comparison (historical regression)", show_time=True
    )
    with open(RESULTS_FILE, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\nResults saved to {RESULTS_FILE}")

    git_hash = get_git_hash()
    now = utc_now_iso()
    entry = {
        "run_id": f"{now}_{git_hash}",
        "timestamp": now,
        "git_hash": git_hash,
        "note": note,
        "purpose": "historical_walk_forward" if rolling_origin else "historical_regression",
        "positions": positions,
        "config": {
            "global": collect_global_config(),
            **{p.lower(): collect_pos_config(p) for p in positions},
        },
        "results": summaries,
    }
    if total_wall_sec is not None:
        entry["total_wall_sec"] = total_wall_sec
    if code_fingerprints:
        # Recheck all dispatched positions for mid-run edits, including failed cells.
        if collect_code_fingerprints(code_fingerprints) == code_fingerprints:
            entry["code_fingerprints"] = {p: code_fingerprints[p] for p in positions}
        else:
            print("WARNING: gated code changed during the run; omitting code_fingerprints")
    if rolling_origin:
        entry["mode"] = "rolling_origin"
    written_path = append_to_history(HISTORY_DIR, entry)
    if not no_sync:
        upload_history(written_path)
    print_history_comparison(HISTORY_DIR, summaries, exclude_path=written_path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Benchmark NN pipelines")
    parser.add_argument(
        "positions",
        nargs="*",
        type=lambda p: Position(p.upper()).value,
        default=Position.values(),
        help="Positions to benchmark (e.g. RB QB)",
    )
    parser.add_argument("--note", default="", help="Describe what changed in this run")
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip the S3 mirror of this run (local benchmark_history/ is still written). "
        "Use for throwaway/experimental runs you don't want on the website's History tab.",
    )
    parser.add_argument(
        "--significance",
        action="store_true",
        help="Attach a within-season paired-bootstrap CI on the best model's RMSE gap vs Ridge "
        "and vs the baseline (src/analysis/significance.py). Single-split only.",
    )
    parser.add_argument(
        "--rolling-origin",
        action="store_true",
        help="Historical baseline by development and retrospective confirmation season "
        "(train through T-2, validate T-1, score T). Reports equal-season RMSE, MAE, "
        "bias, ranking and coverage. The default single split is a regression check.",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help="Max positions to train concurrently. Default: autodetect — all positions on a "
        "many-core CUDA box (the measured-optimal regime, see todo/gpu_launch_bound_levers.md), "
        "else sequential. Reuses the parallel runner (src/benchmarking/parallel_train.py).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the run plan (core-pool layout + dispatch order) and launch nothing.",
    )
    return parser


def main(argv=None):
    from src.benchmarking import parallel_train
    from src.config import ROLLING_ORIGIN_TEST_SEASONS

    parser = _build_parser()
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Force the in-process loop (equivalent to -j 1), bypassing autodetect.",
    )
    args = parser.parse_args(argv)
    positions = args.positions

    # A single position can still occupy multiple GPU slots in rolling-origin mode.
    cells = len(positions) * (len(ROLLING_ORIGIN_TEST_SEASONS) if args.rolling_origin else 1)
    jobs = 1 if args.sequential else args.jobs
    if jobs is None:
        jobs = parallel_train._default_jobs(min(cells, len(Position)))
    if jobs > 1 and cells > 1:
        return parallel_train.orchestrate(
            positions,
            jobs,
            args.significance,
            args.note,
            args.no_sync,
            args.dry_run,
            rolling_origin=args.rolling_origin,
        )

    if args.dry_run:
        print(f"[dry-run] would run sequentially (-j 1): {positions}")
        return 0

    # Fingerprint the code BEFORE training so a mid-run edit can't be
    # laundered into benchmark evidence for code that never trained.
    code_fps = collect_code_fingerprints(positions)

    summaries = []
    for pos in positions:
        t0 = time.time()
        mode = "ROLLING-ORIGIN" if args.rolling_origin else "SINGLE-SPLIT"
        print(f"\n{'#' * 60}")
        print(f"# BENCHMARKING {pos} ({mode})")
        print(f"{'#' * 60}")
        if args.rolling_origin:
            s = run_rolling_origin(pos)
        else:
            s = score_single_split(pos, significance=args.significance)
        elapsed = time.time() - t0
        s["elapsed_sec"] = round(elapsed, 1)
        summaries.append(s)
        print(f"\n  [{pos}] Completed in {elapsed:.1f}s")

    _record_and_sync(
        summaries,
        positions,
        args.note,
        args.no_sync,
        rolling_origin=args.rolling_origin,
        code_fingerprints=code_fps,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
