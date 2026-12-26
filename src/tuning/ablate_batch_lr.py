"""Batch-size + learning-rate ablation for attention NNs.

The driving question is whether attention training can get faster by increasing
batch size without repeating the historical accuracy regression. This harness
holds architecture/loss/features fixed, varies only attention batch size and
the coupled LR/scheduler scale, and reports paired multi-seed RMSE deltas plus
attention training time.

Examples:
    python -m src.tuning.ablate_batch_lr --dry-run
    python -m src.tuning.ablate_batch_lr --positions QB WR --seeds 42,43
    python -m src.tuning.ablate_batch_lr --ridge-sentinel-preflight
"""

from __future__ import annotations

import copy
import math
import os
import statistics
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from typing import Any

from src.shared.registry import get_config
from src.tuning.ablation_runner import (
    AblationJob,
    AblationResult,
    ablation_parser,
    build_jobs,
    finish_experiment,
    mean_std,
    paired_deltas,
    run_experiment,
)
from src.tuning.development import get_runner

ABLATION_NAME = "batch_lr_attention"
BASELINE = "baseline"
SENTINEL_VARIANTS = ("baseline", "b2_lrsqrt")
MAX_BATCH_SIZE = 1024
FP_ERROR_TOLERANCE = 0.02
MIN_SPEEDUP_FOR_RECOMMENDATION = 0.10


@dataclass(frozen=True)
class BatchLrVariant:
    label: str
    batch_multiplier: int
    lr_scale: float


VARIANTS: dict[str, BatchLrVariant] = {
    "baseline": BatchLrVariant("production batch/LR", 1, 1.0),
    "b2_lr1": BatchLrVariant("2x batch, LR unchanged", 2, 1.0),
    "b2_lrsqrt": BatchLrVariant("2x batch, LR sqrt-scaled", 2, math.sqrt(2.0)),
    "b2_lrlin": BatchLrVariant("2x batch, LR linearly scaled", 2, 2.0),
    "b4_lrsqrt": BatchLrVariant("4x batch, LR sqrt-scaled", 4, 2.0),
}


def _scheduler_fields(cfg: dict[str, Any]) -> dict[str, Any]:
    sched_type = cfg.get("scheduler_type")
    keys = ["scheduler_type"]
    if sched_type == "onecycle":
        keys.extend(["onecycle_max_lr", "attn_onecycle_max_lr", "onecycle_pct_start"])
    elif sched_type == "cosine_warm_restarts":
        keys.extend(["cosine_t0", "cosine_t_mult", "cosine_eta_min", "attn_cosine_eta_min"])
    elif sched_type == "plateau":
        keys.extend(["plateau_factor", "plateau_patience"])
    return {key: cfg.get(key) for key in keys if key in cfg}


def _scale_batch(batch_size: int, multiplier: int) -> int:
    return min(int(batch_size) * int(multiplier), MAX_BATCH_SIZE)


def _make_cfg(
    base_cfg: dict[str, Any],
    variant: BatchLrVariant,
    *,
    ridge_sentinel: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a deep-copied config plus run metadata for one variant."""

    cfg = copy.deepcopy(base_cfg)
    base_batch = int(cfg.get("attn_batch_size", cfg["nn_batch_size"]))
    base_lr = float(cfg.get("attn_lr", cfg["nn_lr"]))
    base_scheduler = _scheduler_fields(cfg)

    cfg["attn_batch_size"] = _scale_batch(base_batch, variant.batch_multiplier)
    cfg["attn_lr"] = base_lr * variant.lr_scale

    sched_type = cfg.get("scheduler_type")
    if sched_type == "onecycle" and "onecycle_max_lr" in cfg:
        base_max_lr = cfg.get("attn_onecycle_max_lr", cfg["onecycle_max_lr"])
        cfg["attn_onecycle_max_lr"] = float(base_max_lr) * variant.lr_scale
    elif sched_type == "cosine_warm_restarts" and "cosine_eta_min" in cfg:
        base_eta_min = cfg.get("attn_cosine_eta_min", cfg["cosine_eta_min"])
        cfg["attn_cosine_eta_min"] = float(base_eta_min) * variant.lr_scale

    cfg["train_attention_nn"] = True
    cfg["train_base_nn"] = False
    cfg["train_lightgbm"] = False
    cfg["train_ridge"] = bool(ridge_sentinel)

    metadata = {
        "variant_label": variant.label,
        "batch_multiplier": variant.batch_multiplier,
        "lr_scale": variant.lr_scale,
        "base_attn_batch_size": base_batch,
        "effective_attn_batch_size": cfg["attn_batch_size"],
        "base_attn_lr": base_lr,
        "effective_attn_lr": cfg["attn_lr"],
        "base_scheduler": base_scheduler,
        "effective_scheduler": _scheduler_fields(cfg),
        "ridge_sentinel": bool(ridge_sentinel),
    }
    return cfg, metadata


def _safe_median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _extract_run_payload(
    result: dict[str, Any],
    *,
    targets: list[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    attn = result.get("attn_nn_metrics")
    if not attn or "total" not in attn:
        raise RuntimeError(f"missing attention metrics in result keys: {sorted(result)}")

    attn_history = result.get("attn_history") or {}
    val_losses = [float(v) for v in (attn_history.get("val_loss") or [])]
    epoch_secs = [float(v) for v in (attn_history.get("epoch_sec") or [])]
    peak_mem = [float(v) for v in (attn_history.get("peak_mem_gb") or [])]
    phase_seconds = result.get("phase_seconds") or {}
    ridge = result.get("ridge_metrics") or {}

    metrics = {
        "attn_fp_rmse": float(attn["total"]["rmse"]),
        "attn_target_rmse": {
            target: float(attn[target]["rmse"]) for target in targets if target in attn
        },
        "attn_fp_mae": float(attn["total"]["mae"]),
        "attn_target_mae": {
            target: float(attn[target]["mae"]) for target in targets if target in attn
        },
        "min_attn_val_loss": min(val_losses, default=None),
        "epochs": len(val_losses) or len(epoch_secs),
        "ridge_fp_mae": (
            float(ridge["total"]["mae"]) if isinstance(ridge.get("total"), dict) else None
        ),
    }
    timings = {
        "attn_nn_train_sec": (
            float(phase_seconds["attn_nn_train"])
            if phase_seconds.get("attn_nn_train") is not None
            else None
        ),
        "epoch_sec_median": _safe_median(epoch_secs),
        "epoch_sec_sum": sum(epoch_secs) if epoch_secs else None,
        "peak_mem_gb_max": max(peak_mem, default=None),
    }
    return {"metrics": metrics, "timings": timings, "metadata": metadata}


def _execute_batch_lr_job(job: AblationJob) -> dict[str, Any]:
    variant = VARIANTS[job.variant]
    ridge_sentinel = bool(job.metadata.get("ridge_sentinel", False))
    cfg, run_metadata = _make_cfg(job.base_cfg, variant, ridge_sentinel=ridge_sentinel)
    run_metadata.update(job.metadata)

    run_fn = get_runner(job.position)
    result = run_fn(seed=job.seed, config=cfg)
    return _extract_run_payload(result, targets=cfg["targets"], metadata=run_metadata)


def _prime_feature_cache(position: str, *, log_dir: str | None = None) -> None:
    """Warm seed/variant-independent feature data before process fan-out."""

    base_cfg = get_config(position)
    cfg = copy.deepcopy(base_cfg)
    cfg["train_attention_nn"] = False
    cfg["train_base_nn"] = False
    cfg["train_lightgbm"] = False
    cfg["train_ridge"] = False
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, f"cache_prime_{position.upper()}.log")
        print(f"[cache] priming {position.upper()} feature cache (log: {log_path})")
        with open(log_path, "w") as logf, redirect_stdout(logf), redirect_stderr(logf):
            get_runner(position)(seed=0, config=cfg)
    else:
        print(f"[cache] priming {position.upper()} feature cache before parallel ablation jobs")
        get_runner(position)(seed=0, config=cfg)


def _build_jobs(
    *,
    positions: list[str],
    seeds: list[int],
    variants: list[str],
    ridge_sentinel_preflight: bool,
) -> tuple[list[AblationJob], list[AblationJob]]:
    preflight = []
    if ridge_sentinel_preflight:
        preflight = build_jobs(
            positions,
            seeds[:1],
            SENTINEL_VARIANTS,
            _execute_batch_lr_job,
            run_kind="sentinel_preflight",
            ridge_sentinel=True,
        )
    experiment = build_jobs(positions, seeds, variants, _execute_batch_lr_job, ridge_sentinel=False)
    return preflight, experiment


def ridge_sentinel_by_position(results: list[AblationResult], *, atol: float = 1e-9) -> dict:
    out: dict[str, dict[str, Any]] = {}
    preflight = [r for r in results if r.metadata.get("run_kind") == "sentinel_preflight"]
    positions = sorted({r.position for r in preflight})
    for position in positions:
        rows = [r for r in preflight if r.position == position]
        vals = [
            float(r.metrics["ridge_fp_mae"])
            for r in rows
            if r.error is None and r.metrics.get("ridge_fp_mae") is not None
        ]
        if len(vals) < 2:
            out[position] = {"ok": None, "max_spread": None, "n": len(vals)}
            continue
        spread = max(vals) - min(vals)
        out[position] = {"ok": spread <= atol, "max_spread": spread, "n": len(vals)}
    return out


def _median_timing(
    results: list[AblationResult], position: str, variant: str, key: str
) -> float | None:
    vals = [
        float(r.timings[key])
        for r in results
        if r.position == position
        and r.variant == variant
        and r.error is None
        and r.metadata.get("run_kind") == "experiment"
        and r.timings.get(key) is not None
    ]
    return _safe_median(vals)


def _variant_metric_values(
    results: list[AblationResult], position: str, variant: str, metric_key: str
) -> list[float]:
    vals = []
    for result in results:
        if (
            result.position == position
            and result.variant == variant
            and result.error is None
            and result.metadata.get("run_kind") == "experiment"
        ):
            vals.append(float(result.metrics[metric_key]))
    return vals


def summarize_results(
    results: list[AblationResult],
    *,
    variants: list[str],
    sentinels: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a decision summary keyed by position."""

    experiment_results = [
        result for result in results if result.metadata.get("run_kind") == "experiment"
    ]
    positions = sorted({result.position for result in experiment_results})
    summary: dict[str, Any] = {}
    for position in positions:
        baseline_time = _median_timing(experiment_results, position, BASELINE, "attn_nn_train_sec")
        # A pre-RMSE archive can still be summarized using its original metric.
        has_rmse = all(
            "attn_fp_rmse" in r.metrics
            for r in experiment_results
            if r.position == position and r.error is None
        )
        metrics = ("rmse", "mae") if has_rmse else ("mae",)
        metric = metrics[0]
        metric_key = f"attn_fp_{metric}"
        pos_summary = {
            "primary_metric": metric,
            "sentinel": (sentinels or {}).get(position),
            "variants": {},
            "recommendation": None,
        }
        eligible: list[tuple[str, float]] = []
        for variant in variants:
            values = {
                f"attn_fp_{key}": _variant_metric_values(
                    experiment_results, position, variant, f"attn_fp_{key}"
                )
                for key in metrics
            }
            deltas = (
                [0.0] * len(values[metric_key])
                if variant == BASELINE
                else paired_deltas(
                    experiment_results,
                    variant=variant,
                    baseline_variant=BASELINE,
                    metric_key=metric_key,
                    position=position,
                )
            )
            train_time = _median_timing(experiment_results, position, variant, "attn_nn_train_sec")
            speedup = (
                (baseline_time - train_time) / baseline_time
                if baseline_time and train_time is not None
                else None
            )
            delta_stats = mean_std(deltas)
            mean_delta = delta_stats["mean"]
            std_delta = delta_stats["std"]
            not_clearly_worse = mean_delta is not None and (
                mean_delta <= 0.0 or (std_delta is not None and mean_delta <= std_delta)
            )
            is_eligible = bool(
                variant == BASELINE
                or (
                    mean_delta is not None
                    and mean_delta <= FP_ERROR_TOLERANCE
                    and not_clearly_worse
                )
            )
            rec = {
                **{key: mean_std(vals) for key, vals in values.items()},
                "delta_vs_baseline": delta_stats,
                "attn_nn_train_sec_median": train_time,
                "speedup_vs_baseline": speedup,
                "eligible": is_eligible,
            }
            pos_summary["variants"][variant] = rec
            if variant != BASELINE and is_eligible and speedup is not None:
                eligible.append((variant, speedup))

        eligible.sort(key=lambda item: item[1], reverse=True)
        if eligible and eligible[0][1] >= MIN_SPEEDUP_FOR_RECOMMENDATION:
            variant, speedup = eligible[0]
            if position == "K":
                pos_summary["recommendation"] = (
                    f"{variant} is fastest eligible ({speedup:.1%}), but K requires a separate "
                    "served-model competitiveness check before any production recommendation."
                )
            else:
                pos_summary["recommendation"] = (
                    f"{variant} is fastest eligible ({speedup:.1%} faster than baseline)."
                )
        else:
            pos_summary["recommendation"] = "No eligible variant clears the 10% speedup bar."
        summary[position] = pos_summary
    return summary


def _fmt_stat(stat: dict[str, Any]) -> str:
    if stat.get("n", 0) == 0 or stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean']:.4f}+/-{stat['std']:.4f}"


def print_summary(summary: dict[str, Any], variants: list[str]) -> None:
    print("\nBatch/LR attention ablation summary")
    print("=" * 96)
    for position, pos_summary in summary.items():
        metric = pos_summary.get("primary_metric", "mae")
        metric_key = f"attn_fp_{metric}"
        sentinel = pos_summary.get("sentinel")
        if sentinel:
            print(
                f"\n{position}  ridge sentinel: ok={sentinel['ok']} spread={sentinel['max_spread']}"
            )
        else:
            print(f"\n{position}")
        print(
            f"{'variant':<12} {'attn FP ' + metric.upper():>18} {'delta':>18} "
            f"{'attn train s':>14} {'speedup':>10} {'eligible':>10}"
        )
        print("-" * 90)
        for variant in variants:
            rec = pos_summary["variants"].get(variant)
            if not rec:
                continue
            speedup = rec["speedup_vs_baseline"]
            speedup_text = f"{speedup:.1%}" if speedup is not None else "n/a"
            time_text = (
                f"{rec['attn_nn_train_sec_median']:.1f}"
                if rec["attn_nn_train_sec_median"] is not None
                else "n/a"
            )
            print(
                f"{variant:<12} {_fmt_stat(rec[metric_key]):>18} "
                f"{_fmt_stat(rec['delta_vs_baseline']):>18} {time_text:>14} "
                f"{speedup_text:>10} {str(rec['eligible']):>10}"
            )
        print(f"Recommendation: {pos_summary['recommendation']}")


def main(argv: list[str] | None = None) -> None:
    parser = ablation_parser(
        __doc__,
        VARIANTS,
        log_dir=f"logs/ablations/{ABLATION_NAME}",
        seeds="42,43,44",
        required_baseline=BASELINE,
    )
    parser.add_argument(
        "--ridge-sentinel-preflight",
        action="store_true",
        help="Run one Ridge-enabled baseline/b2_lrsqrt preflight per position",
    )
    args = parser.parse_args(argv)
    preflight, jobs = _build_jobs(
        positions=args.positions,
        seeds=args.seeds,
        variants=args.variants,
        ridge_sentinel_preflight=args.ridge_sentinel_preflight,
    )
    results = run_experiment(
        parser, args, jobs, preflight=preflight, prime_cache=_prime_feature_cache
    )
    if results is None:
        return
    summary = summarize_results(
        results, variants=args.variants, sentinels=ridge_sentinel_by_position(results)
    )
    print_summary(summary, args.variants)
    finish_experiment(
        ABLATION_NAME,
        args,
        results,
        ridge_sentinel_preflight=args.ridge_sentinel_preflight,
        summary=summary,
    )


if __name__ == "__main__":
    main()
