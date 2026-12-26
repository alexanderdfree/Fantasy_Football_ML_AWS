"""Compare Ridge principal-component counts using production position loaders.

Each job fits Ridge independently on both development origins with the
full set of schedule and position features. The legacy val_ and test_ prefixes
denote the first and second development score years. Rank candidates that
improve RMSE in both years by their equally weighted mean paired change.

Run with bounded BLAS threads because alpha selection already parallelizes the
solves. Check split provenance in agent-guides/environment.md before fitting.
The default positions follow the QB/TE collinearity investigation in TODO.md.

Usage::

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
      python -m src.tuning.ablate_ridge_pca --positions QB TE
    # dry-run to see the plan:
    python -m src.tuning.ablate_ridge_pca --dry-run
    # custom pca grid via variants:
    python -m src.tuning.ablate_ridge_pca --positions TE --variants none,pca80,pca60,pca40
"""

from __future__ import annotations

import copy
from typing import Any

from src.config import DEVELOPMENT_SEASONS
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

ABLATION_NAME = "ridge_pca"
DEFAULT_POSITIONS = ("QB", "TE")
BASELINE_VARIANT = "none"

# Default pca_n values to sweep (None = no-PCA baseline, always first). Chosen
# around the audit's hypothetical-PCA recommendation (~53-56 components @ 99%
# variance for QB/TE) plus a spread of more aggressive truncations.
# Variant keys encode pca_n: "none" -> None, "pcaN" -> N.
VARIANTS: dict[str, int | None] = {
    "none": None,
    "pca80": 80,
    "pca60": 60,
    "pca55": 55,
    "pca50": 50,
    "pca40": 40,
    "pca30": 30,
    "pca20": 20,
}


def _make_cfg(
    base_cfg: dict[str, Any],
    pca_n: int | None,
) -> dict[str, Any]:
    """Return a deep-copied Ridge-only config with ``ridge_pca_components`` set.

    PCA feeds ONLY the Ridge path. Disabling NN/attention/LightGBM
    makes the A/B exact (byte-identical Ridge feature matrix) and GPU-free.
    """
    cfg = copy.deepcopy(base_cfg)
    cfg["train_base_nn"] = False
    cfg["train_attention_nn"] = False
    cfg["train_lightgbm"] = False
    cfg["train_ridge"] = True
    cfg["ridge_pca_components"] = pca_n
    return cfg


def _execute_ridge_pca_job(job: AblationJob) -> dict[str, Any]:
    """Execute one (position, seed, pca_n) job.

    The two scores come from independent development origins.
    """
    base_cfg = job.base_cfg
    pca_n = VARIANTS[job.variant]
    metrics = {"pca_n": pca_n}
    times = []
    for split, year in zip(("val", "test"), DEVELOPMENT_SEASONS, strict=True):
        run_fn = get_runner(job.position, origin=year)
        result = run_fn(seed=job.seed, config=_make_cfg(base_cfg, pca_n))
        total = (result.get("ridge_metrics") or {}).get("total")
        if not total:
            raise RuntimeError(f"{job.position}: missing Ridge metrics for development year {year}")
        for metric in ("rmse", "mae"):
            metrics[f"{split}_{metric}"] = float(total[metric])
        seconds = (result.get("phase_seconds") or {}).get("ridge_train")
        if seconds is not None:
            times.append(float(seconds))
    timings = {"ridge_train_sec": sum(times) if len(times) == len(DEVELOPMENT_SEASONS) else None}
    metadata = {"variant_label": f"pca_n={pca_n}"}
    metadata["evaluation_split"] = {"role": "development", "seasons": DEVELOPMENT_SEASONS}
    metadata["pca_n"] = pca_n
    return {"metrics": metrics, "timings": timings, "metadata": metadata}


def summarize_results(
    results: list[AblationResult],
    *,
    variants: list[str],
) -> dict[str, Any]:
    """Build a decision summary keyed by position.

    A consistent improver beats the no-PCA baseline on paired mean RMSE
    in both development seasons. Older MAE-only archives retain their
    original decision metric.
    """
    experiment_results = [
        result for result in results if result.metadata.get("run_kind") == "experiment"
    ]
    positions = sorted({result.position for result in experiment_results})
    summary: dict[str, Any] = {}

    for position in positions:
        has_rmse = all(
            "val_rmse" in r.metrics and "test_rmse" in r.metrics
            for r in experiment_results
            if r.position == position and r.error is None
        )
        metrics = ("rmse", "mae") if has_rmse else ("mae",)
        metric = metrics[0]
        pos_summary: dict[str, Any] = {
            "primary_metric": metric,
            "variants": {},
            "consistent_improvers": [],
            "recommendation": None,
        }

        for variant_key in variants:
            rows = [
                r
                for r in experiment_results
                if r.position == position and r.variant == variant_key and r.error is None
            ]
            stats = {
                f"{split}_{key}": mean_std([float(r.metrics[f"{split}_{key}"]) for r in rows])
                for split in ("val", "test")
                for key in metrics
            }
            pca_n = VARIANTS[variant_key]

            val_delta_vals = paired_deltas(
                experiment_results,
                variant=variant_key,
                baseline_variant=BASELINE_VARIANT,
                metric_key=f"val_{metric}",
                position=position,
            )
            test_delta_vals = paired_deltas(
                experiment_results,
                variant=variant_key,
                baseline_variant=BASELINE_VARIANT,
                metric_key=f"test_{metric}",
                position=position,
            )
            val_delta = mean_std(val_delta_vals)
            test_delta = mean_std(test_delta_vals)

            is_baseline = variant_key == BASELINE_VARIANT
            consistent = bool(
                not is_baseline
                and val_delta["mean"] is not None
                and test_delta["mean"] is not None
                and val_delta["mean"] < 0
                and test_delta["mean"] < 0
            )
            pos_summary["variants"][variant_key] = {
                "pca_n": pca_n,
                **stats,
                "val_delta_vs_baseline": val_delta,
                "test_delta_vs_baseline": test_delta,
                "consistent_improver": consistent,
            }
            if consistent:
                pos_summary["consistent_improvers"].append(variant_key)

        # Both years have equal weight, even if their player populations differ.
        improvers = [
            (
                vk,
                sum(
                    pos_summary["variants"][vk][key]["mean"]
                    for key in ("val_delta_vs_baseline", "test_delta_vs_baseline")
                )
                / 2,
            )
            for vk in pos_summary["consistent_improvers"]
        ]
        if improvers:
            best_key, _ = min(improvers, key=lambda x: x[1])
            best_pca_n = VARIANTS[best_key]
            best_rec = pos_summary["variants"][best_key]
            val_d = best_rec["val_delta_vs_baseline"].get("mean")
            test_d = best_rec["test_delta_vs_baseline"].get("mean")
            val_d_str = f"{val_d:+.4f}" if val_d is not None else "n/a"
            test_d_str = f"{test_d:+.4f}" if test_d is not None else "n/a"
            pos_summary["recommendation"] = (
                f"consistent improvers: {[VARIANTS[k] for k in pos_summary['consistent_improvers']]}; "
                f"best paired development {metric.upper()} = pca_n={best_pca_n} "
                f"({DEVELOPMENT_SEASONS[0]} {val_d_str}, {DEVELOPMENT_SEASONS[1]} {test_d_str})"
            )
        else:
            pos_summary["recommendation"] = "NO pca_n beats None in both development seasons."

        summary[position] = pos_summary
    return summary


def print_summary(summary: dict[str, Any], variants: list[str]) -> None:
    print(f"\nRidge-PCR development summary (val/test columns = {DEVELOPMENT_SEASONS})")
    print("=" * 78)
    for position, pos_summary in summary.items():
        metric = pos_summary.get("primary_metric", "mae")
        print(f"\n{'=' * 78}\n=== {position} ===\n{'=' * 78}")
        print(
            f"{'pca_n':>6} {'val_' + metric.upper():>18} {'val_dN':>18} "
            f"{'test_' + metric.upper():>18} {'test_dN':>18} {'improver':>10}"
        )
        print("-" * 96)
        for variant_key in variants:
            rec = pos_summary["variants"].get(variant_key)
            if not rec:
                continue
            pca_n = rec["pca_n"]
            label = "None" if pca_n is None else str(pca_n)

            def format_stat(stat):
                if stat.get("mean") is None:
                    return "n/a"
                return f"{stat['mean']:.4f}±{stat['std']:.4f}"

            val_str = format_stat(rec[f"val_{metric}"])
            test_str = format_stat(rec[f"test_{metric}"])
            vd_mean = rec["val_delta_vs_baseline"].get("mean")
            td_mean = rec["test_delta_vs_baseline"].get("mean")
            vd_str = f"{vd_mean:+.4f}" if vd_mean is not None else ""
            td_str = f"{td_mean:+.4f}" if td_mean is not None else ""
            improver_str = "YES" if rec["consistent_improver"] else ""
            print(
                f"{label:>6} {val_str:>18} {vd_str:>18} {test_str:>18} {td_str:>18} {improver_str:>10}"
            )
        print(f"  -> {pos_summary['recommendation']}")


def main(argv: list[str] | None = None) -> None:
    parser = ablation_parser(
        __doc__.splitlines()[0],
        VARIANTS,
        log_dir=f"logs/ablations/{ABLATION_NAME}",
        positions=DEFAULT_POSITIONS,
        required_baseline=BASELINE_VARIANT,
    )
    args = parser.parse_args(argv)
    jobs = build_jobs(args.positions, args.seeds, args.variants, _execute_ridge_pca_job)
    results = run_experiment(parser, args, jobs)
    if results is None:
        return
    summary = summarize_results(results, variants=args.variants)
    print_summary(summary, variants=args.variants)
    print("\nABLATION_DONE")
    finish_experiment(ABLATION_NAME, args, results, summary=summary)


if __name__ == "__main__":
    main()
