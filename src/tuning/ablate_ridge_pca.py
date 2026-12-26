"""Compare Ridge principal-component counts using production position loaders.

Each job fits Ridge on the training split, with the full set of schedule and
position features. It evaluates both validation and test seasons, including
history features computed across split boundaries. A recommendation requires
lower MAE on both seasons against the no-PCA baseline.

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
import functools
from typing import Any

from src.shared.position_data import load_position_frames
from src.shared.registry import get_runner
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

    Evaluates Ridge on BOTH holdout frames — val-as-2024-test and the real 2025
    test — and stores both MAEs in ``metrics`` so the decision table can apply
    the consistent-improver rule without needing a second job.
    """
    base_cfg = job.base_cfg
    pca_n = VARIANTS[job.variant]
    if job.position in ("K", "DST"):
        from src.shared.pipeline import run_pipeline
        from src.shared.position_data import prepare_native_ablation

        (train, val, test), native_cfg = prepare_native_ablation(job.position)
        cfg = _make_cfg({**native_cfg, **base_cfg}, pca_n)
        # Native public runners self-load and cannot accept evaluation frames.
        # Their prepared frames/config feed the same shared pipeline directly.
        run_fn = functools.partial(run_pipeline, job.position, cfg)
    else:
        cfg = _make_cfg(base_cfg, pca_n)
        train, val, test = load_position_frames(job.position)
        run_fn = functools.partial(get_runner(job.position), config=cfg)

    # Val-as-test: ridge fits on train, evaluates on val frame (2024 season).
    # Ridge fits/tunes on train only. Supplying val twice would duplicate it
    # inside QB/RB cross-split history features while scoring this same cohort.
    result_val = run_fn(train_df=train, val_df=val.iloc[:0].copy(), test_df=val, seed=job.seed)
    rm_val = result_val.get("ridge_metrics")
    if not rm_val or "total" not in rm_val:
        raise RuntimeError(
            f"{job.position}: run_pipeline returned no ridge_metrics['total'] "
            f"(keys={list(rm_val) if rm_val else None}). Did train_ridge get disabled?"
        )
    val_mae = float(rm_val["total"]["mae"])

    # Real test: ridge fits on train, evaluates on real 2025 test frame.
    result_test = run_fn(train_df=train, val_df=val, test_df=test, seed=job.seed)
    rm_test = result_test.get("ridge_metrics")
    if not rm_test or "total" not in rm_test:
        raise RuntimeError(
            f"{job.position}: run_pipeline returned no ridge_metrics['total'] for test frame "
            f"(keys={list(rm_test) if rm_test else None})."
        )
    test_mae = float(rm_test["total"]["mae"])

    phase_seconds = result_test.get("phase_seconds") or {}

    metrics = {
        "val_mae": val_mae,
        "test_mae": test_mae,
        "pca_n": pca_n,
    }
    timings = {
        "ridge_train_sec": (
            float(phase_seconds["ridge_train"])
            if phase_seconds.get("ridge_train") is not None
            else None
        ),
    }
    metadata = {"pca_n": pca_n, "variant_label": f"pca_n={pca_n}"}
    return {"metrics": metrics, "timings": timings, "metadata": metadata}


def summarize_results(
    results: list[AblationResult],
    *,
    variants: list[str],
) -> dict[str, Any]:
    """Build a decision summary keyed by position.

    Consistent improver = beats the ``none`` (no-PCA) baseline on BOTH val
    and test MAE across all seeds. Decision mirrors the original sequential
    harness's rule exactly.
    """
    experiment_results = [
        result for result in results if result.metadata.get("run_kind") == "experiment"
    ]
    positions = sorted({result.position for result in experiment_results})
    summary: dict[str, Any] = {}

    for position in positions:
        pos_summary: dict[str, Any] = {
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
            val_vals = [float(r.metrics["val_mae"]) for r in rows]
            test_vals = [float(r.metrics["test_mae"]) for r in rows]
            pca_n = VARIANTS[variant_key]

            val_stat = mean_std(val_vals)
            test_stat = mean_std(test_vals)

            val_delta_vals = paired_deltas(
                experiment_results,
                variant=variant_key,
                baseline_variant=BASELINE_VARIANT,
                metric_key="val_mae",
                position=position,
            )
            test_delta_vals = paired_deltas(
                experiment_results,
                variant=variant_key,
                baseline_variant=BASELINE_VARIANT,
                metric_key="test_mae",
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
                "val_mae": val_stat,
                "test_mae": test_stat,
                "val_delta_vs_baseline": val_delta,
                "test_delta_vs_baseline": test_delta,
                "consistent_improver": consistent,
            }
            if consistent:
                pos_summary["consistent_improvers"].append(variant_key)

        # Pick best consistent improver by test_mae mean.
        improvers = [
            (vk, pos_summary["variants"][vk]["test_mae"]["mean"])
            for vk in pos_summary["consistent_improvers"]
            if pos_summary["variants"][vk]["test_mae"].get("mean") is not None
        ]
        if improvers:
            best_key, best_test = min(improvers, key=lambda x: x[1])
            best_pca_n = VARIANTS[best_key]
            best_rec = pos_summary["variants"][best_key]
            val_d = best_rec["val_delta_vs_baseline"].get("mean")
            test_d = best_rec["test_delta_vs_baseline"].get("mean")
            val_d_str = f"{val_d:+.4f}" if val_d is not None else "n/a"
            test_d_str = f"{test_d:+.4f}" if test_d is not None else "n/a"
            pos_summary["recommendation"] = (
                f"consistent improvers: {[VARIANTS[k] for k in pos_summary['consistent_improvers']]}; "
                f"best by test MAE = pca_n={best_pca_n} "
                f"(val {val_d_str}, test {test_d_str})"
            )
        else:
            pos_summary["recommendation"] = (
                "NO pca_n beats None on BOTH val and test (PCA not worth shipping here)."
            )

        summary[position] = pos_summary
    return summary


def print_summary(summary: dict[str, Any], variants: list[str]) -> None:
    print("\nRidge-PCR ablation summary")
    print("=" * 78)
    for position, pos_summary in summary.items():
        print(f"\n{'=' * 78}\n=== {position} ===\n{'=' * 78}")
        print(
            f"{'pca_n':>6} {'val_MAE':>18} {'val_dN':>18} {'test_MAE':>18} {'test_dN':>18} {'improver':>10}"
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

            val_str = format_stat(rec["val_mae"])
            test_str = format_stat(rec["test_mae"])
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
