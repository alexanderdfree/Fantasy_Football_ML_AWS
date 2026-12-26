"""Eager attention architecture ablation with a per-target decision table.

The reference is the position's unmodified attention config. The condq arm is
therefore inert where query conditioning is already enabled. Other arms apply
only the overrides in VARIANTS. Keep Ridge as a data-identity sentinel and
disable LightGBM to avoid repeating an unrelated fit. See ADR-0004 for the
original measurements and which flags remain disabled.

The stacked ab_attn_arch spec omits entropy and self-attention because they
are incompatible with vmap. Compare arms in the same execution regime.

Usage:
    python -m src.tuning.ablate_attn_arch                          # RB, seed 42, all flags
    python -m src.tuning.ablate_attn_arch --seeds 42,7,123,5       # multi-seed (>=8 advised)
    python -m src.tuning.ablate_attn_arch --variants alibi         # baseline + one flag
    python -m src.tuning.ablate_attn_arch --variants alibi,seqdrop,temp,swiglu  # subset
    python -m src.tuning.ablate_attn_arch --position QB            # different position
    python -m src.tuning.ablate_attn_arch --dry-run                # show plan, no training
"""

from __future__ import annotations

import copy
import statistics
from typing import Any

from src.shared.registry import get_config
from src.tuning.ablation_runner import (
    AblationJob,
    AblationResult,
    ablation_parser,
    build_jobs,
    finish_experiment,
    fmt_mean_std,
    run_experiment,
)
from src.tuning.development import get_runner

ABLATION_NAME = "attn_arch"

# Keep the historical fantasy-point screening threshold alongside seed noise.
FLAT_NOISE_THRESHOLD = 0.02

BASELINE = "baseline"

VARIANTS: dict[str, tuple[str, dict]] = {
    BASELINE: ("Production attention", {}),
    "temp": ("#109 per-target learned softmax temperature", {"attn_learn_temperature": True}),
    "seqdrop": ("#112 game-history sequence dropout (p=0.1)", {"attn_history_dropout": 0.1}),
    "swiglu": ("#115 SwiGLU game encoder", {"attn_use_swiglu_encoder": True}),
    "entropy": (
        "#116 attention entropy regulariser (coeff=0.01)",
        {"experimental_options": {"attn_entropy_coeff": 0.01}},
    ),
    "alibi": (
        "#117 ALiBi time-decay bias (stacked on positional enc.)",
        {"attn_use_alibi_bias": True},
    ),
    "alibi_only": (
        "#117 ALiBi replacing positional encoding",
        {"attn_use_alibi_bias": True, "attn_positional_encoding": False},
    ),
    "selfattn": (
        "#120 Pre-LN self-attention block (1 layer)",
        {"experimental_options": {"attn_self_layers": 1}},
    ),
    "condq": ("#121 context-conditioned queries", {"attn_condition_queries_on_static": True}),
}


def _make_cfg(base_cfg: dict, overrides: dict) -> dict:
    """Deep-copy the production config, disable LightGBM, apply the variant flag(s).

    LightGBM is attention-free and invariant to these flags, so dropping it saves
    wall-clock without touching the measured quantity. Everything else stays at
    production values — no epoch/data shrink (a reduced proxy can flip the sign of
    a small effect).
    """
    cfg = copy.deepcopy(base_cfg)
    cfg["train_lightgbm"] = False
    cfg.update(overrides)
    return cfg


def _extract_run_payload(
    result: dict[str, Any],
    *,
    targets: list[str],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Extract metrics/timings from a pipeline result dict into an AblationJob payload."""
    attn = result.get("attn_nn_metrics")
    base = result.get("nn_metrics")
    ridge = result.get("ridge_metrics")
    if attn is None or base is None or ridge is None:
        raise RuntimeError(
            f"missing metrics (attn/base/ridge) in result keys {sorted(result.keys())}"
        )
    metrics = {
        "attn_fp_mae": float(attn["total"]["mae"]),
        "base_fp_mae": float(base["total"]["mae"]),
        "ridge_fp_mae": float(ridge["total"]["mae"]),
        "attn_fp_rmse": float(attn["total"]["rmse"]),
        "base_fp_rmse": float(base["total"]["rmse"]),
        "ridge_fp_rmse": float(ridge["total"]["rmse"]),
        "attn_targets": {t: float(attn[t]["mae"]) for t in targets},
        "attn_targets_rmse": {t: float(attn[t]["rmse"]) for t in targets},
    }
    timings: dict[str, Any] = {}
    return {"metrics": metrics, "timings": timings, "metadata": metadata}


def _execute_attn_arch_job(job: AblationJob) -> dict[str, Any]:
    """Run one attn-arch ablation job and return a metrics/timings/metadata payload."""
    label, overrides = VARIANTS[job.variant]
    cfg = _make_cfg(job.base_cfg, overrides)
    run_fn = get_runner(job.position)
    result = run_fn(seed=job.seed, config=cfg)
    run_metadata = {"variant_label": label, "overrides": dict(overrides), **job.metadata}
    return _extract_run_payload(result, targets=cfg["targets"], metadata=run_metadata)


def _build_jobs(
    *,
    position: str,
    seeds: list[int],
    variants: list[str],
) -> list[AblationJob]:
    return build_jobs([position], seeds, variants, _execute_attn_arch_job)


def _vals(by: dict, variant: str, seeds: list[int], key: str) -> list[float]:
    # ``key in metrics`` guard so an optional metric (e.g. ``attn_fp_rmse``, absent
    # from pre-RMSE-capture result JSONs) is tolerated rather than raising.
    return [by[(variant, s)][key] for s in seeds if (variant, s) in by and key in by[(variant, s)]]


def _paired_deltas(by: dict, variant: str, seeds: list[int], key: str) -> list[float]:
    """Per-seed (variant - baseline) for seeds where both ran — a paired delta
    (same seed, same data) has far less variance than comparing the two means."""
    return [
        by[(variant, s)][key] - by[(BASELINE, s)][key]
        for s in seeds
        if (variant, s) in by
        and (BASELINE, s) in by
        and key in by[(variant, s)]
        and key in by[(BASELINE, s)]
    ]


def print_summary(
    results: list[AblationResult], targets: list[str], variants_run: list[str]
) -> bool:
    """Print the decision table. Returns the data-identity sentinel result."""
    by = {(r.variant, r.seed): r.metrics for r in results if r.error is None}
    seeds = sorted({seed for _, seed in by})
    flags = [v for v in variants_run if v != BASELINE]
    have_baseline = bool(seeds) and all((BASELINE, s) in by for s in seeds)

    print(f"\n{'=' * 90}")
    print("Attention architecture ablation")
    print(f"seeds: {seeds}   variants: {variants_run}")
    print(f"{'=' * 90}")

    # Older archived runs may only have MAE.
    for metric in ("RMSE", "MAE"):
        key = f"attn_fp_{metric.lower()}"
        if metric == "RMSE" and not any(key in metrics for metrics in by.values()):
            continue
        print(f"\nAttention NN — FP {metric} (mean±std across seeds), Δ vs baseline (paired):")
        print(f"  {'variant':<12}{'FP ' + metric:>16}{'Δ vs baseline':>20}  label")
        print("  " + "-" * 86)
        for v in variants_run:
            absolute = fmt_mean_std(_vals(by, v, seeds, key))
            delta = "—" if v == BASELINE else fmt_mean_std(_paired_deltas(by, v, seeds, key))
            print(f"  {v:<12}{absolute:>16}{delta:>20}  {VARIANTS[v][0]}")

        # Base MLP has no attention, so should be flat across variants.
        base_key = f"base_fp_{metric.lower()}"
        print(f"\nBase NN — FP {metric} (mean±std):  ", end="")
        print("  ".join(f"{v}={fmt_mean_std(_vals(by, v, seeds, base_key))}" for v in variants_run))

    # --- Data-identity sentinel: Ridge is attention-free → identical per seed ---
    print("\nData-identity sentinel (Ridge FP MAE — must be identical across variants):")
    sentinel_ok = bool(seeds)
    for s in seeds:
        vals = [by[(v, s)]["ridge_fp_mae"] for v in variants_run if (v, s) in by]
        if len(vals) < 2:
            continue
        spread = max(vals) - min(vals)
        ok = spread < 1e-9
        sentinel_ok = sentinel_ok and ok
        flag = "OK" if ok else "*** MISMATCH — variants saw different data/seed ***"
        print(f"  seed {s}: ridge={vals[0]:.6f}  max spread={spread:.2e}  {flag}")

    for metric, target_key in (("RMSE", "attn_targets_rmse"), ("MAE", "attn_targets")):
        if not flags or not any(target_key in metrics for metrics in by.values()):
            continue
        print(f"\nPer-target attention-NN {metric} Δ vs baseline (mean across seeds; - = better):")
        for v in flags:
            parts = []
            for t in targets:
                vv = [
                    by[(v, s)][target_key][t]
                    for s in seeds
                    if (v, s) in by and t in by[(v, s)].get(target_key, {})
                ]
                bb = [
                    by[(BASELINE, s)][target_key][t]
                    for s in seeds
                    if (BASELINE, s) in by and t in by[(BASELINE, s)].get(target_key, {})
                ]
                if vv and bb:
                    parts.append(f"{t}={statistics.mean(vv) - statistics.mean(bb):+.4f}")
            if parts:
                print(f"  {v:<12} " + "  ".join(parts))

    _verdict(seeds, by, flags, sentinel_ok, have_baseline)
    return sentinel_ok


def _verdict(
    seeds: list[int], by: dict, flags: list[str], sentinel_ok: bool, have_baseline: bool
) -> None:
    print(f"\n{'-' * 90}")
    if not seeds or not flags or not have_baseline:
        print(
            "VERDICT: incomplete — need the baseline and at least one flag variant on shared seeds."
        )
        return
    if not sentinel_ok:
        print(
            "VERDICT: SENTINEL FAILED — Ridge MAE differs across variants, so this is not a clean "
            "comparison. Fix data/seed handling before trusting any flag delta."
        )
        return

    # Use one metric across the entire comparison, including archived runs.
    metric = "rmse" if all("attn_fp_rmse" in row for row in by.values()) else "mae"
    scored = []
    for v in flags:
        deltas = _paired_deltas(by, v, seeds, f"attn_fp_{metric}")
        if deltas:
            mean_d = statistics.mean(deltas)
            sd = statistics.stdev(deltas) if len(deltas) > 1 else 0.0
            scored.append((v, mean_d, sd, len(deltas)))
    scored.sort(key=lambda x: x[1])

    print(f"VERDICT (attention NN FP {metric.upper()}, headline) over {len(seeds)} seed(s):")
    single_seed = len(seeds) < 2
    for v, mean_d, sd, _n in scored:
        if abs(mean_d) < FLAT_NOISE_THRESHOLD or abs(mean_d) <= sd:
            tag = "FLAT (within noise)"
        elif mean_d < 0:
            tag = f"PROMISING — improves {abs(mean_d):.4f} (> noise {sd:.4f})"
        else:
            tag = f"REGRESSION — worsens {mean_d:.4f} (> noise {sd:.4f})"
        print(f"  {v:<12} Δ={mean_d:+.4f}±{sd:.4f}  {tag}")
    if single_seed:
        print(
            "  Directional only — single seed. Re-run with ≥8 seeds (project floor for small NN "
            "deltas) before promoting any flag; judge by mean±std, never one seed."
        )
    else:
        promising = [
            v for v, m, sd, _ in scored if m < 0 and abs(m) >= FLAT_NOISE_THRESHOLD and abs(m) > sd
        ]
        if promising:
            print(
                f"  Next: confirm {promising} on a 2nd position (QB = small-sample/overfit stress "
                "test), then enable in that POSITION_CONFIG + update ADR-0004 (accepts a retrain)."
            )
        else:
            print(
                "  No flag beats baseline beyond seed noise — leave them OFF (or delete the dead "
                "code) and document this result."
            )


def main(argv: list[str] | None = None) -> None:
    parser = ablation_parser(
        __doc__, VARIANTS, log_dir=f"logs/ablations/{ABLATION_NAME}", positions=None
    )
    parser.add_argument(
        "--position", default="RB", type=str.upper, help="Position to ablate (default: RB)"
    )
    args = parser.parse_args(argv)
    if BASELINE not in args.variants:
        args.variants.insert(0, BASELINE)
    jobs = _build_jobs(position=args.position, seeds=args.seeds, variants=args.variants)
    results = run_experiment(parser, args, jobs)
    if results is None:
        return
    print_summary(results, get_config(args.position)["targets"], args.variants)
    finish_experiment(ABLATION_NAME, args, results)


if __name__ == "__main__":
    main()
