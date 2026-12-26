"""Ablation: do the injury / return features actually help, or are they
benchmark-flat? (operator-only CLI).

Companion to :mod:`src.analysis.cohort_analysis`. That script slices the
current model's error by injury and return subgroup. This ablation trains each
position with and without the injury features. It ranks models by global RMSE
on the first successful baseline seed, then reports RMSE and MAE changes for
that model overall and within subgroups. Older MAE-only results keep their
original ranking and error units.

Features removed (whichever are present for the position; RB carries no
``is_returning_from_absence``):
    game_status, practice_status, days_rest, is_returning_from_absence

Removal hits **both** model paths so the comparison is honest:
  * linear/tree — wrap ``get_feature_columns_fn`` so its column list excludes them
    (the pipeline slices ``X = df[cols]``);
  * attention NN — filter ``attn_static_features`` (the static-branch whitelist;
    these features sit in the ``contextual`` category, which feeds it).

Standing caveat: ``game_status`` is 96.8% constant in the 2025 test split (Out /
Doubtful self-eliminate — preprocessing drops no-play rows), so its *overall* MAE
delta is near-unmeasurable. The real signal is the ``returning`` subgroup and
``days_rest`` — read the per-subgroup deltas, not just GLOBAL.

Runs the full production config per variant (no skip-NN proxy — a reduced model
can flip the sign; see AGENTS.md). Multi-seed, with parallel workers on
many-core CUDA boxes.

Examples:
    python -m src.tuning.ablate_injury_features --dry-run
    python -m src.tuning.ablate_injury_features                          # QB RB WR TE
    python -m src.tuning.ablate_injury_features --positions QB RB        # subset
    python -m src.tuning.ablate_injury_features --seeds 42,43,44 --max-workers auto
    python -m src.tuning.ablate_injury_features --seeds 7 --no-history
"""

from __future__ import annotations

import copy
import math
from typing import Any

from src.analysis.cohort_analysis import SMALL_N, SUBGROUP_SPECS
from src.evaluation.metrics import available_models, per_model_metrics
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

ABLATION_NAME = "injury_features"

# Default to the skill positions: largest returning subgroups and the designation
# features live in their `contextual` category. Extend to K/DST only if A shows
# an effect (per the plan).
DEFAULT_POSITIONS = ("QB", "RB", "WR", "TE")

# Variant keys: "with" = baseline (production cfg), "without" = injury features dropped.
VARIANT_WITH = "with"
VARIANT_WITHOUT = "without"
VARIANTS: dict[str, str] = {
    VARIANT_WITH: "with injury/return features (baseline)",
    VARIANT_WITHOUT: "WITHOUT injury/return features",
}

# The injury/return features under test. Whichever are present for a given
# position are removed; absent names are no-ops.
INJURY_FEATURES = frozenset(
    {"game_status", "practice_status", "days_rest", "is_returning_from_absence"}
)

# Subgroups shown in the per-position delta table (subset of A's specs, in order).
_DELTA_SUBGROUPS = ["global", "returning", "ret_1wk", "ret_2wk", "questionable"]


# ---------------------------------------------------------------------------
# Config surgery helpers — preserved exactly from the original script
# ---------------------------------------------------------------------------


def _drop_injury_features(cfg: dict) -> dict:
    """Deep-copy ``cfg`` and strip the injury/return features from both model
    paths. Module-level callables are atomic to ``deepcopy`` (the wrapped
    function still calls the original), matching the ablate_rb_gate.py pattern."""
    cfg = copy.deepcopy(cfg)
    orig_get_cols = cfg["get_feature_columns_fn"]
    cfg["get_feature_columns_fn"] = lambda: [c for c in orig_get_cols() if c not in INJURY_FEATURES]
    cfg["attn_static_features"] = [
        c for c in cfg["attn_static_features"] if c not in INJURY_FEATURES
    ]
    return cfg


def _dropped_summary(base_cfg: dict, drop_cfg: dict) -> dict:
    """Which features the ablation actually removed from each path. A 0-feature
    drop silently invalidates the comparison (the MAE Δ=0.0000 smell), so this is
    printed and checked before the (expensive) runs."""
    base_cols = set(base_cfg["get_feature_columns_fn"]())
    drop_cols = set(drop_cfg["get_feature_columns_fn"]())
    return {
        "linear_tree_dropped": sorted(base_cols - drop_cols),
        "attn_static_dropped": sorted(
            set(base_cfg["attn_static_features"]) - set(drop_cfg["attn_static_features"])
        ),
    }


def _subgroup_metrics(df: Any, models: dict[str, str]) -> dict:
    """Per-subgroup per-model metrics on ``df``, reusing A's subgroup definitions
    so 'with' and 'without' are sliced identically."""
    out: dict[str, dict] = {}
    n_total = len(df)
    for key, label, needed, mask_fn in SUBGROUP_SPECS:
        if needed is not None and needed not in df.columns:
            continue
        sub = df[mask_fn(df)]
        out[key] = {
            "label": label.strip(),
            "n": len(sub),
            "pct": round(100 * len(sub) / n_total, 1) if n_total else 0.0,
            "models": per_model_metrics(sub, models),
        }
    return out


# ---------------------------------------------------------------------------
# Job execution
# ---------------------------------------------------------------------------


def _execute_injury_job(job: AblationJob) -> dict[str, Any]:
    """Run one (position, seed, variant) job and return metrics/timings/metadata."""
    base_cfg = job.base_cfg

    # Apply the feature-drop for the "without" variant; leave "with" untouched.
    if job.variant == VARIANT_WITHOUT:
        cfg = _drop_injury_features(base_cfg)
    else:
        cfg = copy.deepcopy(base_cfg)

    run_fn = get_runner(job.position)
    result = run_fn(seed=job.seed, config=cfg)

    df = result["test_df"].copy()
    models = available_models(df)
    subgroups = _subgroup_metrics(df, models)

    # Capture phase_seconds timing when available.
    phase_seconds = result.get("phase_seconds") or {}
    timings = {k: float(v) for k, v in phase_seconds.items() if v is not None}

    # Build dropped summary so it surfaces in the history record.
    if job.variant == VARIANT_WITHOUT:
        dropped = _dropped_summary(base_cfg, cfg)
    else:
        dropped = {"linear_tree_dropped": [], "attn_static_dropped": []}

    metadata = {
        **job.metadata,
        "variant_label": VARIANTS[job.variant],
        "dropped": dropped,
        "model_list": list(models),
    }

    return {
        "metrics": {"subgroups": subgroups},
        "timings": timings,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Job grid construction
# ---------------------------------------------------------------------------


def _print_drops(positions):
    for position in positions:
        base_cfg = get_config(position)
        drop_cfg = _drop_injury_features(base_cfg)
        dropped = _dropped_summary(base_cfg, drop_cfg)

        # Print drop summary once per position (before any job is spawned).
        print(
            f"[{position}] dropped from linear/tree : {dropped['linear_tree_dropped']}",
            flush=True,
        )
        print(
            f"[{position}] dropped from attn static  : {dropped['attn_static_dropped']}",
            flush=True,
        )
        if not dropped["linear_tree_dropped"] and not dropped["attn_static_dropped"]:
            print(
                f"[{position}] WARNING: no injury features present to drop"
                f" — ablation is a NO-OP for {position}.",
                flush=True,
            )


# ---------------------------------------------------------------------------
# Result aggregation + decision table printing
# ---------------------------------------------------------------------------


def _result_map(
    results: list[AblationResult],
) -> dict[tuple[str, int, str], AblationResult]:
    """Index results by (position, seed, variant) for paired lookups."""
    return {(r.position, r.seed, r.variant): r for r in results if r.error is None}


def _report_metrics(result: AblationResult) -> tuple[str, ...]:
    """A legacy baseline may carry only MAE. Use one ranking metric across models."""
    models = result.metrics["subgroups"]["global"]["models"]
    return tuple(key for key in ("rmse", "mae") if any(key in row for row in models.values()))


def _first_baseline(rmap, position, seeds):
    for seed in seeds:
        if (position, seed, VARIANT_WITH) in rmap:
            return rmap[(position, seed, VARIANT_WITH)]
    return None


def _best_model_from_result(result: AblationResult) -> str | None:
    """Select among finite baseline scores without filling missing RMSE with MAE."""
    models = result.metrics["subgroups"]["global"]["models"]
    metrics = _report_metrics(result)
    if not metrics:
        return None
    scores = {name: row.get(metrics[0]) for name, row in models.items()}
    available = [
        name for name, score in scores.items() if score is not None and math.isfinite(score)
    ]
    return min(available, key=scores.get, default=None)


def _subgroup_values(rmap, pos, seeds, subgroup, model, metric):
    """Summarize each arm separately and pair the change on common seeds only."""
    values = {}
    for variant in (VARIANT_WITH, VARIANT_WITHOUT):
        observed = {}
        for seed in seeds:
            result = rmap.get((pos, seed, variant))
            if result is None:
                continue
            group = result.metrics["subgroups"].get(subgroup, {})
            score = group.get("models", {}).get(model, {}).get(metric)
            if score is not None and math.isfinite(score):
                observed[seed] = score
        values[variant] = observed
    baseline, treatment = values[VARIANT_WITH], values[VARIANT_WITHOUT]
    deltas = [treatment[s] - baseline[s] for s in baseline if s in treatment]
    return list(baseline.values()), list(treatment.values()), deltas


def _print_position_table(
    pos: str,
    results: list[AblationResult],
    seeds: list[int],
) -> None:
    """Report global and subgroup error changes for the same baseline model."""
    rmap = _result_map(results)
    baseline = _first_baseline(rmap, pos, seeds)
    if baseline is None:
        print(f"\n[{pos}] No successful 'with' results — skipping table.")
        return
    metrics = _report_metrics(baseline)
    best = _best_model_from_result(baseline)
    if best is None:
        print(f"\n[{pos}] No finite baseline scores — skipping table.")
        return

    print(f"\n{'=' * 86}")
    print(f"{pos} injury/return ablation — Δ = without − with  (positive ⇒ features HELP)")
    print(f"Best model by global baseline {metrics[0].upper()} = {best}")
    print("=" * 86)

    groups = baseline.metrics["subgroups"]
    for metric in metrics:
        print(f"\n  GLOBAL {metric.upper()} — every model (mean±std across seeds)")
        print(f"    {'model':14}{'with':>18}{'without':>18}{'Δ (mean±std)':>18}")
        for model in groups["global"]["models"]:
            values = _subgroup_values(rmap, pos, seeds, "global", model, metric)
            print(f"    {model:14}" + "".join(f"{fmt_mean_std(v):>18}" for v in values))

        print(f"\n  {best} — {metric.upper()} by subgroup (mean±std across seeds)")
        print(f"    {'subgroup':28}{'n':>6}{'with':>18}{'without':>18}{'Δ (mean±std)':>18}")
        for key in _DELTA_SUBGROUPS:
            group = groups.get(key)
            if not group or not group["n"]:
                continue
            values = _subgroup_values(rmap, pos, seeds, key, best, metric)
            n = group["n"]
            flag = f"  [small-n<{SMALL_N}]" if n < SMALL_N else ""
            cells = "".join(f"{fmt_mean_std(v):>18}" for v in values)
            print(f"    {group['label'][:28]:28}{n:>6}{cells}{flag}")


def _print_cross_summary(
    results: list[AblationResult],
    positions: list[str],
    seeds: list[int],
) -> None:
    """Show each measured error separately for the baseline model chosen above."""
    print(f"\n{'=' * 86}")
    print("CROSS-POSITION SUMMARY — Δ(without − with) for the best baseline model")
    print("Positive Δ means removing the features raised the error on that slice")
    print("=" * 86)
    print(
        f"{'Pos':<5}{'model':14}{'ranked by':>10}{'metric':>8}{'global Δ':>18}{'returning Δ':>18}{'n_ret':>7}"
    )
    print("-" * 80)

    rmap = _result_map(results)
    for pos in positions:
        baseline = _first_baseline(rmap, pos, seeds)
        if baseline is None:
            continue
        best = _best_model_from_result(baseline)
        if best is None:
            continue
        metrics = _report_metrics(baseline)
        n_ret = baseline.metrics["subgroups"].get("returning", {}).get("n", 0)
        for metric in metrics:
            global_deltas = _subgroup_values(rmap, pos, seeds, "global", best, metric)[2]
            ret_deltas = _subgroup_values(rmap, pos, seeds, "returning", best, metric)[2]
            print(
                f"{pos:<5}{best:14}{metrics[0].upper():>10}{metric.upper():>8}"
                f"{fmt_mean_std(global_deltas):>18}{fmt_mean_std(ret_deltas):>18}{n_ret:>7}"
            )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> None:
    parser = ablation_parser(
        __doc__,
        VARIANTS,
        log_dir=f"logs/ablations/{ABLATION_NAME}",
        positions=DEFAULT_POSITIONS,
        choices=DEFAULT_POSITIONS,
        required_baseline=VARIANT_WITH,
    )
    args = parser.parse_args(argv)
    _print_drops(args.positions)
    jobs = build_jobs(args.positions, args.seeds, args.variants, _execute_injury_job)
    results = run_experiment(parser, args, jobs)
    if results is None:
        return
    for pos in args.positions:
        _print_position_table(pos, results, args.seeds)
    _print_cross_summary(results, args.positions, args.seeds)
    finish_experiment(ABLATION_NAME, args, results)


if __name__ == "__main__":
    main()
