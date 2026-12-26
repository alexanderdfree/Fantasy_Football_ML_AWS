"""Six-position benchmark: every model vs RotoWire, with the opt-in TabPFN-3 variant.

Operator CLI (coverage-excluded). For each position it runs the pipeline with the
default-off TabPFN-3 variant enabled (``train_tabpfn=True`` injected into a *copy*
of the position CONFIG — no config-file edit, no retrain trigger), then reports,
per model (Ridge / NN / Attention-NN / LightGBM / TabPFN):

  * regular MAE / RMSE / R2 on the full held-out test split,
  * top-N (default 30, ranked by season-total actual FP) R2 / RMSE,
  * Q1-Q4 bands (equal-frequency quartiles of actual FP) RMSE / MAE,

plus a RotoWire-matched block (RotoWire = Sleeper ``company=="rotowire"``;
QB/RB/WR/TE/DST, no K) where every model and RotoWire are scored on the *same*
inner-joined rows so the model-vs-expert comparison is fair.

TabPFN is the opt-in, non-commercial, benchmark-only variant (ADR-0003): the
``tabpfn`` import is lazy inside the pipeline, so this module imports without the
package and the metric/formatting helpers below are pure pandas (unit-smoke-tested
in ``tests/analysis/test_analysis_tabpfn_benchmark.py``). A real run needs
``tabpfn`` installed + a Prior Labs ``TABPFN_TOKEN`` (see ADR-0003).

Memory note: each position is a full pipeline run. On a memory-constrained box (or
with other heavy sessions active), run one ``--positions`` at a time sharing a
``--cache-dir`` — completed positions are skipped on rerun, so a crash resumes.

Usage:
    python -m src.analysis.analysis_tabpfn_benchmark --cache-dir /tmp/tabpfn_bench --out report.md
    python -m src.analysis.analysis_tabpfn_benchmark --positions WR --no-rotowire
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.analysis.comparison_frames import comparison_actuals, normalize_keys
from src.config import TEST_SEASONS
from src.evaluation.metrics import compute_metrics
from src.shared.comparison_scoring import scoring_components
from src.shared.comparison_truth import restore_comparison_actuals
from src.shared.evaluation_cohorts import KEYS, regular_season_rows, seasonal_top_mask

# pred_*_total column -> display label, in report order.
MODEL_LABELS: dict[str, str] = {
    "pred_ridge_total": "Ridge",
    "pred_nn_total": "NN",
    "pred_attn_nn_total": "AttnNN",
    "pred_lgbm_total": "LightGBM",
    "pred_tabpfn_total": "TabPFN",
}
ALL_POSITIONS = ("QB", "RB", "WR", "TE", "K", "DST")
ROTOWIRE_POSITIONS = ("QB", "RB", "WR", "TE", "DST")  # Sleeper/RotoWire has no K
_BANDS = ("Q1", "Q2", "Q3", "Q4")
_EXPERT_COL = "expert_pred_total"


# ---------- pure metric helpers (unit-tested; no GPU / tabpfn / network) -----


def _present_pred_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in MODEL_LABELS if c in df.columns]


def _quartile_bands(actual: pd.Series) -> pd.Series:
    """Equal-frequency quartiles of actual FP, rank-based so ties never collapse a bin."""
    return pd.qcut(actual.rank(method="first"), 4, labels=list(_BANDS))


def _metrics(df, columns, *, bands=None):
    """Use the preselected seasonal cohort even when archive coverage is sparse."""
    actual = df["fantasy_points"].to_numpy(float)
    selected = df["selected"].to_numpy(bool)
    results = {}
    for col in columns:
        predictions = df[col].to_numpy(float)
        overall = compute_metrics(actual, predictions)
        overall["n"] = len(actual)
        top = (
            compute_metrics(actual[selected], predictions[selected])
            if selected.any()
            else {"r2": np.nan, "rmse": np.nan}
        )
        block = {
            "regular": overall,
            "topN": {"r2": top["r2"], "rmse": top["rmse"], "n": int(selected.sum())},
        }
        if bands is not None:
            block["bands"] = {}
            for label in _BANDS:
                mask = bands.eq(label).to_numpy()
                metrics = compute_metrics(actual[mask], predictions[mask])
                block["bands"][label] = {
                    "rmse": metrics["rmse"],
                    "mae": metrics["mae"],
                    "n": int(mask.sum()),
                }
        results[MODEL_LABELS.get(col, "RotoWire")] = block
    return results


def position_metrics(test_df: pd.DataFrame, top_n: int = 30) -> dict:
    """Ordinary fantasy scoring plus per-season leaders and actual-score quartiles."""
    frame = regular_season_rows(test_df)
    frame["selected"] = seasonal_top_mask(frame, top_n)
    return _metrics(
        frame, _present_pred_cols(frame), bands=_quartile_bands(frame["fantasy_points"])
    )


def rotowire_matched_metrics(
    test_df: pd.DataFrame, expert_df: pd.DataFrame, top_n: int = 30, *, position: str | None = None
) -> dict:
    """Shared projected-component scoring on the exact same regular-season rows."""
    if position is None and "position" in test_df and test_df["position"].nunique() == 1:
        position = test_df["position"].iloc[0]
    if position is None:
        return {"_n_matched": 0, "_unavailable": "comparison_position_missing"}
    models = comparison_actuals(test_df, position)
    if models.empty:
        return {"_n_matched": 0, "_unavailable": "shared_actual_components_missing"}
    models["selected"] = seasonal_top_mask(models, top_n)
    joined = models.merge(
        normalize_keys(expert_df[[*KEYS, _EXPERT_COL]]), on=KEYS, validate="one_to_one"
    )
    columns = [*_present_pred_cols(joined), _EXPERT_COL]
    joined = joined.loc[np.isfinite(joined[columns].to_numpy(dtype=float)).all(axis=1)]
    if joined.empty:
        return {"_n_matched": 0}
    return {"_n_matched": len(joined), **_metrics(joined, columns)}


# ---------- report formatting (pure) ----------------------------------------


def _metric_row(label: str, reg: dict, top: dict) -> str:
    return (
        f"{label:9s} | {reg['mae']:6.3f} {reg['rmse']:6.3f} {reg['r2']:6.3f} "
        f"| {top['r2']:7.3f} {top['rmse']:7.3f}"
    )


def format_report(metrics_a: dict, metrics_b: dict, top_n: int = 30) -> str:
    """Render the Section A (full test) + Section B (RotoWire-matched) tables."""
    head = f"{'model':9s} | {'MAE':>6} {'RMSE':>6} {'R2':>6} | top{top_n} {'R2':>7} {'RMSE':>7}"
    lines = ["# Section A -- full test set (all models)", ""]
    for pos, pm in metrics_a.items():
        if not pm:
            lines += [f"## {pos}: (not captured)", ""]
            continue
        n = next(iter(pm.values()))["regular"]["n"]
        lines += [f"## {pos}  (n={n})", head]
        for label, d in pm.items():
            lines.append(_metric_row(label, d["regular"], d["topN"]))
        lines.append("  Q1-Q4 RMSE/MAE per actual-FP quartile:")
        for label, d in pm.items():
            cells = "  ".join(
                f"{b} {d['bands'][b]['rmse']:5.2f}/{d['bands'][b]['mae']:4.2f}" for b in _BANDS
            )
            lines.append(f"  {label:9s} | {cells}")
        lines.append("")
    lines += [
        "",
        "# Section B -- vs RotoWire (matched subset; models re-scored on same rows; no K)",
        "",
    ]
    for pos, bm in metrics_b.items():
        if bm and bm.get("_unavailable"):
            lines += [f"## {pos}: unavailable ({bm['_unavailable']})", ""]
            continue
        if not bm or bm.get("_n_matched", 0) == 0:
            lines += [f"## {pos}: (no RotoWire overlap)", ""]
            continue
        lines += [f"## {pos}  (matched n={bm['_n_matched']})", head]
        for label, d in bm.items():
            if label.startswith("_"):
                continue
            lines.append(_metric_row(label, d["regular"], d["topN"]))
        lines.append("")
    return "\n".join(lines)


# ---------- heavy run path (needs tabpfn + GPU; not unit-tested) -------------

# Certified comparison truth attached by each position's ``compute_targets``
# (``src.shared.comparison_truth``). It travels with the slim cache, together
# with its pandas-attrs metadata, so a resumed sweep grades the same truth.
PROJECTED_ACTUAL = "actual_projected_total"
_KEEP_BASE = ("player_id", "team", "position", "season", "week", "fantasy_points", PROJECTED_ACTUAL)


def run_position(pos: str, seed: int = 42, cache_dir: str | None = None) -> pd.DataFrame:
    """Run ``pos``'s pipeline with TabPFN enabled; return the slimmed ``test_df``.

    Idempotent for a position/seed when ``cache_dir`` is set,
    so a crash/OOM mid-sweep resumes. ``train_tabpfn=True`` is injected into a copy
    of the position CONFIG, leaving the committed config untouched.
    """
    import importlib

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cached = os.path.join(cache_dir, f"tdf_{pos}_seed{seed}_shared_v2.parquet")
        if os.path.exists(cached):
            return pd.read_parquet(cached)
    runner = importlib.import_module(f"src.{pos.lower()}.run_pipeline")
    cfg = dict(runner.CONFIG)
    cfg["train_tabpfn"] = True
    # Every runner accepts seed/config; skill positions self-load their default
    # frames, and K/DST build their native splits.
    result = runner.run(seed=seed, config=cfg)
    df = result["test_df"].copy()
    df["position"] = pos
    # Feature merges can discard the certified truth's pandas attrs; rebuild
    # them from the source-availability columns before slimming the frame.
    restore_comparison_actuals(df)
    keep = [*_KEEP_BASE, "season_type", "game_type", *_present_pred_cols(df)]
    # DST model totals include a points-allowed tier. Rescore their shared
    # components later without changing ordinary model-only metrics.
    if pos == "DST":
        keep.extend(
            f"{col[:-5]}{target}"
            for col in _present_pred_cols(df)
            for target in scoring_components(pos)
        )
    slim = df[[c for c in keep if c in df]].copy()
    if cache_dir:
        slim.to_parquet(cached, index=False)
    return slim


def load_rotowire(seasons: Sequence[int], pos: str, scoring_format: str = "ppr") -> pd.DataFrame:
    """RotoWire projection for ``pos`` -> ``[player_id, season, week, expert_pred_total]``."""
    from src.data.expert_sources import load_sleeper_with_gsis_id, project_expert_comparison

    raw = load_sleeper_with_gsis_id(list(seasons))
    # Grade the expert on the same projected components as the comparison truth.
    return project_expert_comparison(raw, pos, scoring_format, source="rotowire")


def main(argv: Sequence[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description="6-position TabPFN-3 vs models vs RotoWire benchmark")
    ap.add_argument("--positions", nargs="+", default=list(ALL_POSITIONS))
    ap.add_argument("--seasons", nargs="+", type=int, default=list(TEST_SEASONS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument(
        "--cache-dir", default=None, help="reuse/save per-position test_df parquets (resumable)"
    )
    ap.add_argument("--out", default=None, help="write the report markdown to this path")
    ap.add_argument("--no-rotowire", action="store_true", help="skip the RotoWire-matched section")
    args = ap.parse_args(argv)

    metrics_a: dict = {}
    metrics_b: dict = {}
    for pos in args.positions:
        print(f"=== running {pos} (train_tabpfn=True) ===", flush=True)
        tdf = run_position(pos, seed=args.seed, cache_dir=args.cache_dir)
        metrics_a[pos] = position_metrics(tdf, top_n=args.top_n)
        if not args.no_rotowire and pos in ROTOWIRE_POSITIONS:
            expert = load_rotowire(args.seasons, pos)
            if expert is not None and len(expert):
                metrics_b[pos] = rotowire_matched_metrics(
                    tdf, expert, top_n=args.top_n, position=pos
                )

    report = format_report(metrics_a, metrics_b, top_n=args.top_n)
    print("\n" + report)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report)
        print(f"\nwrote {args.out}", flush=True)
    return report


if __name__ == "__main__":
    main()
