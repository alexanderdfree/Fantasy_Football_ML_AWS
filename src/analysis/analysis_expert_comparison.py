"""Pairwise research diagnostics for the attention NN against RotoWire, ESPN and FFToday.

For each source, compute error and ranking metrics on the same regular-season
player-weeks as the model. The paired bootstrap resamples players. Companion
tests report Diebold-Mariano and Wilcoxon statistics. This is a research
comparison, distinct from the served-model verdict in ADR-0024. NFL.com
reproduces RotoWire at uncontrolled capture times and is display-only.

Run with python -m src.analysis.analysis_expert_comparison --positions QB RB.
The default loader evaluates one pipeline per position and shares the results
across experts. Output goes to analysis_output/expert_comparison.json.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from src.analysis.comparison_frames import normalize_keys
from src.analysis.fftoday_loader import load_fftoday_with_gsis_id
from src.analysis.reused_run import run_position
from src.analysis.significance import (
    diebold_mariano_test,
    paired_bootstrap_metric_ci,
)
from src.config import TEST_SEASONS, TOP_K_RANKING
from src.data.espn_projections import (
    ESPN_NOTE,
    load_espn_with_gsis_id,
)
from src.data.expert_sources import (
    load_sleeper_with_gsis_id,
    project_expert_comparison,
)
from src.evaluation.metrics import compute_metrics
from src.shared.comparison_scoring import (
    ACTUAL_BASIS,
    EXCLUDED_SOURCES,
    comparison_actuals,
    comparison_model_totals,
    scoring_components,
)
from src.shared.evaluation import compute_ranking_metrics
from src.shared.evaluation_cohorts import KEYS as _KEY_COLS
from src.shared.evaluation_cohorts import regular_season_rows

EVAL_SEASONS_DEFAULT: tuple[int, ...] = tuple(TEST_SEASONS) if TEST_SEASONS else (2025,)
TARGET_POSITIONS_DEFAULT: tuple[str, ...] = ("QB", "RB", "WR", "TE", "K", "DST")
SCORING_FORMAT_DEFAULT = "ppr"
OUTPUT_DIR_DEFAULT = "analysis_output"
N_BOOT_DEFAULT = 1000
SEED_DEFAULT = 0

# This diagnostic specifically compares the attention NN, with a base NN fallback.
_MODEL_PRED_COLS: tuple[str, ...] = ("pred_attn_nn_total", "pred_nn_total")
_EXPERT_PRED_COL = "expert_pred_total"

_SLEEPER_NOTE = (
    "RotoWire via Sleeper's unofficial API; a single provider, not a consensus. "
    "Historical-projection provenance is unverified — read RotoWire's MAE as a "
    "sanity check (a plausible expert is ~5-6 at QB; an implausibly low value "
    "signals look-ahead/backfill, in which case do not trust the comparison)."
)

_FFTODAY_NOTE = (
    "FFToday weekly projections (free public archive, back to 2010). A third "
    "independent projector, distinct from FantasyPros' current-roster-filtered "
    "historical pages (see todo/new-sources-research-2026-06.md): FFToday serves "
    "the genuine historical slate with correct historical teams and retired "
    "players. Offense only (QB/RB/WR/TE); no K/DST grid. FFToday has no fumble "
    "column, so fumbles_lost is 0 (a ~0.1 pt/game contributor)."
)


# ---------- Expert sources ---------------------------------------------------


@dataclass(frozen=True)
class ExpertSource:
    """One comparable expert: how to load its raw projections and project them.

    ``load(seasons) -> raw DataFrame``; ``project(raw, pos, scoring_format) ->
    [player_id, season, week, expert_pred_total]``. ``skipped`` lists positions the
    source cannot cover.
    """

    name: str
    label: str
    load: Callable[[Sequence[int]], pd.DataFrame]
    project: Callable[[pd.DataFrame, str, str], pd.DataFrame] = project_expert_comparison
    skipped: frozenset[str] = field(default_factory=frozenset)
    note: str = ""


def _json_default(o):
    """Strict serializer for ``json.dump`` — handles numpy scalars + arrays."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable: {o!r}")


def lookahead_seasons(actual: pd.Series, projection: pd.Series, season: pd.Series) -> set[int]:
    """Flag copied results and seasons without measurable residual variation.

    A partial backfill can leave the residual standard deviation looking normal.
    In the historical archive at least 40% of backfilled rows were within half a
    point of the actual score, compared with at most 18% for genuine forecasts.
    """
    residual = actual.astype(float) - projection.astype(float)
    near_exact = (residual.abs() < 0.5).groupby(season).mean()
    spread = residual.groupby(season).std()
    flagged = (near_exact > 0.30) | ~np.isfinite(spread) | spread.eq(0)
    return set(map(int, spread.index[flagged]))


def _build_experts(
    sleeper_loader=None, fftoday_loader=None, espn_loader=None
) -> list[ExpertSource]:
    """Internal comparison sources. NFL.com remains display-only."""
    return [
        ExpertSource(
            name="sleeper",
            label="Sleeper (RotoWire)",
            load=sleeper_loader or load_sleeper_with_gsis_id,
            skipped=frozenset({"K"}),  # offense + DST; K is totals-only (out of scope)
            note=_SLEEPER_NOTE,
        ),
        ExpertSource(
            name="fftoday",
            label="FFToday",
            load=fftoday_loader or load_fftoday_with_gsis_id,
            skipped=frozenset({"K", "DST"}),  # offense-only archive
            note=_FFTODAY_NOTE,
        ),
        ExpertSource(
            name="espn",
            label="ESPN",
            load=espn_loader or load_espn_with_gsis_id,
            note=ESPN_NOTE,
        ),
    ]


# ---------- Model-prediction sourcing ----------------------------------------


def load_experts(experts, eval_seasons):
    """Load each archive once. Report unavailable sources without suppressing others."""
    expert_raws: dict[str, pd.DataFrame | None] = {}
    for src in experts:
        print(f"\nLoading {src.label} projections for seasons {list(eval_seasons)}...")
        try:
            expert_raws[src.name] = src.load(list(eval_seasons))
        except (RuntimeError, OSError, ValueError, KeyError) as e:
            print(
                f"  WARN: {src.label} load failed ({type(e).__name__}: {e}); skipping this expert"
            )
            expert_raws[src.name] = None

    return expert_raws


def fresh_model_predictions(
    pos: str, eval_seasons: Sequence[int], scoring_format: str
) -> pd.DataFrame:
    """Run the position's pipeline and return its held-out ``test_df``.

    The pipeline's test split is fixed by config (``TEST_SEASONS``); ``eval_seasons``
    is honored downstream by filtering the join, so passing a season the pipeline
    didn't test on simply yields an empty overlap (surfaced as a skip).
    """
    result = run_position(pos, fresh=True)
    test_df = result.get("test_df")
    if test_df is None:
        raise KeyError(f"{pos} run() result has no 'test_df'")
    return comparison_model_totals(test_df, pos, scoring_format, rescore=True)


# ---------- Per-position comparison ------------------------------------------


def _wilcoxon_abs_error(e_model: np.ndarray, e_expert: np.ndarray) -> dict | None:
    """Wilcoxon signed-rank on |model error| - |expert error| (robustness check).

    Returns ``None`` when every paired difference is zero (Wilcoxon is undefined
    there) — e.g. degenerate fixtures.
    """
    from scipy.stats import wilcoxon

    diff = np.abs(e_model) - np.abs(e_expert)
    if np.allclose(diff, 0.0):
        return None
    res = wilcoxon(diff)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue)}


def _compare_one_position(
    pos: str,
    model_df: pd.DataFrame,
    expert_df: pd.DataFrame,
    expert_name: str,
    eval_seasons: Sequence[int],
    scoring_format: str,
    n_boot: int,
    seed: int,
) -> dict:
    """Build the head-to-head block for one (position, expert).

    ``expert_df`` is already projected to ``[player_id, season, week,
    expert_pred_total]`` by the source's ``project`` callable.
    """
    if reason := EXCLUDED_SOURCES.get(pos, {}).get(expert_name.lower()):
        return {"position": pos, "expert_name": expert_name, "skipped": True, "reason": reason}
    eval_set = {int(s) for s in eval_seasons}
    model_df = comparison_model_totals(regular_season_rows(model_df), pos, scoring_format)

    model_col = next((c for c in _MODEL_PRED_COLS if c in model_df.columns), None)
    if model_col is None:
        return {
            "position": pos,
            "expert_name": expert_name,
            "skipped": True,
            "reason": f"model test_df has no prediction column {list(_MODEL_PRED_COLS)}",
        }
    needed = set(_KEY_COLS) | {"fantasy_points", model_col}
    missing = needed - set(model_df.columns)
    if missing:
        return {
            "position": pos,
            "expert_name": expert_name,
            "skipped": True,
            "reason": f"model test_df missing {sorted(missing)}",
        }

    model = model_df[list(needed)].copy()
    model["fantasy_points"] = comparison_actuals(model_df, pos, scoring_format)
    model = normalize_keys(model)
    model = model[model["season"].isin(eval_set)]

    if expert_df is None or expert_df.empty:
        return {
            "position": pos,
            "expert_name": expert_name,
            "skipped": True,
            "reason": f"no {expert_name} projections for {pos}",
        }
    expert = normalize_keys(expert_df[[*_KEY_COLS, _EXPERT_PRED_COL]])
    joined = model.merge(expert, on=_KEY_COLS, how="inner", validate="one_to_one")
    compared = ["fantasy_points", model_col, _EXPERT_PRED_COL]
    joined[compared] = joined[compared].apply(pd.to_numeric, errors="coerce")
    joined = joined.loc[np.isfinite(joined[compared]).all(axis=1)]
    if joined.empty:
        return {
            "position": pos,
            "expert_name": expert_name,
            "skipped": True,
            "reason": f"no finite shared player-week actuals and forecasts for {pos}",
            "status": "unavailable",
            "n_matched": 0,
        }

    actual = joined["fantasy_points"].to_numpy(dtype=float)
    model_pred = joined[model_col].to_numpy(dtype=float)
    expert_pred = joined[_EXPERT_PRED_COL].to_numpy(dtype=float)
    e_model = model_pred - actual
    e_expert = expert_pred - actual

    model_metrics = compute_metrics(actual, model_pred)
    expert_metrics = compute_metrics(actual, expert_pred)

    model_rank = compute_ranking_metrics(
        joined, pred_col=model_col, true_col="fantasy_points", top_k=TOP_K_RANKING
    )
    expert_rank = compute_ranking_metrics(
        joined, pred_col=_EXPERT_PRED_COL, true_col="fantasy_points", top_k=TOP_K_RANKING
    )

    groups = joined["player_id"].to_numpy()
    boot_rmse = paired_bootstrap_metric_ci(
        e_model, e_expert, metric="rmse", groups=groups, n_boot=n_boot, seed=seed
    )
    boot_mae = paired_bootstrap_metric_ci(
        e_model, e_expert, metric="mae", groups=groups, n_boot=n_boot, seed=seed
    )

    return {
        "position": pos,
        "expert_name": expert_name,
        "n_matched": int(len(joined)),
        "actual_basis": ACTUAL_BASIS,
        "scoring_components": list(scoring_components(pos)),
        "model_col": model_col,
        "model": {
            "rmse": model_metrics["rmse"],
            "mae": model_metrics["mae"],
            "r2": model_metrics["r2"],
            "top_k_hit_rate": model_rank["season_avg_hit_rate"],
            "spearman": model_rank["season_avg_spearman"],
        },
        "expert": {
            "rmse": expert_metrics["rmse"],
            "mae": expert_metrics["mae"],
            "r2": expert_metrics["r2"],
            "top_k_hit_rate": expert_rank["season_avg_hit_rate"],
            "spearman": expert_rank["season_avg_spearman"],
        },
        # delta = model - expert; negative ⇒ model better.
        "delta_rmse": {
            "value": boot_rmse["delta"],
            "ci_lo": boot_rmse["lo"],
            "ci_hi": boot_rmse["hi"],
        },
        "delta_mae": {"value": boot_mae["delta"], "ci_lo": boot_mae["lo"], "ci_hi": boot_mae["hi"]},
        "dm_rmse": diebold_mariano_test(e_model, e_expert, power=2),
        "dm_mae": diebold_mariano_test(e_model, e_expert, power=1),
        "bootstrap_rmse": boot_rmse,
        "bootstrap_mae": boot_mae,
        "wilcoxon_abs_error": _wilcoxon_abs_error(e_model, e_expert),
        "top_k": int(TOP_K_RANKING),
    }


# ---------- Printing ---------------------------------------------------------


def _fmt(x: float, width: int = 8, prec: int = 3) -> str:
    """Right-aligned float, or a placeholder for NaN/None."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return f"{'-':>{width}}"
    return f"{x:>{width}.{prec}f}"


def _print_expert_table(
    label: str, note: str, blocks: list[dict], eval_seasons: Sequence[int], scoring_format: str
) -> None:
    season_label = "+".join(str(s) for s in eval_seasons)
    print("\n" + "=" * 100)
    print(f"Model vs {label} — head-to-head ({scoring_format.upper()}, {season_label})")
    print("  Δ = model − expert. Negative values favor the model on that metric.")
    print("  95% intervals use a player-clustered bootstrap.")
    if note:
        print(f"  note: {note}")
    print("=" * 100)
    header = (
        f"{'Pos':<5}{'n':>6}{'Metric':>8}{'Model':>8}{'Expert':>8}{'Δ':>8}"
        f"{'[95% CI]':>18}{'DM_p':>8}{'M_top':>7}{'E_top':>7}{'M_ρ':>7}{'E_ρ':>7}"
    )
    print(header)
    print("-" * 100)
    for b in blocks:
        pos = b["position"]
        if b.get("skipped") or "model" not in b:
            print(f"{pos:<5}{'(skipped)':>10}  {b.get('reason', '')}")
            continue
        rankings = (
            f"{_fmt(b['model']['top_k_hit_rate'], 7)}{_fmt(b['expert']['top_k_hit_rate'], 7)}"
            f"{_fmt(b['model']['spearman'], 7)}{_fmt(b['expert']['spearman'], 7)}"
        )
        for metric in ("rmse", "mae"):
            delta = b[f"delta_{metric}"]
            ci = f"[{delta['ci_lo']:.2f},{delta['ci_hi']:.2f}]"
            dm_p = b[f"dm_{metric}"]["p_value"]
            print(
                f"{pos:<5}{b['n_matched']:>6d}{metric.upper():>8}"
                f"{_fmt(b['model'][metric])}{_fmt(b['expert'][metric])}"
                f"{_fmt(delta['value'])}{ci:>18}{_fmt(dm_p)}"
                f"{rankings if metric == 'rmse' else ''}"
            )
    print("=" * 100)


def _print_summary(experts_out: dict, eval_seasons: Sequence[int], scoring_format: str) -> None:
    for edata in experts_out.values():
        _print_expert_table(
            edata["label"],
            edata["note"],
            list(edata["positions"].values()),
            eval_seasons,
            scoring_format,
        )


# ---------- Entry point ------------------------------------------------------


def main(
    eval_seasons: Sequence[int] = EVAL_SEASONS_DEFAULT,
    scoring_format: str = SCORING_FORMAT_DEFAULT,
    positions: Sequence[str] = TARGET_POSITIONS_DEFAULT,
    output_dir: str = OUTPUT_DIR_DEFAULT,
    *,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED_DEFAULT,
    model_preds_loader=None,
    sleeper_loader=None,
    fftoday_loader=None,
    espn_loader=None,
) -> dict:
    """Run the model-vs-experts comparison, print + write JSON, return the result."""
    eval_seasons = tuple(int(s) for s in eval_seasons)
    if model_preds_loader is None:
        model_preds_loader = fresh_model_predictions
    experts = _build_experts(sleeper_loader, fftoday_loader, espn_loader)

    expert_raws = load_experts(experts, eval_seasons)
    experts_out: dict[str, dict] = {
        src.name: {"label": src.label, "note": src.note, "positions": {}} for src in experts
    }

    for pos in positions:
        print(f"\n{'#' * 60}\n# {pos}\n{'#' * 60}")
        needs_model = any(pos not in src.skipped for src in experts)
        model_df = model_preds_loader(pos, eval_seasons, scoring_format) if needs_model else None
        for src in experts:
            out_positions = experts_out[src.name]["positions"]
            if pos in src.skipped:
                out_positions[pos] = {
                    "position": pos,
                    "expert_name": src.name,
                    "skipped": True,
                    "reason": f"{src.label} has no {pos} projections",
                }
                continue
            if expert_raws[src.name] is None:
                out_positions[pos] = {
                    "position": pos,
                    "expert_name": src.name,
                    "skipped": True,
                    "reason": f"{src.label} projections unavailable",
                }
                continue
            expert_df = src.project(expert_raws[src.name], pos, scoring_format)
            block = _compare_one_position(
                pos, model_df, expert_df, src.name, eval_seasons, scoring_format, n_boot, seed
            )
            out_positions[pos] = block

    result = {
        "generated_at": datetime.now(UTC).isoformat(),
        "eval_seasons": list(eval_seasons),
        "scoring": scoring_format,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "experts": experts_out,
    }

    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "expert_comparison.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=_json_default)
    print(f"\nWrote {out_path}")

    _print_summary(experts_out, eval_seasons, scoring_format)
    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Our model vs RotoWire, FFToday and ESPN — RMSE/MAE + ranking + paired significance"
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=list(EVAL_SEASONS_DEFAULT),
        help=f"Seasons to evaluate; should match the model's test split (default: TEST_SEASONS = {list(EVAL_SEASONS_DEFAULT)})",
    )
    parser.add_argument(
        "--scoring-format",
        default=SCORING_FORMAT_DEFAULT,
        choices=["ppr", "half_ppr", "standard"],
        help="Scoring format for actuals and both forecast sides, rescored from raw stats.",
    )
    parser.add_argument(
        "--positions",
        nargs="+",
        default=list(TARGET_POSITIONS_DEFAULT),
        choices=list(TARGET_POSITIONS_DEFAULT),
        metavar="POS",
        help="Positions to evaluate (default: all). Per expert, unsupported positions are skipped "
        "(RotoWire: no K; FFToday: offense only; ESPN: all six).",
    )
    parser.add_argument("--output-dir", default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--n-boot", type=int, default=N_BOOT_DEFAULT, help="Bootstrap replicates")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT, help="Bootstrap PRNG seed")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(
        eval_seasons=tuple(args.seasons),
        scoring_format=args.scoring_format,
        positions=tuple(args.positions),
        output_dir=args.output_dir,
        n_boot=args.n_boot,
        seed=args.seed,
    )
