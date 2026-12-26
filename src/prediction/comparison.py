"""Grade cached forecasts on shared player-week samples.

Scores and cohort membership use the forecasts, projected components and pregame
reference. The source notes below describe the archived forecasts.
"""

import numpy as np
import pandas as pd

from src.contracts.api import POSITIONS as COMPARISON_POSITIONS
from src.contracts.api import SERVED_MODEL_CHAIN
from src.contracts.serialization import (
    _EXPERT_PRED_PREFIXES,
    _MODEL_PRED_PREFIXES,
    _ROW_PRED_PREFIXES,
    _actual_col,
    _pred_col,
)
from src.evaluation.metrics import compute_metrics
from src.shared.comparison_scoring import (
    ACTUAL_BASIS,
    EXCLUDED_SOURCES,
    score_actual_components,
    scoring_components,
)
from src.shared.comparison_uncertainty import (
    NOT_APPLICABLE_COHORTS,
    group_gap_intervals,
    served_gap,
)
from src.shared.evaluation_cohorts import (
    depth_chart_starters,
    elite_selection,
    load_reference,
    reference_selection,
    regular_season_rows,
    seasonal_top_mask,
    weekly_ranking_metrics,
)
from src.shared.expert_eligibility import eligible_forecast_rows

EXPERTS_META = {
    "model": {"train": "2013-2023", "val": "2024", "test": "2025"},
    "nflcom": {
        "label": "NFL.com",
        "note": "NFL.com weekly projections from the hvpkod/NFL-Data archive, shown for reference but not graded. The archive reproduces RotoWire’s projection series (94% of 2025 passing-yard forecasts match within 0.01), and 10 of 18 weekly files were captured before the final injury report. Rostered players without a projection appear as all-zero rows and are missing forecasts, never zeros. No DST projections.",
        "seasons": "2025",
    },
    "rotowire": {
        "label": "RotoWire",
        "note": "RotoWire projections via Sleeper's unofficial API — a single provider, not a consensus. Unprojected roster placeholders are dropped (K is out of scope).",
        "seasons": "2025",
    },
    "espn": {
        "label": "ESPN",
        "note": "ESPN weekly raw-stat projections, rescored with our position-specific rules (including field-goal yardage and DST tiers), rather than ESPN's stock points. Archive available from 2018; incomplete 2023 Week 1 is excluded. Missing projections stay missing. Historical kickoff-snapshot provenance is unverified.",
        "seasons": "2025",
    },
}

# Headline first. Depth-chart starters and prior-season elite are selected by
# neither outcomes nor any graded forecast; the expert reference is a secondary
# view because selecting on a source's own forecasts penalizes that source.
COMPARISON_SUBSETS = (
    "weekly_depth_starters",
    "all",
    "elite_top24",
    "weekly_reference_top24",
    "top30",
    "top12",
)


def _shared_rows(frame, scoring, columns=None):
    """One intersection for every available displayed source.

    A projected zero is a forecast. All-zero provider placeholder rows were
    already made unavailable when their comparison totals were built.
    """
    actual = _actual_col(scoring)
    columns = (
        columns
        if columns is not None
        else {
            prefix: _pred_col(prefix, scoring)
            for prefix in _ROW_PRED_PREFIXES
            if _pred_col(prefix, scoring) in frame
            and np.isfinite(pd.to_numeric(frame[_pred_col(prefix, scoring)], errors="coerce")).any()
        }
    )
    data = frame.copy()
    if not columns:
        return data.iloc[:0], columns
    for col in [actual, *columns.values()]:
        data[col] = pd.to_numeric(data[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    common = data.dropna(subset=[actual, *columns.values()])
    return common, columns


def comparison_tables(results, scoring="ppr", *, reference=None):
    """Shared-component, regular-season, same-player-week accuracy for every source.

    The headline cohort is the pregame depth-chart starters, and ``elite_top24``
    uses prior-season importance: neither is selected by outcomes or by any graded
    forecast. The archived expert reference remains a secondary view selected
    before coverage from the full pregame forecast pool. Seasonal cohorts are
    selected before coverage from regular-season actuals and are retrospective.
    Forecast-free cohorts carry paired bootstrap intervals; the verdict grades the
    served model (the first graded model in ``SERVED_MODEL_CHAIN``) against the
    best expert, and the best-of-four gap is context. Cohorts selected on outcomes
    or by a graded expert's own forecasts (``NOT_APPLICABLE_COHORTS``) report
    cells but no verdict.
    """
    subsets = {name: {} for name in COMPARISON_SUBSETS}
    coverage = {name: {} for name in COMPARISON_SUBSETS}
    quartiles = {}
    rankings = {}
    if reference is None:
        reference = load_reference()
    for pos in COMPARISON_POSITIONS:
        empty = {source: None for source in _ROW_PRED_PREFIXES}
        df = None if results is None else regular_season_rows(results[results["position"].eq(pos)])
        if df is None or df.empty:
            for name in COMPARISON_SUBSETS:
                subsets[name][pos] = dict(empty)
                coverage[name][pos] = {
                    "status": "unavailable",
                    "n": 0,
                    "reason": "predictions_missing",
                }
            quartiles[pos] = None
            rankings[pos] = {}
            continue
        df = df.copy()
        df["player_id"] = df["player_id"].astype(str)
        actual = _actual_col(scoring)
        df[actual] = score_actual_components(df, pos, scoring, prefix="actual_")
        df["fantasy_points"] = df[actual]
        if pos == "DST":
            # Native totals include a non-shared points-allowed tier. Dedicated
            # totals are built from full-precision heads before cache rounding.
            for source in _ROW_PRED_PREFIXES:
                df[_pred_col(source, scoring)] = df.get(_pred_col(source, "comparison"), np.nan)
        else:
            for source in _EXPERT_PRED_PREFIXES:
                df[_pred_col(source, scoring)] = df.get(
                    _pred_col(f"{source}_comparison", scoring), np.nan
                )
        for source in EXCLUDED_SOURCES.get(pos, {}):
            df[_pred_col(source, scoring)] = np.nan
        for source in _ROW_PRED_PREFIXES:
            col = _pred_col(source, scoring)
            if col in df:
                df.loc[~eligible_forecast_rows(df, source, pos), col] = np.nan
        if df[actual].notna().sum() == 0:
            for name in COMPARISON_SUBSETS:
                subsets[name][pos] = dict(empty)
                coverage[name][pos] = {
                    "status": "unavailable",
                    "n": 0,
                    "reason": "shared_actual_components_missing",
                    "actual_basis": ACTUAL_BASIS,
                    "scoring_components": list(scoring_components(pos)),
                }
            quartiles[pos] = None
            rankings[pos] = {}
            continue
        graded = df[df[actual].notna()]
        # Source admission and every metric use graded rows only; a source with
        # forecasts solely on ungraded rows must not blank the position.
        common_all, available_columns = _shared_rows(graded, scoring)
        excluded = EXCLUDED_SOURCES.get(pos, {})
        unavailable_sources = [
            prefix
            for prefix in _ROW_PRED_PREFIXES
            if prefix not in available_columns
            and prefix not in excluded
            and _pred_col(prefix, scoring) in graded
        ]
        df = graded
        masks, selection_meta = {}, {}
        masks["weekly_depth_starters"], selection_meta["weekly_depth_starters"] = (
            depth_chart_starters(df, pos)
        )
        masks["all"] = pd.Series(True, index=df.index)
        masks["elite_top24"], selection_meta["elite_top24"] = elite_selection(df, 24)
        masks["weekly_reference_top24"], ref_meta = reference_selection(pos, df, reference, 24)
        masks.update({f"top{n}": seasonal_top_mask(df, n) for n in (12, 30)})
        quartiles[pos] = _quartile_bias_from_results(common_all, scoring)
        rankings[pos] = weekly_ranking_metrics(common_all, available_columns)
        for name, mask in masks.items():
            cohort = df[mask]
            common, columns = _shared_rows(cohort, scoring, available_columns)
            cells = dict(empty)
            for prefix, col in columns.items():
                if not common.empty:
                    cells[prefix] = _accuracy_block(
                        common[actual].to_numpy(), common[col].to_numpy()
                    )
            subsets[name][pos] = cells
            if name in NOT_APPLICABLE_COHORTS:
                # Outcome- or forecast-selected rows: cells only, never a winner.
                uncertainty = {"status": "not_applicable", "reason": NOT_APPLICABLE_COHORTS[name]}
            else:
                # Paired, player-clustered intervals. The headline grades the served
                # model; the best-of-four gap is kept for context.
                uncertainty = group_gap_intervals(
                    common, actual, columns, _MODEL_PRED_PREFIXES, _EXPERT_PRED_PREFIXES
                )
                uncertainty["served_model"] = served_gap(
                    uncertainty, SERVED_MODEL_CHAIN.get(pos, ())
                )
            coverage[name][pos] = {
                "actual_basis": ACTUAL_BASIS,
                "scoring_components": list(scoring_components(pos)),
                "excluded_sources": EXCLUDED_SOURCES.get(pos, {}),
                "status": (
                    selection_meta.get(name, {}).get("status", "available")
                    if len(common)
                    else "unavailable"
                ),
                "n": int(len(common)),
                "cohort_n": int(len(cohort)),
                "sources": list(columns),
                "unavailable_sources": unavailable_sources,
                "source_n": {
                    prefix: int(cohort[col].notna().sum()) for prefix, col in columns.items()
                },
                **{k: v for k, v in selection_meta.get(name, {}).items() if k != "status"},
                # Presentation highlights a winner only when the served model's MAE
                # and RMSE intervals agree.
                "uncertainty": uncertainty,
            }
            if not columns:
                # Actuals without any finite forecast source are unavailable
                # coverage, not an available cohort with every metric blank.
                coverage[name][pos]["reason"] = "predictions_missing"
            if name in selection_meta and not len(common):
                coverage[name][pos].setdefault("reason", "no_common_forecast_rows")
            if name == "weekly_reference_top24":
                coverage[name][pos].update({k: v for k, v in ref_meta.items() if k != "status"})
                coverage[name][pos]["reference_status"] = ref_meta["status"]
                coverage[name][pos]["status"] = ref_meta["status"] if len(common) else "unavailable"
    return subsets, coverage, quartiles, rankings


def _accuracy_block(actual, prediction):
    metrics = compute_metrics(actual, prediction)
    residual = np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float)
    return {
        "rmse": round(float(metrics["rmse"]), 4),
        "mae": round(float(metrics["mae"]), 4),
        "r2": round(float(metrics["r2"]), 4) if np.isfinite(metrics["r2"]) else None,
        # pred - actual: positive over-predicts. MAE rewards median-like forecasts
        # on right-skewed points, so bias is shown beside MAE and RMSE.
        "bias": round(float(np.mean(residual)), 4),
        "n": int(len(actual)),
    }


# Quartile labels, lowest actual fantasy points to highest. Q4 is the "boom" tier.
_QUARTILE_LABELS = ("Q1", "Q2", "Q3", "Q4")


def _quartile_bias_from_results(sub, scoring):
    """Per-source signed bias on the same position and common rows as accuracy."""
    labels = _QUARTILE_LABELS
    if len(sub) < len(labels):
        return None
    actual = sub[_actual_col(scoring)].to_numpy()
    try:
        # Rank-based qcut: equal-frequency bins that never collapse on tied actuals
        # (mirrors the project-wide "signed bias by quartile" convention, e.g.
        # src/analysis/attn_weekly_accuracy.py / rmse_gap_decomposition._tiers).
        ranks = pd.Series(actual).rank(method="first")
        quartile = pd.qcut(ranks, len(labels), labels=labels).to_numpy().astype(object)
    except (ValueError, TypeError):
        return None

    out = {q: {} for q in labels}
    for prefix in _ROW_PRED_PREFIXES:
        pred_col = _pred_col(prefix, scoring)
        present = pred_col in sub.columns
        pred = sub[pred_col].to_numpy() if present else None
        for q in labels:
            if not present:
                out[q][prefix] = None
                continue
            mask = (quartile == q) & ~pd.isna(pred)
            n = int(mask.sum())
            if n == 0:
                out[q][prefix] = None
                continue
            resid = pred[mask].astype(float) - actual[mask].astype(float)
            out[q][prefix] = {
                "n": n,
                "rmse": round(float(np.sqrt(np.mean(resid**2))), 4),
                "mae": round(float(np.mean(np.abs(resid))), 4),
                "bias": round(float(np.mean(resid)), 4),
            }
    return out
