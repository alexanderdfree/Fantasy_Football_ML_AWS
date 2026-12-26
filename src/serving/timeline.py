"""Retrospective weekly evaluation of cached forecasts and a release changelog.

Each comparison group has a fixed source set matching the Comparison tab's
graded sources, so both surfaces grade one regular-season player-week
intersection on shared-component actuals for RMSE, MAE and per-model edges.
Models retain their own records throughout the season; no outcome-selected
winner is used to construct a track record. Each season edge carries a paired,
player-clustered bootstrap interval, so a positive point edge inside noise is
reported as a tie. Release entries remain historical.
"""

from __future__ import annotations

import json
import os
from functools import cache

import numpy as np
import pandas as pd

from src.config import TEST_SEASONS
from src.contracts.serialization import _MODEL_PRED_PREFIXES, _actual_col, _pred_col
from src.serving.state import core
from src.shared.comparison_scoring import (
    ACTUAL_BASIS,
    EXCLUDED_SOURCES,
    score_actual_components,
    scoring_components,
)
from src.shared.comparison_uncertainty import INFORMATION_SET_NOTE, METRICS, group_gap_intervals
from src.shared.comparison_uncertainty import METHOD as UNCERTAINTY_METHOD
from src.shared.evaluation_cohorts import regular_season_rows
from src.shared.expert_eligibility import eligible_forecast_rows

DEFAULT_METRIC = "rmse"
TIMELINE_GROUPS = {
    "offense": {
        "label": "Offense",
        "positions": ("QB", "RB", "WR", "TE"),
        # The two independent providers the Comparison tab grades. NFL.com is
        # the RotoWire series at uncontrolled capture times (EXCLUDED_SOURCES).
        "experts": ("rotowire", "espn"),
        "excluded_sources": {"nflcom": EXCLUDED_SOURCES["QB"]["nflcom"]},
    },
    "k": {
        "label": "Kickers",
        "positions": ("K",),
        "experts": ("espn",),
        "excluded_sources": {
            **EXCLUDED_SOURCES["K"],
            "rotowire": "RotoWire has no archived kicker forecasts in this data.",
        },
    },
    "dst": {
        "label": "D/ST",
        "positions": ("DST",),
        "experts": ("rotowire", "espn"),
        "excluded_sources": {"nflcom": "NFL.com has no archived D/ST forecasts in this data."},
    },
}
MODEL_LABELS = {
    "ridge": "Ridge",
    "nn": "Neural Net",
    "attn_nn": "Attention NN",
    "lgbm": "LightGBM",
    "nflcom": "NFL.com",
    "rotowire": "RotoWire",
    "espn": "ESPN",
}

_RELEASE_CHANGELOG_PATH = os.path.join(os.path.dirname(__file__), "release_changelog.json")
_RELEASE_REQUIRED_KEYS = {"version", "date", "family", "model", "title", "summary"}


@cache
def load_release_changelog() -> list[dict]:
    """Read valid owner-curated entries newest first, once per worker."""
    try:
        with open(_RELEASE_CHANGELOG_PATH) as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return []
    # Dated releases may record only MAE. Never infer one error from the other.
    entries = [
        e
        for e in raw
        if isinstance(e, dict)
        and _RELEASE_REQUIRED_KEYS.issubset(e)
        and any(isinstance(e.get(metric), int | float) for metric in METRICS)
    ]
    return sorted(entries, key=lambda e: str(e["date"]), reverse=True)


def _matched_metrics(frame, scoring, sources, experts, metric):
    """Reduce a single common row set, retaining unrounded errors for win counts."""
    actual = _actual_col(scoring)
    columns = {source: _pred_col(source, scoring) for source in sources}
    values = (
        frame.reindex(columns=[actual, *columns.values()])
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )
    common = values.dropna()
    actual_n = int(values[actual].notna().sum())
    source_n = {
        source: int((values[col].notna() & values[actual].notna()).sum())
        for source, col in columns.items()
    }
    scores = {name: dict.fromkeys(sources) for name in METRICS}
    edges = dict.fromkeys(_MODEL_PRED_PREFIXES)
    if not common.empty:
        truth = common[actual].to_numpy(dtype=float)
        for source, col in columns.items():
            error = common[col].to_numpy(dtype=float) - truth
            scores["rmse"][source] = float(np.sqrt(np.mean(error**2)))
            scores["mae"][source] = float(np.mean(np.abs(error)))
        selected = scores[metric]
        best_expert = min(selected[expert] for expert in experts)
        edges = {model: best_expert - selected[model] for model in _MODEL_PRED_PREFIXES}
    unavailable = [source for source, n in source_n.items() if not n]
    reason = None
    if frame.empty:
        reason = "no_regular_season_rows"
    elif not actual_n:
        reason = "shared_actual_components_missing"
    elif not len(common):
        reason = "required_forecasts_missing" if unavailable else "no_common_source_rows"
    return {
        "n": int(len(common)),
        "cohort_n": int(len(frame)),
        "actual_n": actual_n,
        "source_n": source_n,
        "unavailable_sources": unavailable,
        "status": "available" if len(common) else "unavailable",
        "reason": reason,
        **scores,
        "edges": edges,
    }


def _season_edge_intervals(frame, scoring, sources, experts, metric) -> dict:
    """Each model's season edge (best expert error minus model error) with a paired CI.

    The best expert is chosen inside every bootstrap replicate, matching the
    edge definition. ``verdict`` is ``model`` only when the whole interval is
    positive, ``experts`` when it is wholly negative, and ``tie`` otherwise.
    """
    if frame.empty or "player_id" not in frame:
        return {}
    columns = {source: _pred_col(source, scoring) for source in sources}
    gaps = group_gap_intervals(frame, _actual_col(scoring), columns, _MODEL_PRED_PREFIXES, experts)
    if gaps.get("status") != "available":
        return {}
    verdicts = {"models": "model", "experts": "experts", "tie": "tie"}
    out = {}
    for model, cell in gaps[metric]["models"].items():
        low, high = cell["ci"]
        out[model] = {"ci": [round(-high, 4), round(-low, 4)], "verdict": verdicts[cell["verdict"]]}
    return out


def compute_timeline(
    scoring: str, group: str = "offense", season: int | None = None, metric: str = DEFAULT_METRIC
) -> dict:
    """One season and compatible position/source group; never mix their records."""
    results, _ = core._get_data(scoring)
    results = regular_season_rows(results)
    seasons = sorted(int(s) for s in results.get("season", pd.Series(dtype=int)).dropna().unique())
    if season is None:
        season = seasons[-1] if seasons else None
    config = TIMELINE_GROUPS[group]
    sources = (*_MODEL_PRED_PREFIXES, *config["experts"])
    weeks = []
    if not results.empty:
        results = results.loc[results["season"].eq(season)].copy()
        weeks = sorted(int(w) for w in results["week"].dropna().unique())
        results = results.loc[results["position"].isin(config["positions"])].copy()
    actual = _actual_col(scoring)
    results[actual] = np.nan
    for position in config["positions"]:
        if results.empty:
            break
        mask = results["position"].eq(position)
        results.loc[mask, actual] = score_actual_components(
            results.loc[mask], position, scoring, prefix="actual_"
        )
        for source in sources:
            column = _pred_col(source, scoring)
            if position == "DST":
                results.loc[mask, column] = results.loc[mask].get(
                    _pred_col(source, "comparison"), np.nan
                )
            elif source in config["experts"]:
                results.loc[mask, column] = results.loc[mask].get(
                    _pred_col(f"{source}_comparison", scoring), np.nan
                )
            eligible = eligible_forecast_rows(results.loc[mask], source, position)
            results.loc[eligible.index[~eligible], column] = np.nan

    weekly = []
    wins = dict.fromkeys(_MODEL_PRED_PREFIXES, 0)
    for week in weeks:
        frame = results.loc[results["week"].eq(week)]
        metrics = _matched_metrics(frame, scoring, sources, config["experts"], metric)
        for model, edge in metrics["edges"].items():
            wins[model] += int(edge is not None and edge > 0)
        weekly.append({"week": int(week), **metrics})
    summary = _matched_metrics(results, scoring, sources, config["experts"], metric)
    summary["total_weeks"] = len(weekly)
    summary["evaluated_weeks"] = sum(w["status"] == "available" for w in weekly)
    intervals = _season_edge_intervals(results, scoring, sources, config["experts"], metric)
    summary["models"] = {
        model: {
            "rmse": summary["rmse"][model],
            "mae": summary["mae"][model],
            "edge": summary["edges"][model],
            "edge_ci": intervals.get(model, {}).get("ci"),
            "edge_verdict": intervals.get(model, {}).get("verdict"),
            "beat_experts": wins[model],
            "evaluated_weeks": summary["evaluated_weeks"],
        }
        for model in _MODEL_PRED_PREFIXES
    }
    return {
        "schema_version": 2,
        "metric": metric,
        "weekly": weekly,
        "summary": summary,
        "scoring": scoring,
        "season": season,
        "seasons": seasons,
        "group": group,
        "groups": [{"id": key, "label": value["label"]} for key, value in TIMELINE_GROUPS.items()],
        "positions": config["positions"],
        "sources": sources,
        "experts": config["experts"],
        "model_labels": MODEL_LABELS,
        "actual_basis": ACTUAL_BASIS,
        "scoring_components": {pos: scoring_components(pos) for pos in config["positions"]},
        "excluded_sources": config["excluded_sources"],
        "sample_basis": "shared_player_weeks",
        "edge_basis": "common_rows_per_model",
        # These intervals describe each model separately. The Comparison tab
        # alone adjudicates a winner under the paired, two-metric policy.
        "edge_uncertainty": {
            **UNCERTAINTY_METHOD,
            "metrics": [metric],
            "gap": "best_expert_minus_model_minimum_within_replicate",
            "winner_rule": (
                f"Each model's {metric.upper()} edge is labelled 'model' when its 95% "
                "interval is wholly positive, 'experts' when wholly negative and 'tie' "
                "otherwise. These labels describe interval direction only."
            ),
        },
        # The configured test season is the season A/B decisions are judged on.
        "evaluation_season_note": (
            f"Model changes were compared on the {season} season during development, so its "
            "record is a development-season backtest, not an untouched holdout."
            if season in TEST_SEASONS
            else None
        ),
        "information_set_note": INFORMATION_SET_NOTE,
    }
