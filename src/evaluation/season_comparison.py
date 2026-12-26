"""Compare frozen training procedures on identical regular-season player-weeks.

Inputs are already scored on the shared PPR components. The caller chooses
the served model before evaluation. These diagnostics do not decide promotion
or award expert verdicts.
"""

from __future__ import annotations

import json
import math
from itertools import product
from statistics import mean, stdev

import numpy as np
import pandas as pd

from src.evaluation.metrics import MODELS
from src.evaluation.ranking import weekly_ranking_metrics
from src.evaluation.records import evaluation_data_identity

_NAMES = {col.removeprefix("pred_").removesuffix("_total"): name for name, col in MODELS.items()}
_ERRORS = ("mae", "rmse", "bias")
_PROTECTED = ("weekly_depth_starters", "elite_top24", "weekly_reference_top24")
_DRAWS = 2000
_RANDOM_SEED = 20260925


def _frame(record):
    season = record["season"]
    df = pd.DataFrame.from_records(record["rows"])
    if not {"player_id", "season", "week", "actual", "prediction"}.issubset(df):
        raise ValueError("Missing identity or scores in evaluation rows")
    if df.empty or any(
        not isinstance(p, str) or not p.strip() or p != p.strip() for p in df["player_id"]
    ):
        raise ValueError("Expected a nonempty slate with player identities")
    if (
        not df.season.eq(season).all()
        or not pd.api.types.is_integer_dtype(df.week)
        or not df.week.between(1, 18 if season >= 2021 else 17).all()
        or any(c in df and not df[c].eq("REG").all() for c in ("game_type", "season_type"))
    ):
        raise ValueError("Rows must belong to the scored regular season")
    if df.duplicated(["player_id", "week"]).any():
        raise ValueError("Duplicate player-week in scored rows")
    for col in ("actual", "prediction"):
        df[col] = df[col].astype(float)
        if not np.isfinite(df[col]).all():
            raise ValueError(f"Nonfinite scored {col}")
    return df.sort_values(["week", "player_id"], ignore_index=True).rename(
        columns={"actual": "fantasy_points"}
    )


def _index(records, expected):
    index, truths, models, identities, provenance = {}, {}, {}, {}, {}
    for r in records:
        key = (r["position"], r["season"], r["seed"], r["variant"])
        pos, year, seed, _ = key
        if key not in expected or key in index:
            raise ValueError(f"Unexpected or duplicate campaign cell {key}")
        if r["model"] not in _NAMES or models.setdefault(pos, r["model"]) != r["model"]:
            raise ValueError(f"Inconsistent served model {key}")
        info = r.get("provenance") or {}
        fields = ("code_id", "data_id", "policy_id", "execution")
        if not all(info.get(f) for f in fields):
            raise ValueError(f"Incomplete provenance {key}")
        execution = info["execution"]
        if isinstance(execution, dict):
            if execution.get("seed", seed) != seed:
                raise ValueError(f"Inconsistent execution seed {key}")
            execution = {k: v for k, v in execution.items() if k != "seed"}
        common = (info["code_id"], info["data_id"], info["policy_id"], execution)
        if identities.setdefault(pos, common) != common:
            raise ValueError(f"Inconsistent campaign provenance {key}")
        signature = json.dumps(info, sort_keys=True, allow_nan=False)
        if provenance.setdefault((pos, year, seed), signature) != signature:
            raise ValueError(f"Unmatched pair provenance {key}")
        frame = _frame(r)
        truth = frame[["player_id", "week", "fantasy_points"]]
        if not truths.setdefault((pos, year), truth).equals(truth):
            raise ValueError(f"Mismatched player-weeks or actuals {key}")
        ranking = weekly_ranking_metrics(frame, {"model": "prediction"})["model"]
        index[key] = (r, frame, ranking)
    return index


def _delta(a, b):
    differences = [right - left for left, right in zip(a, b, strict=True)]
    return {
        "baseline": mean(a),
        "candidate": mean(b),
        "delta_mean": mean(differences),
        "delta_sd": stdev(differences) if len(differences) > 1 else None,
        "paired_deltas": differences,
    }


def _week_draws(errors, weeks, year):
    """Resample whole weeks jointly across policies AND seeds within one year.

    errors has shape (2, n_seeds, n_rows), sorted by week. Weight each
    observation equally inside a draw even when bye weeks differ in size.
    Compute RMSE per seed before averaging. A separate random stream for
    each year allows combining draws with equal weight across fixed years.
    """
    _, starts, counts = np.unique(weeks, return_index=True, return_counts=True)
    if len(counts) < 2:
        return {}
    rng = np.random.default_rng([_RANDOM_SEED, year])
    draws = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=_DRAWS)
    totals = draws @ counts
    samples = {}
    for metric, losses in (("mae", np.abs(errors)), ("rmse", errors**2)):
        # Sufficient statistics keep the cost proportional to weeks per draw.
        scores = (np.add.reduceat(losses, starts, axis=-1) @ draws.T) / totals
        if metric == "rmse":
            scores = np.sqrt(scores)
        samples[metric] = (scores[1] - scores[0]).mean(axis=0)
    return samples


def _cohort(records, name, label):
    blocks = [(r.get("cohorts") or {}).get(name) or {} for r in records]
    # Fields include the row/truth hash, reference version and scoring basis.
    # Eligibility can change with fit history, e.g. unseen_in_fit.
    metadata = [{k: v for k, v in block.items() if k != "models"} for block in blocks]
    if any(item != metadata[0] for item in metadata):
        return {"status": "unavailable", "reason": "unmatched_cohorts", "evidence": metadata}
    meta = metadata[0]
    if meta.get("status") in ("partial", "unavailable"):
        return meta
    n = meta.get("n")
    if meta.get("status") != "available" or not n or not meta.get("cohort_hash"):
        return {**meta, "status": "unavailable", "reason": "missing_cohort_evidence"}
    scores = [block.get("models", {}).get(label, {}) for block in blocks]
    if any(
        item.get("n") != n
        or any(item.get(k) is None or not math.isfinite(item[k]) for k in _ERRORS)
        for item in scores
    ):
        return {**meta, "status": "unavailable", "reason": "incomplete_model_scores"}
    mid = len(scores) // 2
    return {
        **meta,
        "status": "available",
        "metrics": {
            k: _delta([s[k] for s in scores[:mid]], [s[k] for s in scores[mid:]]) for k in _ERRORS
        },
    }


def _error_metrics(errors):
    return {
        "mae": _delta(*np.abs(errors).mean(axis=-1).tolist()),
        "rmse": _delta(*np.sqrt((errors**2).mean(axis=-1)).tolist()),
        "bias": _delta(*errors.mean(axis=-1).tolist()),
    }


def _annual(cells, year):
    # The first half contains baselines in declared seed order, then candidates.
    records, frames, ranking = zip(*cells, strict=True)
    base = frames[0]
    weeks = base.week.to_numpy()
    errors = np.stack([(f.prediction - f.fantasy_points).to_numpy() for f in frames]).reshape(
        2, -1, len(base)
    )
    metrics = _error_metrics(errors)
    weekly = [
        {
            "week": int(w),
            "n": int((weeks == w).sum()),
            "metrics": _error_metrics(errors[..., weeks == w]),
        }
        for w in np.unique(weeks)
    ]
    draws = _week_draws(errors, weeks, year)
    for name in ("mae", "rmse"):
        metrics[name]["week_ci95"] = (
            np.percentile(draws[name], [2.5, 97.5]).tolist() if name in draws else None
        )
    mid = len(frames) // 2
    for name in ("lineup_regret", "hit_rate", "points_captured"):
        metrics[name] = (
            _delta([s[name] for s in ranking[:mid]], [s[name] for s in ranking[mid:]])
            if ranking[0]["n_weeks"]
            else None
        )
    names = set(_PROTECTED).union(*(r.get("cohorts") or {} for r in records))
    cohorts = {
        name: _cohort(records, name, _NAMES[records[0]["model"]])
        for name in sorted(names - {"weekly_actual_top24"})
    }
    missing = sorted(set(range(1, 19 if year >= 2021 else 18)) - set(weeks))
    issues = [name for name in _PROTECTED if cohorts[name]["status"] != "available"]
    protected_increases = [
        f"{name}.{metric}"
        for name in _PROTECTED
        if name not in issues
        for metric in ("mae", "rmse")
        if cohorts[name]["metrics"][metric]["delta_mean"] > 0
    ]
    unavailable = {r.get("unavailable_actuals", 0) for r in records}
    if len(unavailable) != 1:
        raise ValueError(f"Inconsistent actual coverage for {year}")
    return {
        "season": year,
        "evaluation_data_id": evaluation_data_identity(base),
        "n": len(base),
        "unavailable_actuals": unavailable.pop(),
        "weeks": base.week.nunique(),
        "by_week": weekly,
        "missing_weeks": missing,
        "ranked_weeks": ranking[0]["n_weeks"],
        "metrics": metrics,
        "cohorts": cohorts,
        "incomplete_cohorts": issues,
        "protected_error_increases": protected_increases,
    }, draws


def _aggregate(annual, draws):
    summary = {}
    for metric in annual[0]["metrics"]:
        values = [r["metrics"][metric] for r in annual]
        if any(v is None for v in values):
            summary[metric] = None
            continue
        deltas = [v["delta_mean"] for v in values]
        item = {k: mean(v[k] for v in values) for k in ("baseline", "candidate", "delta_mean")}
        item["season_sd"] = stdev(deltas) if len(deltas) > 1 else None
        if metric in ("mae", "rmse"):
            worst = annual[int(np.argmax(deltas))]
            item["worst_season"] = worst["season"]
            item["worst_delta"] = max(deltas)
            item["week_ci95"] = (
                np.percentile(np.mean([d[metric] for d in draws], axis=0), [2.5, 97.5]).tolist()
                if all(metric in d for d in draws)
                else None
            )
        summary[metric] = item
    return summary


def summarize_comparison(
    records: list[dict],
    *,
    seeds: list[int],
    seasons: list[int],
    positions: list[str],
    variants: list[str],
) -> dict:
    """Pair a declared grid. Missing cells are reported and suppress aggregate scores.

    Rows carry player_id, season, week, actual and prediction. Provenance is
    common to a pair, excluding arm-specific model and training-data identities.
    Input order has no effect. All paired delta arrays follow the declared seeds.
    """
    if "baseline" not in variants or any(
        not axis or len(axis) != len(set(axis)) for axis in (positions, seasons, seeds, variants)
    ):
        raise ValueError("Expected distinct nonempty grid axes including baseline")
    expected = set(product(positions, seasons, seeds, variants))
    index = _index(records, expected)
    missing = [
        dict(position=p, season=y, seed=s, variant=v)
        for p, y, s, v in sorted(expected - index.keys())
    ]
    comparisons, window_comparisons = [], []
    pairs = [("baseline", v) for v in variants if v != "baseline"]
    if {"refit", "refit6"}.issubset(variants):
        pairs.append(("refit", "refit6"))
    for pos, (control, variant) in product(positions, pairs):
        annual, draws = [], []
        for year in seasons:
            keys = [(pos, year, s, v) for v in (control, variant) for s in seeds]
            if not all(k in index for k in keys):
                continue
            result, samples = _annual([index[k] for k in keys], year)
            annual.append(result)
            draws.append(samples)
        complete = len(annual) == len(seasons)
        target = comparisons if control == "baseline" else window_comparisons
        target.append(
            {
                "position": pos,
                "model": next((r["model"] for r in records if r["position"] == pos), None),
                "baseline": control,
                "variant": variant,
                "by_season": annual,
                "equal_season": _aggregate(annual, draws) if complete else None,
                "coverage_complete": complete
                and all(
                    not row["missing_weeks"]
                    and not row["incomplete_cohorts"]
                    and not row["unavailable_actuals"]
                    for row in annual
                ),
            }
        )
    return {
        "complete": not missing,
        "coverage_complete": bool(comparisons) and all(c["coverage_complete"] for c in comparisons),
        "missing": missing,
        "expected_records": len(expected),
        "seeds": seeds,
        "seasons": seasons,
        "delta": "candidate_minus_baseline",
        "ranking_k": 24,
        "bootstrap": {"unit": "week_within_fixed_season", "draws": _DRAWS, "seed": _RANDOM_SEED},
        "comparisons": comparisons,
        "window_comparisons": window_comparisons,
    }
