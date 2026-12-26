"""Evaluation-only cohorts shared by serving, local runs, and Batch artifacts.

Reference ranks come from archived expert forecasts, never from actual outcomes
or the model being evaluated. Depth-chart starters and prior-season importance
use neither outcomes nor any forecast. This module does not fit models or fetch data.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CACHE_DIR, SEASONS
from src.evaluation import MODEL_COLUMNS
from src.evaluation.ranking import ranked_rows, weekly_ranking_metrics
from src.shared.comparison_scoring import (
    ACTUAL_BASIS,
    comparison_actuals,
    comparison_model_totals,
    scoring_components,
)

REFERENCE_FILENAME = "weekly_evaluation_reference_v1.parquet"
REFERENCE_VERSION = "shared_components_v4"
KEYS = ["player_id", "season", "week"]
DEPTH_CHART_COLUMN = "depth_chart_rank"
RAW_DEPTH_CHART_COLUMN = "depth_chart_rank_raw"
PRIOR_IMPORTANCE_COLUMN = "prior_season_mean_shared_component_points"
PRIOR_RANK_COLUMN = "prior_season_shared_component_rank"
TEAM_UNIT_POSITIONS = frozenset({"K", "DST"})


def regular_season_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Retain regular-season rows, including when an old cache lacks season_type."""
    out = frame.copy()
    for col in ("season_type", "game_type"):
        if col in out:
            out = out[out[col].eq("REG")]
    if "season" in out and "week" in out:
        season = pd.to_numeric(out["season"], errors="coerce")
        week = pd.to_numeric(out["week"], errors="coerce")
        out = out[week.ge(1) & week.le(np.where(season.ge(2021), 18, 17))]
    return out


def seasonal_top_mask(frame: pd.DataFrame, n: int, score: str = "fantasy_points") -> pd.Series:
    totals = frame.groupby(["season", "player_id"], as_index=False)[score].sum(min_count=1)
    top = ranked_rows(totals, score, ["season"], n)
    keys = pd.MultiIndex.from_frame(top[["season", "player_id"]])
    return pd.Series(
        pd.MultiIndex.from_frame(frame[["season", "player_id"]]).isin(keys), index=frame.index
    )


def reference_path(*, cache_dir: str | Path | None = None) -> Path:
    """Resolve this IO boundary against the explicit run's raw-data root.

    Evaluation mathematics remains independent of execution context. Only
    the optional local reference reader uses the legacy IO context bridge;
    standalone callers can supply a directory directly.
    """
    if cache_dir is None:
        from src.training.context import raw_data_dir

        cache_dir = raw_data_dir(CACHE_DIR)
    return Path(cache_dir) / REFERENCE_FILENAME


@lru_cache(maxsize=4)
def _read_reference(path: str, mtime_ns: int, size: int) -> pd.DataFrame:
    del mtime_ns, size
    return pd.read_parquet(path)


def load_reference(*, cache_dir: str | Path | None = None) -> pd.DataFrame | None:
    """Read a locally hydrated reference; missing data is explicit, never fetched here."""
    path = reference_path(cache_dir=cache_dir)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return _read_reference(str(path.resolve()), stat.st_mtime_ns, stat.st_size).copy()


def reference_coverage(position: str, season: int, *, reference_dir=None, reference=None) -> dict:
    """Check a whole origin in a proposed or existing archive before matching actuals."""
    weeks = list(range(1, 19 if season >= 2021 else 18))
    if reference is None:
        reference = load_reference(cache_dir=reference_dir)
    expected = pd.DataFrame({"season": season, "week": weeks, "player_id": ""})
    _, meta = reference_selection(position, expected, reference, 24)
    return {
        "position": position,
        "season": season,
        "expected_version": REFERENCE_VERSION,
        "expected_weeks": len(weeks),
        **meta,
    }


def reference_selection(position: str, frame: pd.DataFrame, reference: pd.DataFrame | None, n: int):
    """Join ranks selected on the FULL pregame slate, before dropping missing actuals."""
    empty = pd.Series(False, index=frame.index)
    if reference is None:
        return empty, {"status": "unavailable", "reason": "reference_artifact_missing"}
    required = {*KEYS, "position", "reference_rank", "reference_version"}
    if not required.issubset(reference):
        return empty, {"status": "unavailable", "reason": "reference_schema_missing"}
    ref = regular_season_rows(reference)
    ref = ref[ref["position"].eq(position) & ref["season"].isin(frame["season"].unique())]
    if ref.empty:
        return empty, {"status": "unavailable", "reason": "no_reference_for_evaluation_seasons"}
    versions = sorted(ref["reference_version"].dropna().astype(str).unique())
    ref = ref[ref["reference_version"].eq(REFERENCE_VERSION)]
    if ref.empty:
        return empty, {
            "status": "unavailable",
            "reason": "reference_version_mismatch",
            "available_versions": versions,
        }
    if ref.duplicated(KEYS).any():
        raise ValueError("Duplicate player-weeks in evaluation reference")
    weeks = pd.MultiIndex.from_frame(frame[["season", "week"]].drop_duplicates())
    available_weeks = pd.MultiIndex.from_frame(ref[["season", "week"]].drop_duplicates())
    missing = weeks.difference(available_weeks)
    ref = ref[pd.MultiIndex.from_frame(ref[["season", "week"]]).isin(weeks)]
    top = ref[ref["reference_rank"].le(n)]
    if (
        top.duplicated(["season", "week", "reference_rank"]).any()
        or not top["reference_rank"].isin(range(1, n + 1)).all()
    ):
        raise ValueError("Invalid or duplicate weekly reference ranks")
    incomplete = top.groupby(["season", "week"]).size().reindex(available_weeks, fill_value=0)
    incomplete = incomplete[incomplete.lt(n)].index.intersection(weeks)
    identity_cols = [c for c in [*KEYS, "reference_rank", "reference_pred"] if c in ref]
    digest = hashlib.sha256(
        ref[identity_cols].sort_values(KEYS).to_json(orient="values", double_precision=15).encode()
    ).hexdigest()
    selected = pd.MultiIndex.from_frame(top[KEYS])
    mask = pd.Series(pd.MultiIndex.from_frame(frame[KEYS]).isin(selected), index=frame.index)
    return mask, {
        "status": "partial" if len(missing) or len(incomplete) else "available",
        "reference_version": REFERENCE_VERSION,
        "reference_hash": digest,
        "reference_n": int(len(top)),
        "missing_reference_weeks": len(missing),
        "missing_weeks": [[int(y), int(w)] for y, w in missing],
        "short_slates": [[int(y), int(w)] for y, w in incomplete],
    }


def depth_chart_starters(frame: pd.DataFrame, position: str):
    """Pregame depth-chart starters: selected by neither outcomes nor any forecast.

    Offense rows qualify at ``depth_chart_rank == 1``: the latest depth-chart
    snapshot taken no later than game day. WR slots are ranked separately, so a
    team can list up to three starting receivers. Every K and D/ST row is its
    team's single unit for that game. Unknown ranks (-1 or missing) never qualify.
    A selector drawn from graded forecasts penalizes its own source (winner's
    curse), so the headline cohort must not come from any displayed source.
    """
    if position in TEAM_UNIT_POSITIONS:
        return (
            pd.Series(True, index=frame.index),
            {"status": "available", "selection_basis": "one_unit_per_team_game"},
        )
    column = RAW_DEPTH_CHART_COLUMN if RAW_DEPTH_CHART_COLUMN in frame else DEPTH_CHART_COLUMN
    if column not in frame:
        return pd.Series(pd.NA, dtype="boolean", index=frame.index), {
            "status": "unavailable",
            "reason": "depth_chart_missing",
            "unknown_membership": len(frame),
        }
    rank = pd.to_numeric(frame[column], errors="coerce")
    mask = rank.eq(1).astype("boolean").where(rank.ge(1) & np.isfinite(rank))
    unknown = int(mask.isna().sum())
    if not mask.any():
        return mask, {
            "status": "unavailable",
            "reason": "no_depth_chart_starters",
            "unknown_membership": unknown,
        }
    return mask, {
        "status": "partial" if unknown else "available",
        "selection_basis": "pregame_depth_chart_rank_1",
        "unknown_membership": unknown,
    }


def prior_season_standings(frame: pd.DataFrame, prior_frames, position: str) -> pd.DataFrame:
    """Attach prior-season means and ranks computed before restricting the slate.

    The entire previous season determines the order, including players who
    retire or miss the whole scored season. K/DST use their native provider.
    """
    columns = [PRIOR_IMPORTANCE_COLUMN, PRIOR_RANK_COLUMN]
    frames = [regular_season_rows(f) for f in prior_frames if f is not None and len(f)]
    if (
        not frames
        or not {"player_id", "season"}.issubset(frame)
        or any(not set(KEYS).issubset(f) for f in frames)
    ):
        return pd.DataFrame(np.nan, index=frame.index, columns=columns)
    # Score before concatenation. A concat of frames with different attrs can
    # lose their certified pre-fill actual availability.
    prior = pd.concat(
        [f[KEYS].assign(fantasy_points=comparison_actuals(f, position)) for f in frames]
    )
    prior = (
        prior.assign(player_id=prior["player_id"].astype(str))
        .drop_duplicates(KEYS, keep="last")
        .groupby(["player_id", "season"], as_index=False)["fantasy_points"]
        .mean()
        .dropna(subset=["fantasy_points"])
        .sort_values(["season", "fantasy_points", "player_id"], ascending=[True, False, True])
        .rename(columns={"fantasy_points": PRIOR_IMPORTANCE_COLUMN})
    )
    prior[PRIOR_RANK_COLUMN] = prior.groupby("season").cumcount() + 1
    lookup = pd.MultiIndex.from_arrays(
        [frame["player_id"].astype(str), pd.to_numeric(frame["season"], errors="coerce") - 1]
    )
    result = prior.set_index(["player_id", "season"])[columns].reindex(lookup)
    result.index = frame.index
    return result


def prior_season_importance(frame: pd.DataFrame, prior_frames, position: str) -> pd.Series:
    """Compatibility accessor for callers that need only the prior mean."""
    return prior_season_standings(frame, prior_frames, position)[PRIOR_IMPORTANCE_COLUMN]


def elite_selection(frame: pd.DataFrame, n: int, column: str = PRIOR_IMPORTANCE_COLUMN):
    """Top-N distinct players per season by prior-season importance (forecast-free)."""
    empty = pd.Series(False, index=frame.index)
    values = pd.to_numeric(frame.get(column, pd.Series(dtype=float)), errors="coerce")
    if column not in frame or not np.isfinite(values).any():
        return empty, {"status": "unavailable", "reason": "prior_season_scores_missing"}
    players = frame.assign(player_id=frame["player_id"].astype(str)).drop_duplicates(
        ["season", "player_id"]
    )
    if column == PRIOR_IMPORTANCE_COLUMN and PRIOR_RANK_COLUMN in players:
        # Historical producers freeze full-pool ranks alongside scores.
        # Never refill a missing top-N player with a lower-ranked survivor.
        top = players[players[PRIOR_RANK_COLUMN].between(1, n)]
    else:
        top = ranked_rows(players, column, ["season"], n)
    selected = pd.MultiIndex.from_frame(top[["season", "player_id"]])
    keys = pd.MultiIndex.from_frame(
        frame[["season", "player_id"]].assign(player_id=frame["player_id"].astype(str))
    )
    return pd.Series(keys.isin(selected), index=frame.index), {
        "status": "available",
        "selection_basis": column,
        "selected_players": int(len(top)),
    }


def metric_block(frame: pd.DataFrame, columns: dict[str, str]) -> dict:
    """Compact JSON-safe metrics; unavailable forecasts are not zeros."""
    from src.evaluation.metrics import compute_metrics

    models = {}
    for name, col in columns.items():
        if col not in frame:
            continue
        pair = (
            frame[["season", "week", "fantasy_points", col]]
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        coverage = {
            "n": int(len(pair)),
            "missing": int(len(frame) - len(pair)),
            "n_weeks": int(len(pair[["season", "week"]].drop_duplicates())),
        }
        if pair.empty:
            models[name] = {**coverage, "mae": None, "rmse": None, "r2": None, "bias": None}
            continue
        actual, pred = pair["fantasy_points"].to_numpy(), pair[col].to_numpy()
        metrics = compute_metrics(actual, pred)
        models[name] = {
            **coverage,
            "mae": round(float(metrics["mae"]), 4),
            "rmse": round(float(metrics["rmse"]), 4),
            "r2": round(float(metrics["r2"]), 4) if np.isfinite(metrics["r2"]) else None,
            "bias": round(float(np.mean(pred - actual)), 4),
        }
    return {
        "n": int(len(frame)),
        "n_weeks": int(len(frame[["season", "week"]].drop_duplicates())),
        "models": models,
    }


def _identity(frame: pd.DataFrame) -> str:
    cols = [c for c in [*KEYS, "fantasy_points"] if c in frame]
    records = frame[cols].sort_values(KEYS).to_json(orient="values", double_precision=15)
    return hashlib.sha256(records.encode()).hexdigest()


_DEFINITIONS = {
    "all": "all_regular_season_games",
    "week1": "season_opener_week",
    "weeks_1_4": "weeks_1_through_4",
    "weeks_5_14": "weeks_5_through_14",
    "weeks_15_18": "weeks_15_through_end_of_regular_season",
    "weekly_depth_starters": "pregame_depth_starters",
    "elite_top24": "prior_season_mean_shared_component_points",
    "weekly_reference_top24": "pregame_archived_expert_reference",
    "seasonal_actual_top24": "regular_season_total_actual_fantasy_points",
    "weekly_actual_top24": "actual_weekly_leaders_ranking",
    "rookie": "roster_entry_year_equals_season",
    "unseen_in_fit": "identity_absent_from_eligible_training_rows",
    "changing_teams": "first_game_after_team_change_within_season",
    "newly_promoted": "pregame_backup_to_starter_same_team_since_previous_game",
    "returning": "appearance_after_gap_of_more_than_one_week_including_byes",
    "questionable": "game_status_below_one",
    "inheritor": "positive_inherited_opportunity",
}


@lru_cache(maxsize=2)
def _entry_years(path, mtime_ns, size):
    """Use the pinned seasonal roster, independent of the serving process cache."""
    from src.data.roster_meta import _roster_meta

    del mtime_ns, size
    meta = _roster_meta(pd.read_parquet(path))
    return meta.set_index(["player_id", "season"])["entry_year"]


def _rookie_mask(df, raw_dir):
    from src.training.context import raw_data_dir

    # QB's engineered is_rookie means first observed in the dataset. A shorter
    # training window must never make a veteran a rookie for evaluation.
    if "entry_year" in df:
        entry = pd.to_numeric(df["entry_year"], errors="coerce")
    else:
        root = Path(raw_data_dir(CACHE_DIR) if raw_dir is None else raw_dir)
        path = root / f"rosters_{SEASONS[0]}_{SEASONS[-1]}.parquet"
        try:
            stat = path.stat()
            lookup = _entry_years(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        except (FileNotFoundError, ValueError):
            return None
        index = pd.MultiIndex.from_frame(df[["player_id", "season"]])
        entry = pd.Series(lookup.reindex(index).to_numpy(), index=df.index)
    return entry.eq(df["season"]).astype("boolean").where(entry.notna())


def _diagnostic_masks(position, df, fit, raw_dir):
    """Calculate membership before trimming missing labels or forecasts."""
    masks = {
        "all": pd.Series(True, index=df.index),
        "week1": df["week"].eq(1),
        "weeks_1_4": df["week"].between(1, 4),
        "weeks_5_14": df["week"].between(5, 14),
        "weeks_15_18": df["week"].between(15, 18),
    }
    if fit is not None and "player_id" in fit and len(fit):
        masks["unseen_in_fit"] = ~df["player_id"].isin(fit["player_id"].astype(str))
    for name, column, predicate in (
        ("returning", "is_returning_from_absence", lambda x: x.eq(1)),
        ("questionable", "game_status", lambda x: x.lt(1)),
        ("inheritor", "inherited_opportunity", lambda x: x.gt(0)),
    ):
        if column in df:
            masks[name] = predicate(df[column]).astype("boolean").where(df[column].notna())
    if position != "DST":
        masks["rookie"] = _rookie_mask(df, raw_dir)
    if position != "DST" and "recent_team" in df:
        ordered = df.sort_values(KEYS, kind="stable")
        by_player = [ordered["player_id"], ordered["season"]]
        team = ordered["recent_team"]
        prior_team = team.groupby(by_player).shift()
        same = team.eq(prior_team) & team.notna() & prior_team.notna()
        masks["changing_teams"] = ~same & team.notna() & prior_team.notna()
        depth = ordered.get(RAW_DEPTH_CHART_COLUMN, ordered.get(DEPTH_CHART_COLUMN))
        if depth is not None:
            rank = pd.to_numeric(depth, errors="coerce")
            previous = rank.groupby(by_player).shift()
            masks["newly_promoted"] = same & rank.eq(1) & previous.gt(1)
    return masks


def build_cohorts(
    position: str,
    frame: pd.DataFrame | None,
    *,
    prior_frames=(),
    reference=None,
    reference_dir=None,
) -> dict:
    """Score common components for all named cohorts with explicit coverage.

    prior_frames[0] contains the eligible fit population. A final prior-season
    frame can supply all observations, including players ineligible for fitting.
    """

    def unavailable(reason):
        return {"status": "unavailable", "reason": reason, "n": None, "n_weeks": None, "models": {}}

    def describe(block):
        for name, cohort in block.items():
            cohort["definition"] = _DEFINITIONS[name]
            cohort["actual_basis"] = ACTUAL_BASIS
            cohort["scoring_components"] = list(scoring_components(position))
        return block

    if frame is None or not {*KEYS, "fantasy_points"}.issubset(frame):
        return describe({key: unavailable("held_out_rows_missing") for key in _DEFINITIONS})
    df = comparison_model_totals(regular_season_rows(frame), position).reset_index(drop=True)
    df["player_id"] = df["player_id"].astype(str)
    df["fantasy_points"] = comparison_actuals(df, position)
    if "actual_projected_total" in df:
        observed = np.isfinite(pd.to_numeric(df["actual_projected_total"], errors="coerce"))
        df["fantasy_points"] = df["fantasy_points"].where(observed)
    valid = df["fantasy_points"].notna()
    if not valid.any():
        return describe(
            {key: unavailable("shared_actual_components_missing") for key in _DEFINITIONS}
        )

    columns = {name: col for name, col in MODEL_COLUMNS.items() if col in df}
    fit = prior_frames[0] if prior_frames else None
    masks = _diagnostic_masks(position, df, fit, reference_dir)
    selection = {}
    masks["weekly_depth_starters"], selection["weekly_depth_starters"] = depth_chart_starters(
        df, position
    )
    if prior_frames:
        df[[PRIOR_IMPORTANCE_COLUMN, PRIOR_RANK_COLUMN]] = prior_season_standings(
            df, prior_frames, position
        )
    elif position in TEAM_UNIT_POSITIONS:
        # Only the native providers have comparable historical K/DST scores.
        df[PRIOR_IMPORTANCE_COLUMN] = np.nan
    masks["elite_top24"], selection["elite_top24"] = elite_selection(df, 24)
    if reference is None:
        reference = (
            load_reference() if reference_dir is None else load_reference(cache_dir=reference_dir)
        )
    masks["weekly_reference_top24"], selection["weekly_reference_top24"] = reference_selection(
        position, df, reference, 24
    )

    graded = df[valid]
    masks["seasonal_actual_top24"] = seasonal_top_mask(graded, 24)
    block = {}
    for name in _DEFINITIONS:
        if name == "weekly_actual_top24":
            continue
        mask = masks.get(name)
        meta = selection.get(name, {})
        if meta.get("status") == "unavailable":
            block[name] = {**unavailable(meta["reason"]), **meta}
            continue
        if mask is None or not mask.notna().any():
            block[name] = unavailable("cohort_inputs_missing")
            continue
        selected = mask.reindex(graded.index)
        sub = graded[selected.fillna(False)]
        block[name] = {
            **metric_block(sub, columns if len(sub) else {}),
            "unknown_membership": int(selected.isna().sum()),
            "cohort_hash": _identity(sub),
            **meta,
            "status": "partial" if selected.isna().any() else meta.get("status", "available"),
        }
    block["weekly_actual_top24"] = {
        "status": "available",
        "n": int(len(graded)),
        "n_weeks": int(len(graded[["season", "week"]].drop_duplicates())),
        "cohort_hash": _identity(graded),
        "models": weekly_ranking_metrics(graded, columns),
    }
    return describe(block)


def merge_cohorts(*blocks: dict) -> dict:
    """Merge model-disjoint Batch reports; refuse different cohorts or truth vintages."""
    result = {}
    for block in blocks:
        for name, entry in block.items():
            if name not in result:
                result[name] = json.loads(json.dumps(entry))
                continue
            current = result[name]
            left = {k: v for k, v in current.items() if k != "models"}
            right = {k: v for k, v in entry.items() if k != "models"}
            if left != right:
                raise ValueError(f"Split cohort mismatch: {name}")
            overlap = set(current["models"]) & set(entry["models"])
            if overlap:
                raise ValueError(f"Duplicate cohort model metrics: {name}: {sorted(overlap)}")
            current["models"].update(entry["models"])
    return result
