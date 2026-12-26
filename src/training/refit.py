"""Select with the last completed season, then fit fresh models including it.

Both passes run the ordinary, production-config pipeline. The selector cannot
see the scored frame. The second pass has no validation rows or early stopping.
Forward builds have no scored frame in either pass and use separate outputs.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pandas as pd

from src.data.identity import require_unique_games
from src.data.split import origin_seasons
from src.training.context import resolve_context


def _budget(result):
    settings = {}
    ridge = result.models["ridge"]
    if ridge is not None:
        settings["ridge"] = ridge.selected_alphas()
    lgbm = result.models["lgbm"]
    if lgbm is not None:
        settings["lgbm"] = lgbm.tree_budget()
    for family, history in (("nn", "history"), ("attn_nn", "attn_history")):
        if result.models[family] is not None:
            selection = result[history]["checkpoint_selection"]
            if (
                selection["fixed_epochs"]
                or not selection["epoch"]
                or selection["score"] is None
                or not math.isfinite(selection["score"])
            ):
                raise ValueError(f"{family} refit requires a finite validation winner")
            settings[family] = int(selection["epoch"])
    if not settings:
        raise ValueError("No models selected for refitting")
    return settings


def _seasons(frame):
    if frame.empty or not frame["season_type"].eq("REG").fillna(False).all():
        raise ValueError("Refits require nonempty regular-season input partitions")
    require_unique_games(frame)
    return sorted(map(int, frame["season"].unique()))


def _check_forward_calendar(position, cfg, frame, seasons):
    # Coverage belongs to the requested position before training eligibility.
    # Other positions playing in Week 18 cannot vouch for this position's feed.
    games = cfg["filter_fn"](frame[["position", "season", "week"]])
    observed = games.groupby("season")["week"].agg(set).to_dict()
    for year in seasons:
        expected = set(range(1, 19 if year >= 2021 else 18))
        if observed.get(year) != expected:
            raise ValueError(f"{position} {year} forward training needs all regular-season weeks")


def run_refit(position, cfg, train, val, test=None, seed=42, *, context=None, window=None):
    """Return a TrainingResult with the frozen policy and isolated output path.

    Supply unfiltered, history-enriched frames from the walk-forward provider,
    including its deferred context fills and K kick-history binding. The
    optional window counts *fitting* seasons, ending one year later on refit.
    Pass no test frame to build a forward model after a completed season.
    """
    from src.shared.pipeline import run_pipeline

    if cfg.get("train_tabpfn") or cfg.get("_artifact_branch"):
        raise ValueError("Refit supports the four standard families in a single run")
    years = _seasons(train)
    validation = _seasons(val)
    year = validation[0] + 1
    selection_years, val_years, score_years = origin_seasons(year, position=position, window=window)
    if (
        validation != val_years
        or years[-1] >= validation[0]
        or not set(selection_years).issubset(years)
        or (test is not None and _seasons(test) != score_years)
    ):
        raise ValueError("Refit inputs do not match the requested chronological origin")
    final_years, _, _ = origin_seasons(year, position=position, window=window, refit=True)
    selection_train = train[train["season"].isin(selection_years)].copy()
    if test is None:
        _check_forward_calendar(position, cfg, selection_train, selection_years)
        _check_forward_calendar(position, cfg, val, validation)
    execution = replace(
        resolve_context(context, seed=seed), reuse_results=False, memo=None, report_sink=None
    )
    options = cfg.get("experimental_options", {})
    if {"refit_budget", "train_refit_policy", "fit_without_score"} & (set(cfg) | set(options)):
        raise ValueError("Refit controls are resolved internally from validation")
    selected = run_pipeline(
        position,
        {**cfg, "experimental_options": {**options, "fit_without_score": True}},
        selection_train,
        val.copy(),
        None,
        seed,
        context=replace(execution, artifact_sink=None),
    )
    budget = _budget(selected)
    role = "forward" if test is None else "retrospective"
    policy = {
        "role": role,
        "selection_data_id": selected["data_id"],
        "selection_years": selection_years,
        "validation_through": validation[0],
        "fit_years": final_years,
        "fit_through": final_years[-1],
        "score_year": year if test is not None else None,
        "window": window,
        "seed": seed,
        "budget": budget,
    }
    del selected  # Release selection models before allocating the new ones.
    output = (
        execution.output_root
        / role
        / str(year)
        / (f"window-{window}" if window else "expanding")
        / f"seed-{seed}"
    )
    execution = replace(execution, output_root=output)
    final_train = pd.concat([train[train["season"].isin(final_years)], val], ignore_index=True)
    final = run_pipeline(
        position,
        {
            **cfg,
            "experimental_options": {
                **options,
                "refit_budget": budget,
                "fit_without_score": test is None,
                "train_refit_policy": policy,
            },
        },
        final_train,
        final_train.iloc[:0].copy(),
        test.copy() if test is not None else None,
        seed,
        context=execution,
    )
    return replace(
        final,
        _values={
            **final,
            "refit": {**policy, "output_dir": str(execution.output_dir(position))},
        },
    )
