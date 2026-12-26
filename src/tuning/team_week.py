"""Team context for eager feature experiments. The launcher has no data dependencies."""

from pathlib import Path

import numpy as np
import pandas as pd

LINEUP_N = {"QB": 12, "RB": 24, "WR": 30, "TE": 12}


def add_static_features(columns):
    """Include pregame context in flat and attention static features only."""

    def extend(cfg):
        base = cfg["get_feature_columns_fn"]
        cfg["get_feature_columns_fn"] = lambda: [*base(), *columns]
        if "attn_static_features" in cfg:
            static = cfg["attn_static_features"]
            cfg["attn_static_features"] = [*static, *(c for c in columns if c not in static)]
        return cfg

    return extend


def inject_team_weeks(frames, cache_name, columns, build):
    """Load one season-keyed table and preserve player order and unmatched rows."""
    from src.config import CACHE_DIR
    from src.data.cache_io import atomic_write_parquet, cache_signature
    from src.training.context import raw_data_dir

    seasons = sorted({int(s) for df in frames for s in df["season"].unique()})
    path = Path(raw_data_dir(CACHE_DIR)) / f"{cache_name}_{cache_signature(seasons)}.parquet"
    table = pd.read_parquet(path) if path.exists() else None
    if table is None or not set(columns) <= set(table):
        table = build(seasons)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_parquet(table, str(path))
    return tuple(
        df.merge(table, on=["recent_team", "season", "week"], how="left", validate="m:1")
        for df in frames
    )


def lineup_regret(df, col, n):
    """Mean weekly shortfall relative to the best eligible lineup."""
    regrets = []
    for _, week in df.dropna(subset=[col]).groupby(["season", "week"]):
        if len(week) >= n:
            best = week.nlargest(n, "fantasy_points")["fantasy_points"].sum()
            chosen = week.nlargest(n, col)["fantasy_points"].sum()
            regrets.append(best - chosen)
    return float(np.mean(regrets)) if regrets else float("nan")


def metric_fn(result: dict, position: str) -> dict[str, dict[str, float]]:
    from src.evaluation.metrics import MODELS, available_models, per_model_metrics
    from src.shared.evaluation import compute_ranking_metrics

    df = result["test_df"]
    models = available_models(df)
    overall = per_model_metrics(df, models)
    lineup_n = LINEUP_N.get(position, 12)

    elite = result.get("cohorts", {}).get("elite_top24", {})

    out: dict[str, dict[str, float]] = {}
    for name in models:
        col = MODELS[name]
        row: dict[str, float] = {key: overall[name][key] for key in ("rmse", "mae")}
        rank = compute_ranking_metrics(df, pred_col=col, top_k=12)
        row["hit12"] = rank["season_avg_hit_rate"]
        row["spearman"] = rank["season_avg_spearman"]
        row["regret12"] = lineup_regret(df, col, 12)
        row["regret_lineup"] = lineup_regret(df, col, lineup_n)
        cell = elite.get("models", {}).get(name, {})
        available = elite.get("status") == "available" and bool(cell.get("n"))
        row["elite24_available"] = float(available)
        row["elite24_n"] = float(cell.get("n", 0) or 0)
        if available:
            if cell.get("rmse") is not None:
                row["elite24_rmse"] = float(cell["rmse"])
            row["elite24_mae"] = float(cell["mae"])
            row["elite24_bias"] = float(cell["bias"])
        out[name] = row
    return out
