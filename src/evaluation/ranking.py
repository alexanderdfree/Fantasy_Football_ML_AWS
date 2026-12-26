"""Deterministic weekly lineup ranking on an already matched evaluation slate."""

import numpy as np
import pandas as pd


def ranked_rows(frame: pd.DataFrame, score: str, groups: list[str], n: int) -> pd.DataFrame:
    """Deterministic top-N, with player ID breaking ties rather than input order."""
    return (
        frame.assign(player_id=frame["player_id"].astype(str))
        .dropna(subset=[score])
        .sort_values([*groups, score, "player_id"], ascending=[True] * len(groups) + [False, True])
        .groupby(groups, sort=False, group_keys=False)
        .head(n)
    )


def weekly_ranking_metrics(frame: pd.DataFrame, columns: dict[str, str], n=24) -> dict:
    """Score each source's own selections against the same actual weekly leaders."""
    results = {}
    for name, col in columns.items():
        if col not in frame:
            continue
        values = []
        for _, week in frame.groupby(["season", "week"]):
            week = week.dropna(subset=["fantasy_points"])
            forecasts = week.dropna(subset=[col])
            if len(week) < n or len(forecasts) < n:
                continue
            actual = ranked_rows(week, "fantasy_points", ["season", "week"], n)
            predicted = ranked_rows(forecasts, col, ["season", "week"], n)
            captured = float(predicted["fantasy_points"].sum())
            values.append(
                {
                    "hit_rate": len(set(actual["player_id"]) & set(predicted["player_id"])) / n,
                    "points_captured": captured,
                    "lineup_regret": float(actual["fantasy_points"].sum()) - captured,
                }
            )
        results[name] = {
            "n_weeks": len(values),
            **{
                metric: round(float(np.mean([v[metric] for v in values])), 4) if values else None
                for metric in ("hit_rate", "points_captured", "lineup_regret")
            },
        }
    return results
