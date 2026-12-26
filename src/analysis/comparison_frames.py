"""Shared forecast joins and row preparation for offline expert comparisons."""

import numpy as np
import pandas as pd

from src.data.espn_projections import load_espn_with_gsis_id
from src.data.expert_sources import load_sleeper_with_gsis_id, project_expert_comparison
from src.shared.comparison_scoring import comparison_actuals as comparison_truth
from src.shared.comparison_scoring import comparison_model_totals
from src.shared.evaluation_cohorts import KEYS, regular_season_rows


def normalize_keys(df):
    return df.dropna(subset=KEYS).astype({"player_id": str, "season": int, "week": int})


def attach_offense_experts(df, scoring_format="ppr"):
    """Attach both independent forecasts by player-week and position, preserving seeds."""
    out = normalize_keys(df)
    seasons = sorted(out["season"].unique().tolist())
    for source, loader in (
        ("rotowire", load_sleeper_with_gsis_id),
        ("espn", load_espn_with_gsis_id),
    ):
        column = f"pred_{source}_total"
        if not seasons:
            out[column] = np.nan
            continue
        raw = loader(seasons)
        frames = [
            project_expert_comparison(raw, pos, scoring_format, source=source).assign(position=pos)
            for pos in out.position.unique()
        ]
        forecasts = normalize_keys(pd.concat(frames, ignore_index=True))
        out = out.merge(
            forecasts.rename(columns={"expert_pred_total": column}),
            on=["position", *KEYS],
            how="left",
            validate="many_to_one",
        )
    return out


def comparison_actuals(frame: pd.DataFrame, position: str, scoring="ppr") -> pd.DataFrame:
    """Use regular-season raw component truth, never a full-fantasy fallback."""
    out = comparison_model_totals(regular_season_rows(frame), position, scoring)
    if "position" in out:
        out = out.loc[out["position"].eq(position)].copy()
    out = normalize_keys(out)
    if out.duplicated(KEYS).any():
        raise ValueError("Duplicate actual player-weeks in expert comparison")
    out["fantasy_points"] = comparison_truth(out, position, scoring)
    return out.loc[out["fantasy_points"].notna()].copy()


def common_forecast_frames(frames: list[pd.DataFrame], prediction="pred_total"):
    """Intersect finite player-weeks across every available displayed source.

    Empty sources remain unavailable without deleting otherwise valid sources.
    A source with any forecasts participates in the same intersection, including
    when its rows do not overlap another source at all.
    """
    cleaned = []
    common = None
    for frame in frames:
        if frame.duplicated(KEYS).any():
            raise ValueError("Duplicate forecast player-weeks in expert comparison")
        values = frame[["fantasy_points", prediction]].apply(pd.to_numeric, errors="coerce")
        clean = frame.loc[np.isfinite(values).all(axis=1)].copy()
        cleaned.append(clean)
        if not clean.empty:
            keys = pd.MultiIndex.from_frame(clean[KEYS])
            common = keys if common is None else common.intersection(keys, sort=False)
    return [
        frame.loc[pd.MultiIndex.from_frame(frame[KEYS]).isin(common)].copy()
        if common is not None
        else frame.iloc[:0].copy()
        for frame in cleaned
    ]


def prior_component_means(frames, position: str) -> pd.Series:
    """Prior-season tier scores use the same components as the current actuals."""
    past = pd.concat([f for f in frames if f is not None], ignore_index=True)
    fumbles = ("sack_fumbles_lost", "rushing_fumbles_lost", "receiving_fumbles_lost")
    if "fumbles_lost" not in past and all(col in past for col in fumbles):
        past["fumbles_lost"] = past[list(fumbles)].fillna(0).sum(axis=1)
    past = comparison_actuals(past.drop_duplicates(KEYS), position)
    past["season"] += 1
    return past.groupby(["player_id", "season"])["fantasy_points"].mean()


def position_frames(position: str, offense_frames):
    """Supply native K/DST components for artifact evaluation and prior tiers."""
    from src.shared.position_data import load_position_frames

    return load_position_frames(position) if position in {"K", "DST"} else offense_frames
