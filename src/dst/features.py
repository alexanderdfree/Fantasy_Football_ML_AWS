import pandas as pd

from src.data.identity import require_unique_games
from src.dst.config import POSITION_CONFIG
from src.features.windows import GroupedHistory
from src.shared.feature_build import fill_nans_with_train_means


def get_feature_columns() -> list[str]:
    """Return the complete ordered list of feature columns for the DST model."""
    return list(POSITION_CONFIG.all_features)


def compute_features(df: pd.DataFrame) -> None:
    """Compute all D/ST features in-place.

    Must be called on the FULL dataset (before splitting) so that rolling
    windows and prior-season features have complete history.

    Side-effect contract: per-group rolling aggregates require chronological
    row order, so the function physically reorders ``df`` by
    ``(team, season, week)`` via column-wise reassignment (no
    ``sort_values(..., inplace=True)``, which pandas discourages under CoW)
    before computing features. Row labels are realigned so ``df.index``
    reflects the sorted order — same as the previous in-place mutator left
    the frame.
    """
    # Guard with an explicit raise (not ``assert``, which ``python -O``
    # strips): ``_dst_total_pts`` below reads ``fantasy_points``, which is
    # written by compute_targets. Missing it means scoring hasn't run, and a
    # bare KeyError on the assignment would be opaque.
    if "fantasy_points" not in df.columns:
        raise KeyError(
            "DST compute_features requires compute_targets to have run first "
            "(missing 'fantasy_points' column)."
        )
    require_unique_games(df, entity="team")
    df_sorted = df.sort_values(["team", "season", "week"])
    for col in df_sorted.columns:
        df[col] = df_sorted[col].values
    df.index = df_sorted.index

    # Pre-compute D/ST fantasy points for rolling features.  We use the
    # tier-mapped ``fantasy_points`` column produced by compute_targets
    # so the rolling window matches what the model is actually predicting.
    df["_dst_total_pts"] = df["fantasy_points"]

    # Pre-compute turnovers forced (INTs + fumble recoveries)
    df["_turnovers"] = df["def_ints"].fillna(0) + df["def_fumble_rec"].fillna(0)

    # dst_scoring_std_L3 — derived from raw stats (post raw-target migration),
    # same linear combo ``defensive_production`` used to represent. Point
    # weights mirror the DST scoring in
    # src.shared.aggregate_targets.predictions_to_fantasy_points: sacks×1,
    # INT×2, fumble_rec×2, FF×1, safety×2, def_TD×6, blocked_kick×2, ST_TD×6.
    # def_tds / def_blocked_kicks / special_teams_tds were omitted originally,
    # so the volatility feature understated variance in any 3-game window where
    # a defensive/ST TD or blocked kick scored. (#437)
    df["_dst_defensive_production_tmp"] = (
        df["def_sacks"].fillna(0)
        + df["def_ints"].fillna(0) * 2
        + df["def_fumble_rec"].fillna(0) * 2
        + df["def_fumbles_forced"].fillna(0)
        + df["def_safeties"].fillna(0) * 2
        + df["def_tds"].fillna(0) * 6
        + df["def_blocked_kicks"].fillna(0) * 2
        + df["special_teams_tds"].fillna(0) * 6
    )
    # Reuse one lagged frame across all three windows and the trend features.
    scoring = ["points_allowed", "_dst_total_pts", "yards_allowed"]
    short = [
        *scoring,
        "def_sacks",
        "def_ints",
        "def_fumble_rec",
        "_turnovers",
        "def_fumbles_forced",
    ]
    medium = [*scoring, "def_sacks", "def_blocked_kicks"]
    long = ["points_allowed", "_dst_total_pts", "def_sacks", "_turnovers"]
    consistency = ["points_allowed", "_dst_defensive_production_tmp"]
    history = GroupedHistory(
        df, ["team", "season"], list(dict.fromkeys(short + medium + long + consistency))
    )
    mean3 = history.rolling(3, "mean", columns=short).fillna(0)
    mean5 = history.rolling(5, "mean", columns=medium).fillna(0)
    mean8 = history.rolling(8, "mean", columns=long).fillna(0)
    std3 = history.rolling(3, "std", min_periods=2, columns=consistency).fillna(0)
    ewma = history.ewma(scoring, span=3).fillna(0)
    df.drop(columns=["_dst_defensive_production_tmp"], inplace=True)

    df["sacks_L3"] = mean3["def_sacks"]
    df["ints_L3"] = mean3["def_ints"]
    df["fumble_rec_L3"] = mean3["def_fumble_rec"]
    df["pts_allowed_L3"] = mean3["points_allowed"]
    df["pts_allowed_L5"] = mean5["points_allowed"]
    df["dst_pts_L3"] = mean3["_dst_total_pts"]
    df["dst_pts_L5"] = mean5["_dst_total_pts"]
    df["dst_pts_L8"] = mean8["_dst_total_pts"]
    df["sack_trend"] = (mean3["def_sacks"] - mean8["def_sacks"]).fillna(0)
    df["turnover_trend"] = (mean3["_turnovers"] - mean8["_turnovers"]).fillna(0)
    df["pts_allowed_trend"] = (mean3["points_allowed"] - mean8["points_allowed"]).fillna(0)
    df["pts_allowed_std_L3"] = std3["points_allowed"]
    df["dst_scoring_std_L3"] = std3["_dst_defensive_production_tmp"]
    df["sacks_L5"] = mean5["def_sacks"]
    df["pts_allowed_ewma"] = ewma["points_allowed"]
    df["dst_pts_ewma"] = ewma["_dst_total_pts"]
    df["forced_fumbles_L3"] = mean3["def_fumbles_forced"]
    df["blocked_kicks_L5"] = mean5["def_blocked_kicks"]
    df["yards_allowed_L3"] = mean3["yards_allowed"]
    df["yards_allowed_L5"] = mean5["yards_allowed"]
    df["yards_allowed_ewma"] = ewma["yards_allowed"]

    # opp_scoring_L3 is computed in src/dst/data.py via opponent merge to ensure
    # correct opponent alignment; just make sure it survives this pass.

    # --- Prior-season features (index-safe merge) ---
    prior = (
        df.groupby(["team", "season"])
        .agg(
            prior_dst_pts=("_dst_total_pts", "mean"),
            prior_pts_allowed=("points_allowed", "mean"),
        )
        .reset_index()
    )
    prior["season"] = prior["season"] + 1  # Align S-1 stats with season S
    prior.columns = ["team", "season", "prior_season_dst_pts_avg", "prior_season_pts_allowed_avg"]
    df.drop(
        columns=["prior_season_dst_pts_avg", "prior_season_pts_allowed_avg"],
        errors="ignore",
        inplace=True,
    )
    # Merge preserving original index (avoids fragile .values assignment)
    orig_idx = df.index
    merged = df.reset_index().merge(prior, on=["team", "season"], how="left").set_index("index")
    df["prior_season_dst_pts_avg"] = merged.loc[orig_idx, "prior_season_dst_pts_avg"]
    df["prior_season_pts_allowed_avg"] = merged.loc[orig_idx, "prior_season_pts_allowed_avg"]

    # Clean up temp columns
    df.drop(columns=["_dst_total_pts", "_turnovers"], inplace=True, errors="ignore")


def add_specific_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_train: pd.DataFrame | None = None,
) -> tuple:
    """No-op — D/ST features are pre-computed on the full dataset before splitting.

    ``full_train`` is accepted for the shared ``add_features_fn`` contract
    (#574/#531) but unused.
    """
    return train_df, val_df, test_df


def fill_nans(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dst_feature_cols: list[str],
) -> tuple:
    """Fill NaNs in D/ST feature columns using training set statistics."""
    # prior_season_* are contextual features (in all_features, so the model uses
    # them) but absent from _SPECIFIC_FEATURES — the column set the pipeline passes
    # here — so without this they skip the leak-safe train-mean fill and fall through
    # to build_position_features' catch-all .fillna(0). That 0 is a structurally-
    # impossible "0 fantasy pts / 0 PA over a whole season" for relocated teams
    # (LV 2020 / LAC 2017 / LAR 2016 have no prior-season row under their new code)
    # and every 2012 row (no 2011 history) — a strong negative z-score post-scaler.
    # Give them the same train-only-mean treatment as the rest. (#856)
    prior_cols = [
        c
        for c in ("prior_season_dst_pts_avg", "prior_season_pts_allowed_avg")
        if c in train_df.columns and c not in dst_feature_cols
    ]
    return fill_nans_with_train_means(train_df, val_df, test_df, [*dst_feature_cols, *prior_cols])
