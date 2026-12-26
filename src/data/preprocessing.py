import pandas as pd

from src.config import POSITIONS
from src.data.identity import valid_player_ids
from src.data.loader import compute_all_scoring_formats


def regular_season(df: pd.DataFrame) -> pd.DataFrame:
    """Reject malformed weekly input rather than silently including playoff games."""
    assert "season_type" in df.columns, "Upstream loader must emit 'season_type' for REG filtering"
    return df.loc[df["season_type"].eq("REG")]


def preprocess(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Filter and clean raw NFL data for modeling."""
    df = regular_season(raw_df)
    df = df.loc[valid_player_ids(df["player_id"]) & df["position"].isin(POSITIONS)]

    # With no snap record, only events establish participation. Signed yardage can cancel a count,
    # and zero points/yards allowed can describe a complete game for a defense.
    skill_events = [
        "passing_yards",
        "passing_tds",
        "interceptions",
        "rushing_yards",
        "rushing_tds",
        "carries",
        "receiving_yards",
        "receiving_tds",
        "receptions",
        "targets",
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "attempts",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
    ]
    stat_cols = [
        *skill_events,
        "sacks",
        "completions",
        "passing_2pt_conversions",
        "fg_att",
        "pat_att",
        "def_sacks",
        "def_ints",
        "def_fumble_rec",
        "def_fumbles_forced",
        "def_safeties",
        "def_tds",
        "def_blocked_kicks",
        "special_teams_tds",
    ]
    existing_stat_cols = [c for c in stat_cols if c in df.columns]
    all_zero = df[existing_stat_cols].fillna(0).eq(0).all(axis=1)
    no_snaps = (
        df["snap_pct"].isna() if "snap_pct" in df.columns else pd.Series(True, index=df.index)
    )
    if "_played_offense" in df:
        # Keep the game without turning an unknown rate into an observation.
        no_snaps &= ~df.pop("_played_offense").eq(True).fillna(False)
    df = df[~(all_zero & no_snaps)].copy()

    from src.shared.comparison_truth import preserve_comparison_source_availability

    df = preserve_comparison_source_availability(df)

    # Preserve original component availability before zero-filling model inputs.
    fill_zero_cols = [
        *skill_events,
        "rushing_first_downs",
        "receiving_first_downs",
        "rushing_epa",
        "receiving_epa",
        "receiving_yards_after_catch",
        "receiving_air_yards",
        "passing_first_downs",
        "passing_yards_after_catch",
        "sack_yards",
        "special_teams_tds",
    ]
    for col in fill_zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
        else:
            df[col] = 0

    # Snap percentages stay missing here. Feature engineering lags and zero-fills
    # them, and split.py fits train-only medians for frames with residual gaps.
    df = compute_all_scoring_formats(df)

    # Validate against nflverse pre-computed
    if "fantasy_points_ppr" in df.columns:
        discrepancy = (df["fantasy_points_ppr"] - df["fantasy_points"]).abs()
        n_mismatch = (discrepancy > 0.5).sum()
        if n_mismatch > 0:
            print(f"WARNING: {n_mismatch} rows differ from nflverse PPR points by > 0.5")

    return df
