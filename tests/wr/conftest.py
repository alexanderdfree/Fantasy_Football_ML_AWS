"""Fixtures for WR tests."""

import pandas as pd


def standalone_tiny_config():
    """WR tests exercise the independent all-Huber recipe as well as --tiny."""
    from src.shared.aggregate_targets import aggregate_fn_for
    from src.shared.position_pipeline import build_position_callables
    from src.wr.config import CONFIG_TINY

    return {**CONFIG_TINY, **build_position_callables("WR"), "aggregate_fn": aggregate_fn_for("WR")}


def make_wr_player_games(
    player_id: str = "W1",
    season: int = 2023,
    n_weeks: int = 5,
    receptions: int = 5,
    targets: int = 8,
    receiving_yards: int = 70,
    receiving_air_yards: int = 100,
    receiving_yards_after_catch: int = 30,
    receiving_epa: float = 2.0,
    receiving_first_downs: int = 3,
    recent_team: str = "KC",
    carries: int = 0,
    redzone_targets: float = 1.0,
    redzone_target_share: float = 0.2,
) -> pd.DataFrame:
    """Build a multi-week single-player WR DataFrame matching feature inputs.

    ``carries`` + ``redzone_targets`` /
    ``redzone_target_share`` feed the red-zone / opportunity boom block in
    ``_compute_features`` (carries default 0 — WR rushing is rare).
    """
    return pd.DataFrame(
        {
            "player_id": [player_id] * n_weeks,
            "season": [season] * n_weeks,
            "week": list(range(1, n_weeks + 1)),
            "receptions": [receptions] * n_weeks,
            "targets": [targets] * n_weeks,
            "carries": [carries] * n_weeks,
            "receiving_yards": [receiving_yards] * n_weeks,
            "receiving_air_yards": [receiving_air_yards] * n_weeks,
            "receiving_yards_after_catch": [receiving_yards_after_catch] * n_weeks,
            "receiving_epa": [receiving_epa] * n_weeks,
            "receiving_first_downs": [receiving_first_downs] * n_weeks,
            "redzone_targets": [redzone_targets] * n_weeks,
            "redzone_target_share": [redzone_target_share] * n_weeks,
            "recent_team": [recent_team] * n_weeks,
        }
    )
