"""Fixtures for TE tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# TE-specific: target-row factory and tiny synthetic dataset for E2E + regression
# ---------------------------------------------------------------------------


def _build_te_row(**overrides) -> pd.DataFrame:
    """Single-row TE DataFrame with sensible defaults; fantasy_points auto-computed."""
    from src.config import SCORING_PPR
    from src.data.loader import compute_fantasy_points

    defaults = {
        "receiving_yards": 55,
        "rushing_yards": 0,
        "receptions": 4,
        "targets": 6,
        "receiving_tds": 1,
        "rushing_tds": 0,
        "sack_fumbles_lost": 0,
        "rushing_fumbles_lost": 0,
        "receiving_fumbles_lost": 0,
        "passing_yards": 0,
        "passing_tds": 0,
        "interceptions": 0,
        "fantasy_points": 0.0,
    }
    defaults.update(overrides)
    if "fantasy_points" not in overrides:
        defaults["fantasy_points"] = float(
            compute_fantasy_points(pd.DataFrame([defaults]), SCORING_PPR).iloc[0]
        )
    return pd.DataFrame([defaults])


@pytest.fixture(scope="session")
def tiny_splits():
    """Build tiny synthetic TE-only train/val/test splits for E2E/regression tests.

    50 players x 2 seasons x 17 weeks = 1700 rows per split, deterministic (seed=42).
    All columns required by the full pipeline (raw stats, opponent, schedule-friendly
    team, position encoding, etc.) are populated.
    """
    return _build_tiny_splits(seed=42)


def _build_tiny_splits(seed: int = 42):
    """Construct fully-featured tiny TE splits.

    Shared by ``tiny_splits`` and callable directly for tests that need
    two fresh independent builds (e.g. reproducibility assertions).
    """
    from src.features.engineer import build_features

    rng = np.random.default_rng(seed)
    n_players = 50
    seasons = [2022, 2023]
    weeks = list(range(1, 18))
    teams = ["KC", "BUF", "SF", "DAL", "GB", "BAL", "CIN", "MIA"]

    rows = []
    for pid in range(1, n_players + 1):
        player_id = f"TE{pid:03d}"
        # Give each player a consistent team across seasons to keep schedule merges stable.
        team = teams[(pid - 1) % len(teams)]
        skill = rng.random()  # per-player "talent" for realistic correlation
        for season in seasons:
            for week in weeks:
                opp = teams[(pid + week - 1) % len(teams)]
                if opp == team:
                    opp = teams[(pid + week) % len(teams)]
                base_targets = rng.poisson(4 + 4 * skill)
                base_rec = int(min(base_targets, rng.poisson(3 + 3 * skill)))
                receiving_yards = max(0.0, rng.normal(55 * skill + 20, 15))
                receiving_tds = int(rng.binomial(1, 0.05 + 0.15 * skill))
                rushing_yards = max(0.0, rng.normal(1, 3))
                rushing_tds = 0
                receiving_epa = rng.normal(0.5, 1.5)
                receiving_first_downs = int(base_rec * 0.6)
                receiving_air_yards = receiving_yards * 1.2
                rec_yac = max(0.0, receiving_yards * 0.5)
                snap_pct = float(np.clip(rng.normal(0.6 + 0.3 * skill, 0.1), 0.0, 1.0))
                fumbles_lost_recv = int(rng.binomial(1, 0.01))
                fp = (
                    receiving_yards * 0.1
                    + base_rec * 1.0
                    + receiving_tds * 6
                    + rushing_yards * 0.1
                    - fumbles_lost_recv * 2
                )
                rows.append(
                    {
                        "player_id": player_id,
                        "season": season,
                        "week": week,
                        "position": "TE",
                        "recent_team": team,
                        "opponent_team": opp,
                        "fantasy_points": fp,
                        "targets": base_targets,
                        "receptions": base_rec,
                        "carries": 0,
                        "redzone_targets": int(rng.binomial(max(int(base_targets), 1), 0.15)),
                        "redzone_target_share": 0.2,
                        "rushing_yards": rushing_yards,
                        "rushing_tds": rushing_tds,
                        "receiving_yards": receiving_yards,
                        "receiving_tds": receiving_tds,
                        "receiving_air_yards": receiving_air_yards,
                        "receiving_yards_after_catch": rec_yac,
                        "receiving_epa": receiving_epa,
                        "receiving_first_downs": receiving_first_downs,
                        "total_fantasy_points_exp": fp,
                        "rec_yards_gained_exp": receiving_yards,
                        "receptions_exp": base_rec,
                        "passing_yards": 0.0,
                        "passing_tds": 0,
                        "attempts": 0,
                        "completions": 0,
                        "interceptions": 0,
                        "sacks": 0,
                        "sack_fumbles_lost": 0,
                        "rushing_fumbles_lost": 0,
                        "receiving_fumbles_lost": fumbles_lost_recv,
                        "fumbles_lost": fumbles_lost_recv,
                        "snap_pct": snap_pct,
                        "is_returning_from_absence": 0,
                        "days_rest": 7,
                        "practice_status": 0,
                        "game_status": 0,
                        "depth_chart_rank": 1,
                        "contract_apy_cap_pct": 0.02,
                        "contract_guaranteed": 5_000_000.0,
                        "contract_years_remaining": 2.0,
                        "contract_age": 26.0,
                        "implied_opp_total": 21.0,
                        "is_dome": 0,
                    }
                )

    df = pd.DataFrame(rows)
    df = build_features(df)

    # Season-based split: 2022 train, 2023 first half val, 2023 second half test.
    train_df = df[df["season"] == 2022].copy()
    val_df = df[(df["season"] == 2023) & (df["week"] <= 9)].copy()
    test_df = df[(df["season"] == 2023) & (df["week"] > 9)].copy()
    return train_df, val_df, test_df
