"""Team-game aggregation and leakage checks for proe_pace."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.tuning.ab_proe_pace as spec

pytestmark = pytest.mark.unit


def _pbp_fixture() -> pd.DataFrame:
    """One team, one game: 4 plays, 2 neutral, 1 kneel; hand-checkable."""
    return pd.DataFrame(
        {
            "game_id": ["g1"] * 5,
            "season": [2024] * 5,
            "week": [1] * 5,
            "posteam": ["KC"] * 5,
            "drive": [1, 1, 1, 2, 2],
            "pass": [1, 0, 1, 1, 0],
            "pass_oe": [10.0, np.nan, -4.0, 6.0, np.nan],
            "wp": [0.5, 0.5, 0.95, 0.6, 0.5],
            "game_seconds_remaining": [3600.0, 3570.0, 3540.0, 1800.0, 1770.0],
            "qb_kneel": [0, 0, 0, 0, 1],
            "qb_spike": [0, 0, 0, 0, 0],
        }
    )


def test_aggregate_team_games_hand_computed():
    out = spec._aggregate_team_games(_pbp_fixture())
    assert len(out) == 1
    row = out.iloc[0]
    # Kneel dropped -> 4 plays; PROE over non-NaN pass_oe of kept plays.
    assert row["game_plays"] == 4
    assert row["game_proe"] == pytest.approx((10.0 - 4.0 + 6.0) / 3)
    # Neutral (0.2<=wp<=0.8) kept plays: rows 0,1 (drive 1) + row 3 (drive 2).
    assert row["game_neutral_pass_rate"] == pytest.approx(2 / 3)
    # Only one within-drive neutral snap gap: 3600->3570 = 30s (drive 2 has a
    # single neutral play; the wp=0.95 play breaks drive 1's chain anyway).
    assert row["game_neutral_sec_per_play"] == pytest.approx(30.0)


def test_neutral_gap_cap_excludes_breaks():
    pbp = _pbp_fixture()
    pbp.loc[1, "game_seconds_remaining"] = 3600.0 - 100.0  # 100s > cap
    out = spec._aggregate_team_games(pbp)
    assert np.isnan(out.iloc[0]["game_neutral_sec_per_play"])


# ---------- season-to-date W-1 lag -------------------------------------------


def test_season_to_date_shift_is_leakage_safe():
    games = pd.DataFrame(
        {
            "game_id": ["a", "b", "c", "d"],
            "season": [2024, 2024, 2024, 2025],
            "week": [1, 2, 4, 1],  # week 3 bye: shift is by game, not week
            "posteam": ["KC"] * 4,
            "game_proe": [10.0, 20.0, 30.0, 99.0],
            "game_plays": [60, 70, 80, 90],
            "game_neutral_pass_rate": [0.5, 0.6, 0.7, 0.9],
            "game_neutral_sec_per_play": [28.0, 30.0, 32.0, 40.0],
        }
    )
    tbl = spec._season_to_date_shift(games)
    kc24 = tbl[(tbl["recent_team"] == "KC") & (tbl["season"] == 2024)].set_index("week")
    assert np.isnan(kc24.loc[1, "team_proe_std"])  # opener sees nothing
    assert kc24.loc[2, "team_proe_std"] == pytest.approx(10.0)
    assert kc24.loc[4, "team_proe_std"] == pytest.approx(15.0)  # mean of wk1+wk2
    # New season resets: 2025 opener NaN despite 2024 history.
    kc25 = tbl[(tbl["season"] == 2025)].set_index("week")
    assert np.isnan(kc25.loc[1, "team_proe_std"])
    assert "recent_team" in tbl.columns and "posteam" not in tbl.columns
