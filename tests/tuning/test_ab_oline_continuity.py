"""Team-game aggregation and leakage checks for oline_continuity."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.tuning.ab_oline_continuity as spec

pytestmark = pytest.mark.unit


def _snap_game(game_id, season, week, team, players):
    """players: list of (pfr_id, position, offense_pct)."""
    return pd.DataFrame(
        {
            "game_id": game_id,
            "season": season,
            "week": week,
            "team": team,
            "pfr_player_id": [p[0] for p in players],
            "position": [p[1] for p in players],
            "offense_pct": [p[2] for p in players],
        }
    )


def test_aggregate_selects_top5_ol_and_normalizes_team():
    # 6 OL (one a combo "G/OT"), plus a WR that must be excluded; STL→LA rename.
    game = _snap_game(
        "g1",
        2015,
        1,
        "STL",
        [
            ("ol1", "T", 1.0),
            ("ol2", "G", 1.0),
            ("ol3", "C", 1.0),
            ("ol4", "G/OT", 0.98),
            ("ol5", "OT", 0.95),
            ("ol6", "G", 0.30),  # 6th OL, below top-5 -> excluded
            ("wr1", "WR", 1.0),  # not OL
        ],
    )
    out = spec._aggregate_oline_games(game)
    assert len(out) == 1
    row = out.iloc[0]
    assert row["recent_team"] == "LA"  # STL normalized
    assert row["top5"] == frozenset({"ol1", "ol2", "ol3", "ol4", "ol5"})  # top-5, WR + 6th out


def test_legacy_team_codes_all_normalize():
    for legacy, modern in (("OAK", "LV"), ("SD", "LAC"), ("STL", "LA")):
        game = _snap_game("g", 2015, 1, legacy, [(f"p{i}", "G", 1.0) for i in range(5)])
        assert spec._aggregate_oline_games(game).iloc[0]["recent_team"] == modern


# ---------- season-to-date continuity leakage lags --------------------------


def _lines_frame(rows):
    """rows: list of (team, season, week, set_of_ids)."""
    return pd.DataFrame(
        [
            {"recent_team": t, "season": s, "week": w, "top5": frozenset(ids)}
            for t, s, w, ids in rows
        ]
    )


def test_continuity_lags_are_leakage_safe():
    L = {"a", "b", "c", "d", "e"}  # base line
    L2 = {"a", "b", "c", "d", "x"}  # one change vs L
    games = _lines_frame(
        [
            ("KC", 2024, 1, L),
            ("KC", 2024, 2, L),  # same as wk1
            ("KC", 2024, 3, L),  # same again
            ("KC", 2024, 4, L2),  # one swap
            ("KC", 2025, 1, L),  # new season resets
        ]
    )
    full = spec._season_to_date_continuity(games)
    out = full[full["season"] == 2024].set_index("week")  # scope: wk1 exists in both seasons

    # Week 1: opener, all NaN.
    assert np.isnan(out.loc[1, "oline_distinct_starters_std"])
    assert np.isnan(out.loc[1, "oline_prev_overlap_std"])
    assert np.isnan(out.loc[1, "oline_stable_streak_std"])
    # Week 2: one prior game -> 5 distinct; overlap needs 2 priors -> NaN; streak=1.
    assert out.loc[2, "oline_distinct_starters_std"] == 5.0
    assert np.isnan(out.loc[2, "oline_prev_overlap_std"])
    assert out.loc[2, "oline_stable_streak_std"] == 1.0
    # Week 3: two priors (both L) -> distinct 5, overlap 5, streak 2.
    assert out.loc[3, "oline_distinct_starters_std"] == 5.0
    assert out.loc[3, "oline_prev_overlap_std"] == 5.0
    assert out.loc[3, "oline_stable_streak_std"] == 2.0
    # Week 4: three priors (L,L,L) -> distinct 5, overlap(wk3,wk2)=5, streak 3.
    assert out.loc[4, "oline_distinct_starters_std"] == 5.0
    assert out.loc[4, "oline_prev_overlap_std"] == 5.0
    assert out.loc[4, "oline_stable_streak_std"] == 3.0

    # 2025 wk1 resets despite 2024 history.
    r = full[(full["season"] == 2025) & (full["week"] == 1)].iloc[0]
    assert np.isnan(r["oline_distinct_starters_std"])


def test_continuity_counts_distinct_and_breaks_streak_on_change():
    L = {"a", "b", "c", "d", "e"}
    L2 = {"a", "b", "c", "d", "x"}  # swap e->x
    games = _lines_frame([("KC", 2024, 1, L), ("KC", 2024, 2, L2), ("KC", 2024, 3, L2)])
    out = spec._season_to_date_continuity(games).set_index("week")
    # Week 3: priors are L (wk1) and L2 (wk2) -> union {a,b,c,d,e,x}=6 distinct;
    # overlap(wk2=L2, wk1=L)=4; streak: wk2==... only 1 prior game at the tail
    # differs from the one before -> streak counts run ending at wk2 = 1.
    assert out.loc[3, "oline_distinct_starters_std"] == 6.0
    assert out.loc[3, "oline_prev_overlap_std"] == 4.0
    assert out.loc[3, "oline_stable_streak_std"] == 1.0
