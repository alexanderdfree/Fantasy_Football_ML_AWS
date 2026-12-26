"""Check player window parity and deterministic vacancy features."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import engineer
from tests.test_engineer import _active_roster_fixture, _traded_player_frame

pytestmark = pytest.mark.unit


def _legacy_windows(frame):
    groups = frame.groupby(["player_id", "season", "stint_id"])
    expected = {}
    for stat in config.ROLL_STATS:
        for window in config.ROLLING_WINDOWS:
            for agg in ("mean", "std", "max", "min"):
                if agg == "min" and stat != "fantasy_points":
                    continue
                expected[f"rolling_{agg}_{stat}_L{window}"] = groups[stat].transform(
                    lambda s, w=window, op=agg: getattr(s.shift().rolling(w, min_periods=1), op)()
                )
    for stat in config.EWMA_STATS:
        for span in config.EWMA_SPANS:
            expected[f"ewma_{stat}_L{span}"] = groups[stat].transform(
                lambda s, w=span: s.shift().ewm(span=w, min_periods=1).mean()
            )
    for window in config.SHARE_WINDOWS:
        for name, stat in (("target", "targets"), ("carry", "carries")):
            player, team = [
                groups[c].transform(lambda s, w=window: s.shift().rolling(w, min_periods=1).sum())
                for c in (stat, f"team_{stat}")
            ]
            expected[f"{name}_share_L{window}"] = (
                (player / team).replace([np.inf, -np.inf], 0).fillna(0)
            )
    return pd.DataFrame(expected, index=frame.index)


def test_stint_windows_match_transform_exactly_with_nulls_and_interleaved_stints():
    rng = np.random.default_rng(172)
    frame = pd.DataFrame(
        {
            "player_id": ["a", "b"] * 22 + [None, "c"],
            "season": [2024] * 32 + [2025] * 14,
            "stint_id": [1] * 24 + [2] * 8 + [1] * 14,
            **{name: rng.normal(size=46) for name in config.ROLL_STATS},
            "team_targets": [0] * 10 + [29] * 36,
            "team_carries": [0] * 46,
        },
        index=pd.Index(rng.permutation(46), name="input_order"),
    )
    frame.loc[frame.index[[3, 9, 11, 13, 18]], ["targets", "snap_pct"]] = np.nan
    frame["carries"] = frame["carries"].astype("float32")
    frame["attempts"] = 2
    actual = pd.concat(
        [
            engineer._rolling_features(frame),
            engineer._ewma_features(frame),
            engineer._share_features(frame),
        ],
        axis=1,
    )
    pd.testing.assert_frame_equal(actual, _legacy_windows(frame), check_exact=True)


def test_trend_uses_only_prior_games_on_the_current_team_and_in_the_current_season():
    player = _traded_player_frame()
    player["targets"] = [1, 2, 4, 8]
    extended = player.assign(recent_team="BUF", week=player.week + 4, targets=[16, 32, 64, 128])
    data = pd.concat([player, extended, player.assign(season=2024)], ignore_index=True)
    result = engineer.build_features(data.sample(frac=1, random_state=43))
    # Week 7 sees only BUF weeks 3–6. Week 8's target count is still hidden.
    expected = [np.nan, 0, np.nan, 0, 0, 0, (8 + 16 + 32) / 3 - 15, (16 + 32 + 64) / 3 - 24.8]
    expected.extend([np.nan, 0, np.nan, 0])
    np.testing.assert_array_equal(result["trend_targets"], expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_inherited_opportunity_sums_out_teammates_in_player_id_order(monkeypatch, reverse):
    # Force both set traversal orders regardless of the test process's hash seed.
    class OrderedSet(set):
        def __iter__(self):
            return iter(sorted(super().__iter__(), reverse=reverse))

    monkeypatch.setattr(engineer, "set", OrderedSet, raising=False)
    players = pd.DataFrame(
        {
            "player_id": ["A", "B", "C", "D"],
            "position": "RB",
            "season": 2024,
            "recent_team": "KC",
            "week": [1, 1, 1, 2],
            "snap_pct_raw": [0.1, 0.2, 0.3, 0.8],
        }
    )
    out = pd.DataFrame(
        {
            "gsis_id": ["C", "A", "B"],
            "position": "RB",
            "team": "KC",
            "season": 2024,
            "week": 2,
            "report_status": "Out",
        }
    )
    result = engineer._build_inheritance_features(players, out, _active_roster_fixture(players))
    # A, B, C sum to the next float above 0.6. C, B, A sum to exactly 0.6.
    assert result.loc[3, "inherited_opportunity"] == (0.1 + 0.2) + 0.3
