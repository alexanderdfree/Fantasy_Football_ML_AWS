"""Compare batched history with the individual pandas windows it replaces."""

import numpy as np
import pandas as pd
import pytest

from src.features.windows import GroupedHistory
from src.shared.feature_build import rolling_agg

pytestmark = pytest.mark.unit


@pytest.fixture
def games():
    return pd.DataFrame(
        {
            "player": ["b", "a", "b", "b", "a", "b", "b", None, "b", "a", "b", "b"],
            "season": [2024] * 9 + [2025] * 3,
            "stint": [1] * 8 + [2, 1, 1, 1],
            "points": [0.1, 1e9, np.nan, -3.2, 0, 5.6, 2.3, 99, 7.1, 6, 1, 2],
            "attempts": [3, 0, 2, 1, 0, 2, 4, 42, 1, 3, 4, 5],
        },
        index=pd.Index([1, 2, 1, 3, 4, 5, 6, 7, 1, 1, 2, 3], name="row"),
    )


@pytest.mark.parametrize("by", ["player", ["player", "season", "stint"]])
@pytest.mark.parametrize("ordered", [True, False])
def test_batched_windows_match_per_group_pandas(games, by, ordered):
    if ordered:
        games = games.dropna(subset=["player"]).sort_values(by, kind="stable")
    columns = ["points", "attempts"]
    history = GroupedHistory(games, by, columns)
    # Compare by position, including distinct rows with the same label.
    groups = games.reset_index(drop=True).groupby(by)[columns]
    for agg in ("sum", "mean", "std", "min", "max", "count"):
        expected = groups.transform(
            lambda x, op=agg: getattr(x.shift().rolling(3, min_periods=1), op)()
        )
        pd.testing.assert_frame_equal(
            history.rolling(3, agg), expected.set_axis(games.index), check_exact=True
        )
    expected = groups.transform(lambda x: x.shift().ewm(span=5, min_periods=1).mean())
    pd.testing.assert_frame_equal(
        history.ewma(columns, 5), expected.set_axis(games.index), check_exact=True
    )


@pytest.mark.parametrize("shift", [0, 1, 2])
def test_rolling_agg_preserves_shift_minimum_and_fill(games, shift):
    games = games.reset_index(drop=True)
    expected = games.groupby("player")["points"].transform(
        lambda x: x.shift(shift).rolling(3, min_periods=2).std()
    )
    actual = rolling_agg(
        games, "points", "player", 3, agg="std", shift=shift, min_periods=2, fill=0
    )
    pd.testing.assert_series_equal(actual, expected.fillna(0), check_exact=True)


def test_no_eligible_games(games):
    for frame in (games.iloc[:0], games.loc[games.player.isna()]):
        history = GroupedHistory(frame, "player", ["points"])
        expected = frame[["points"]] * np.nan
        pd.testing.assert_frame_equal(history.rolling(3, "sum"), expected)
        pd.testing.assert_frame_equal(history.ewma(["points"], 3), expected)
