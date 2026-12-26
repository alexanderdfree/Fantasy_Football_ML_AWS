"""Shared checks exercised by each position's own tests."""

import numpy as np
import pandas as pd
import pytest


def check_position_filter(filter_rows, position, stat):
    """Check each skill-position wrapper with and without one-hot columns."""
    all_positions = ["QB", "RB", "WR", "TE"]
    raw = pd.DataFrame({"position": [*all_positions, position], stat: range(5)})
    encoded = raw.copy()
    for name in all_positions:
        encoded[f"pos_{name}"] = (raw["position"] == name).astype(int)
    expected = raw[raw["position"] == position]
    for frame in (raw, encoded):
        original = frame.copy()
        pd.testing.assert_frame_equal(filter_rows(frame), expected)
        pd.testing.assert_frame_equal(frame, original)
    for frame in (raw[raw["position"] != position], raw.iloc[:0]):
        result = filter_rows(frame)
        assert isinstance(result, pd.DataFrame)
        assert result.empty


def check_train_mean_fill(fill_nans):
    """Handle NaN and infinities with only finite training values, preserving valid cells."""
    train = pd.DataFrame({"f1": [1.0, np.inf, 3.0], "f2": [10.0, 15.0, 20.0]})
    val = pd.DataFrame({"f1": [np.nan, np.inf, 3.0], "f2": [np.nan, 10.0, 5.0]})
    test = pd.DataFrame({"f1": [5.0, -np.inf, np.nan], "f2": [np.nan, 20.0, 3.0]})
    train, val, test = fill_nans(train, val, test, ["f1", "f2"])
    np.testing.assert_allclose(train["f1"], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(val["f1"], [2.0, 2.0, 3.0])
    np.testing.assert_allclose(val["f2"], [15.0, 10.0, 5.0])
    np.testing.assert_allclose(test["f1"], [5.0, 2.0, 2.0])
    np.testing.assert_allclose(test["f2"], [15.0, 20.0, 3.0])


def check_target_schema(compute, example, targets):
    original = example.copy()
    result = compute(example)
    assert set(targets) <= set(result)
    pd.testing.assert_frame_equal(example, original)


def check_missing_targets(compute, columns, expected):
    # Deliberately include unmodeled two-point conversions in skill-position inputs.
    row = dict.fromkeys(columns, np.nan)
    row["fantasy_points"] = 0.0
    result = compute(pd.DataFrame([row]))
    for name, value in expected.items():
        assert result[name].iat[0] == pytest.approx(value), name


def check_fumble_sources(compute, make_row):
    for sack, rushing, receiving, expected in [(1, 1, 1, 3), (2, 0, 0, 2)]:
        row = make_row(
            sack_fumbles_lost=sack,
            rushing_fumbles_lost=rushing,
            receiving_fumbles_lost=receiving,
        )
        assert compute(row)["fumbles_lost"].iat[0] == expected
