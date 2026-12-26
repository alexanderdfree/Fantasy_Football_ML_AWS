"""Exercise the training and prediction paths for native preprocessing state."""

import json

import numpy as np
import pandas as pd
import pytest

from src.prediction.frames import prepare_position_frame
from src.shared.feature_build import build_position_features, fill_nans_with_train_means
from src.shared.position_data import with_fold_imputation

pytestmark = pytest.mark.unit


def _inputs(position):
    if position == "K":
        features = ["total_line", "implied_team_total"]
        context = {"total_line": [40.0, 42.0, 65.0], "implied_team_total": [22.0, 19.0, 38.0]}
        expected = {"total_line": 42.0, "implied_team_total": 22.0}
    else:
        features = [
            "spread_line",
            "total_line",
            "opp_turnovers_L5",
            "opp_sacks_allowed_L5",
            "opp_qb_int_rate_L5",
            "opp_qb_sack_rate_L5",
            "opp_qb_rush_yds_L5",
            "opp_scoring_L3",
            "opp_scoring_L5",
        ]
        context = {name: [2.0, 7.0, 16.0] for name in features}
        context["points_allowed"] = [10.0, 11.0, 15.0]
        expected = dict.fromkeys(features, 7.0)
        expected.update(opp_scoring_L3=12.0, opp_scoring_L5=12.0)
    train = pd.DataFrame(context).assign(
        player_id="P",
        season=2023,
        week=[1, 2, 3],
        _schedule_merged=True,
        _team_box_score_merged=True,
    )
    query = train.iloc[:2].copy().assign(season=2025, _is_upcoming=True)
    query.loc[0, features] = np.nan
    spec = {
        "add_features_fn": lambda a, b, c, **kwargs: (a, b, c),
        "fill_nans_fn": fill_nans_with_train_means,
        "filter_fn": lambda df: df.copy(),
        "specific_features": features,
        "get_feature_columns_fn": lambda: features,
        "min_games_per_season": 1,
    }
    return train, query, spec, features, expected


@pytest.mark.parametrize("position", ["K", "DST"])
def test_native_fit_replays_before_mean_fill_on_changed_history(position):
    train, query, spec, features, expected = _inputs(position)
    fitted, _, observed = build_position_features(
        train.copy(),
        train.iloc[:0].copy(),
        query.copy(),
        with_fold_imputation(position, spec),
        features,
    )
    state = json.loads(json.dumps(fitted.attrs["preprocessing_state"], allow_nan=False))
    assert state["native_context_fills"] == expected
    assert state["fill_values"] != expected
    changed = train.copy()
    changed[features] *= 20
    changed["points_allowed"] = 1000.0
    _, _, replay, _ = prepare_position_frame(
        position, changed, train.iloc[:0], query, spec, fitted_state=state
    )
    pd.testing.assert_frame_equal(observed, replay)
    assert replay.loc[0, features].to_dict() == expected
    assert replay.loc[1, features].equals(query.loc[1, features])


@pytest.mark.parametrize("position", ["K", "DST"])
def test_old_bundles_use_historical_native_context(position):
    train, query, spec, features, expected = _inputs(position)
    query["_is_upcoming"] = False
    legacy = {"fill_values": dict.fromkeys(features, 99.0)}
    _, _, replay, _ = prepare_position_frame(
        position, train, train.iloc[:0], query, spec, fitted_state=legacy
    )
    assert replay.loc[0, features].to_dict() == expected
    if position == "K":
        # The legacy K skeleton's missing lines went to the saved column means.
        _, _, upcoming, _ = prepare_position_frame(
            position,
            train,
            train.iloc[:0],
            query.assign(_is_upcoming=True),
            spec,
            fitted_state=legacy,
        )
        assert upcoming.loc[0, features].to_dict() == legacy["fill_values"]
