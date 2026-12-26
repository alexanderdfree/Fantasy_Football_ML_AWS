"""Native display totals and certified comparison totals remain distinct."""

import numpy as np
import pandas as pd
import pytest

from src.contracts.serialization import _records_to_player_rows
from src.prediction import frames, historical
from src.shared.aggregate_targets import DST_TARGETS, predictions_to_fantasy_points
from src.shared.comparison_truth import attach_comparison_actuals

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("upcoming", [False, True])
def test_reduced_dst_totals_never_appear_as_full_forecasts(monkeypatch, upcoming):
    from src.artifacts.snapshot_state import current_cache
    from src.serving.app import create_app

    frame = pd.DataFrame({"def_sacks": [1.0], "fantasy_points": [18.0]})
    raw = {"def_sacks": np.array([2.0])}
    totals = frames.score_formats("DST", raw, tuple(raw))
    details = frames._details(
        frame, {"ridge": raw}, {"ridge": totals}, 1, tuple(raw), position="DST"
    )
    prediction = frames.PositionPredictions(
        frame, {"ridge": raw}, {"ridge": totals}, {}, details, {}
    )
    monkeypatch.setattr(frames, "predict_position", lambda *args, **kwargs: prediction)
    results = frame.copy()
    with create_app().app_context():
        historical._apply_position_models(
            frame, frame, frame, "DST", results, opponent_weekly=frame, upcoming=upcoming
        )
        if not upcoming:
            metrics = current_cache()["position_details"]["DST"]["target_metrics"]
            assert set(metrics) == {"def_sacks"}
    assert results["pred_ridge_def_sacks"].tolist() == [2.0]
    for fmt in totals:
        assert results[f"ridge_pred_{fmt}"].isna().all()


@pytest.mark.parametrize("scoring", ["ppr", "half_ppr", "standard"])
def test_dst_rows_keep_native_bonus_and_shared_missingness_separate(monkeypatch, scoring):
    from src.serving.app import create_app

    frame = pd.DataFrame({target: [0.0, 0.0] for target in DST_TARGETS})
    frame["yards_allowed"] = 349.0
    frame = attach_comparison_actuals(frame, "DST", pd.Series([True, False]))
    raw = {target: frame[target].to_numpy() for target in DST_TARGETS}
    total = predictions_to_fantasy_points("DST", raw)
    prediction = frames.PositionPredictions(
        frame,
        {"ridge": raw},
        {"ridge": dict.fromkeys(("ppr", "half_ppr", "standard"), total)},
        {},
        {},
        {},
    )
    monkeypatch.setattr(frames, "predict_position", lambda *args, **kwargs: prediction)
    results = pd.DataFrame(
        {
            "player_id": ["BUF", "KC"],
            "position": "DST",
            "recent_team": ["BUF", "KC"],
            "week": 1,
            "fantasy_points": 10.0,
            "fantasy_points_half_ppr": 10.0,
            "fantasy_points_standard": 10.0,
        }
    )
    with create_app().app_context():
        historical._apply_position_models(
            frame, frame, frame, "DST", results, opponent_weekly=frame
        )
    results[f"rotowire_pred_{scoring}"] = 12.0
    results[f"rotowire_comparison_pred_{scoring}"] = 2.0
    rows = _records_to_player_rows(results, scoring)
    assert rows[0]["actual"] == 10.0
    assert rows[0]["comparison_actual"] == 0.0
    assert rows[1]["comparison_actual"] is None
    assert rows[0]["ridge_pred"] == 10.0
    assert rows[0]["ridge_comparison_pred"] == 0.0
    assert rows[0]["rotowire_pred"] == 12.0
    assert rows[0]["rotowire_comparison_pred"] == 2.0
    assert rows[0]["nn_comparison_pred"] is None
    assert rows[0]["comparison_actual_basis"] == "shared_projected_components_v2"


def test_legacy_rows_do_not_infer_a_comparison_basis_from_native_totals():
    rows = _records_to_player_rows(
        pd.DataFrame(
            {
                "player_id": ["kicker"],
                "position": ["K"],
                "week": [1],
                "fantasy_points": [0.0],
                "nflcom_pred_ppr": [0.0],
            }
        )
    )
    assert rows[0]["actual"] == 0.0
    assert rows[0]["nflcom_pred"] == 0.0
    assert rows[0]["comparison_actual"] is None
    assert rows[0]["nflcom_comparison_pred"] is None
    assert rows[0]["comparison_actual_basis"] is None
    assert rows[0]["comparison_excluded_sources"] is None
