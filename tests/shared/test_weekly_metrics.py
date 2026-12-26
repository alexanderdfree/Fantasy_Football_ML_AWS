"""Position-independent weekly scoring and ranking on the same player slates."""

import numpy as np
import pandas as pd
import pytest

from src.shared.backtest import run_weekly_simulation
from src.shared.evaluation import compute_ranking_metrics

pytestmark = pytest.mark.unit


def _slates(weeks=4, players=15):
    rng = np.random.default_rng(42)
    points = rng.uniform(0, 25, weeks * players)
    return pd.DataFrame(
        {
            "week": np.repeat(np.arange(1, weeks + 1), players),
            "player_id": np.tile([f"P{i}" for i in range(players)], weeks),
            "fantasy_points": points,
            "pred_total": points + rng.normal(0, 2, len(points)),
            "pred_nn": points + rng.normal(0, 3, len(points)),
        }
    )


@pytest.mark.parametrize("weeks", [1, 4])
def test_weekly_rankings_and_backtest_agree(weeks):
    frame = _slates(weeks=weeks)
    models = {"Ridge": "pred_total", "NN": "pred_nn"}
    result = run_weekly_simulation(frame.copy(), models)
    # Include all weekly values and both season summaries in the determinism check.
    assert run_weekly_simulation(frame.copy(), models) == result
    assert set(result["season_summary"]) == set(models)
    for model, column in models.items():
        assert {"mae", "rmse", "r2"} <= result["season_summary"][model].keys()
        metrics = result["weekly_metrics"][model]
        assert [row["week"] for row in metrics] == list(range(1, weeks + 1))
        for row in metrics:
            assert {"mae", "rmse", "r2"} <= row.keys()
        ranking = compute_ranking_metrics(frame, column, top_k=12)
        weekly = ranking["weekly"]
        assert weekly == result["weekly_ranking"][model]
        assert len(weekly) == weeks
        assert all(0 <= row["top_k_hit_rate"] <= 1 for row in weekly)
        assert ranking["season_avg_hit_rate"] == pytest.approx(
            np.mean([row["top_k_hit_rate"] for row in weekly])
        )
        assert ranking["season_avg_spearman"] == pytest.approx(
            np.mean([row["spearman"] for row in weekly])
        )


def test_perfect_predictions():
    frame = _slates(weeks=2)
    frame["pred_total"] = frame["fantasy_points"]
    result = run_weekly_simulation(frame, {"Perfect": "pred_total"}, top_k=10)
    assert result["season_summary"]["Perfect"]["mae"] == 0
    ranking = compute_ranking_metrics(frame, top_k=10)
    assert ranking["weekly"] == result["weekly_ranking"]["Perfect"]
    assert len(ranking["weekly"]) == 2
    for row in ranking["weekly"]:
        assert row["top_k_hit_rate"] == 1
        assert row["spearman"] == pytest.approx(1)


@pytest.mark.parametrize(("weeks", "players", "k"), [(1, 2, 12), (2, 15, 50), (0, 15, 12)])
def test_small_weeks_are_scored_but_not_ranked(weeks, players, k):
    frame = _slates(weeks, players)
    result = run_weekly_simulation(frame, {"M": "pred_total"}, top_k=k)
    assert len(result["weekly_metrics"]["M"]) == weeks
    assert result["weekly_ranking"]["M"] == []
    if not weeks:
        assert np.isnan(result["season_summary"]["M"]["mae"])
    ranking = compute_ranking_metrics(frame, top_k=k)
    assert ranking["weekly"] == []
    assert ranking["season_avg_hit_rate"] == 0
    assert ranking["season_avg_spearman"] == 0


def test_constant_predictions_have_undefined_correlation():
    frame = _slates(weeks=1)
    frame["pred_total"] = 10.0
    assert np.isnan(compute_ranking_metrics(frame)["weekly"][0]["spearman"])
