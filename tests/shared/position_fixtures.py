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


def check_offense_targets(config, stats, expected_score, capsys):
    """Use independent raw stat examples and totals for each offensive position."""
    from src.shared.aggregate_targets import predictions_to_fantasy_points
    from src.shared.position_pipeline import build_position_callables

    compute = build_position_callables(config.name)["compute_targets_fn"]
    columns = (
        "passing_yards",
        "rushing_yards",
        "receiving_yards",
        "receptions",
        "passing_tds",
        "rushing_tds",
        "receiving_tds",
        "interceptions",
        "sack_fumbles_lost",
        "rushing_fumbles_lost",
        "receiving_fumbles_lost",
        "passing_2pt_conversions",
        "rushing_2pt_conversions",
        "receiving_2pt_conversions",
    )
    row = dict.fromkeys(columns, 0.0)
    sample = pd.DataFrame(
        [
            {**row, **stats, "fantasy_points": expected_score, "receiving_2pt_conversions": 1},
            {**row, "fantasy_points": 0},
            {
                **row,
                "sack_fumbles_lost": 1,
                "rushing_fumbles_lost": 1,
                "receiving_fumbles_lost": 1,
                "fantasy_points": -6,
            },
            {**row, "sack_fumbles_lost": 2, "fantasy_points": -4},
            {**row, "rushing_fumbles_lost": 1, "fantasy_points": -2},
        ]
    )
    check_missing_targets(compute, columns, dict.fromkeys(config.targets, 0.0))
    original = sample.copy()
    result = compute(sample)
    pd.testing.assert_frame_equal(sample, original)
    for name in config.targets:
        if name != "fumbles_lost":
            pd.testing.assert_series_equal(result[name], sample[name])
    assert result["fumbles_lost"].tolist() == [stats.get("rushing_fumbles_lost", 0), 0, 3, 2, 1]
    preds = {name: result[name].to_numpy() for name in config.targets}
    np.testing.assert_allclose(
        predictions_to_fantasy_points(config.name, preds, "ppr"), sample["fantasy_points"]
    )
    assert "target decomposition discrepancy" not in capsys.readouterr().out

    # A trick play may score outside the modeled components. Full fantasy
    # points must still reconcile, and corrupt upstream rows must trigger a warning.
    trick = pd.DataFrame(
        [
            {
                **row,
                "passing_yards": 25,
                "passing_tds": 1,
                "interceptions": 1,
                "rushing_yards": 10,
                "receiving_yards": 10,
                "receptions": 1,
                "fantasy_points": 6.0,
            }
        ]
    )
    compute(trick)
    assert "target decomposition discrepancy" not in capsys.readouterr().out
    compute(trick.assign(fantasy_points=999, fantasy_points_ppr=998))
    warnings = capsys.readouterr().out
    assert "target decomposition discrepancy" in warnings
    assert "differ from nflverse fantasy_points_ppr" in warnings


def real_cv_splits(position):
    """Select 25 high-volume players across all training, validation and test seasons."""
    from pathlib import Path

    from tests._skip_helpers import require_splits

    root = Path(__file__).resolve().parents[2] / "data" / "splits"
    require_splits(root)

    def read(name):
        frame = pd.read_parquet(root / f"{name}.parquet")
        return frame[frame["position"] == position]

    train = read("train")
    counts = train.groupby("player_id").size()
    # Retain each fixture's existing tie ordering.
    players = (
        counts.sort_values(ascending=False, kind="mergesort" if position == "RB" else "quicksort")
        .head(25)
        .index
    )
    train, val, test = (
        frame[frame["player_id"].isin(players)].copy()
        for frame in (train, read("val"), read("test"))
    )
    return pd.concat([train, val], ignore_index=True), test


def check_cross_validation(position, cfg, splits, workdir):
    """Run all four expanding-window folds once and check the final holdout."""
    from dataclasses import replace
    from time import monotonic

    import torch

    from src.shared.pipeline import run_cv_pipeline
    from src.training.context import RunContext

    full, test = splits
    np.random.seed(42)
    torch.manual_seed(42)
    context = replace(RunContext.defaults(seed=42), output_root=workdir)
    start = monotonic()
    result = run_cv_pipeline(position, cfg, full.copy(), test.copy(), context=context)
    assert monotonic() - start < 180
    models = ["ridge", "nn"]
    if cfg.get("train_lightgbm"):
        models.append("lgbm")
    for model in models:
        cv = result["cv_metrics"][model]["total"]
        holdout = result[f"{model}_metrics"]["total"]
        for metric in ("rmse", "mae", "r2"):
            values = cv[f"{metric}_per_fold"]
            assert len(values) == 4
            assert np.isfinite(values).all()
            assert cv[f"{metric}_mean"] == pytest.approx(np.mean(values))
            assert cv[f"{metric}_std"] == pytest.approx(np.std(values))
            assert np.isfinite(holdout[metric])
        assert 0 <= result[f"{model}_ranking"]["season_avg_hit_rate"] <= 1

    # RB's gated-ordinal TD heads don't use Ridge alpha selection.
    ridge_targets = (
        set(cfg["targets"])
        - set(cfg.get("two_stage_targets", {}))
        - set(cfg.get("classification_targets", {}))
    )
    assert ridge_targets
    for target in ridge_targets:
        assert result["best_cv_alphas"][target] > 0
    assert "sim_results" in result
    assert len(result["history"]["train_loss"]) >= 1
    assert "val_loss" in result["history"]
