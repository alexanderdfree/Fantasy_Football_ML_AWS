"""Unit tests for the rolling-origin driver in src/benchmarking/benchmark.py.

The per-origin training (``_score_origin``) and fold construction
(``_rolling_origin_inputs``) are monkeypatched, so these cover the driver's
iteration, mean±std aggregation, production-origin selection, and schema-safety
without training a model or touching data splits.
"""

from __future__ import annotations

import json
import statistics

import pandas as pd
import pytest

import src.benchmarking.benchmark as b

pytestmark = pytest.mark.unit


def _summary(pos, ridge_mae, nn_mae, *, with_lgbm=False):
    s = {
        "position": pos,
        "ridge_mae": ridge_mae,
        "ridge_r2": 0.40,
        "ridge_top12": 0.55,
        "nn_mae": nn_mae,
        "nn_r2": 0.42,
        "nn_top12": 0.58,
    }
    if with_lgbm:
        s.update({"lgbm_mae": nn_mae + 0.1, "lgbm_r2": 0.41, "lgbm_top12": 0.56})
    return s


def _rolling_summary(pos="RB"):
    s = _summary(pos, 4.7, 4.6)
    s["rolling_origin"] = b._aggregate_rolling_origin([(2025, dict(s))])
    return s


def _patch_benchmark_io(monkeypatch, tmp_path):
    monkeypatch.setattr(b, "RESULTS_FILE", str(tmp_path / "benchmark_results.json"))
    monkeypatch.setattr(b, "HISTORY_DIR", str(tmp_path / "history"))
    monkeypatch.setattr(b, "collect_global_config", lambda: {"test": True})
    monkeypatch.setattr(b, "collect_pos_config", lambda pos: {"position": pos})
    monkeypatch.setattr(b, "get_git_hash", lambda: "abc1234")
    monkeypatch.setattr(b, "utc_now_iso", lambda: "2026-06-01T12:00:00")
    monkeypatch.setattr(b, "upload_history", lambda path: pytest.fail("unexpected S3 sync"))


def test_aggregate_rolling_origin_mean_std_math():
    per_origin = [
        (2023, _summary("RB", 4.9, 4.8)),
        (2024, _summary("RB", 4.7, 4.6)),
        (2025, _summary("RB", 4.5, 4.4)),
    ]
    ro = b._aggregate_rolling_origin(per_origin)
    assert ro["n_origins"] == 3
    assert ro["test_seasons"] == [2023, 2024, 2025]
    assert [o["test_season"] for o in ro["per_origin"]] == [2023, 2024, 2025]
    assert ro["aggregate"]["ridge"]["mae_mean"] == round(statistics.mean([4.9, 4.7, 4.5]), 4)
    assert ro["aggregate"]["ridge"]["mae_std"] == round(statistics.stdev([4.9, 4.7, 4.5]), 4)
    assert ro["aggregate"]["nn"]["mae_mean"] == round(statistics.mean([4.8, 4.6, 4.4]), 4)


def test_aggregate_excludes_model_not_in_every_origin():
    """LightGBM present in only one origin must not appear in the aggregate (avoids
    averaging over a non-uniform model set)."""
    per_origin = [
        (2024, _summary("RB", 4.7, 4.6, with_lgbm=True)),
        (2025, _summary("RB", 4.5, 4.4, with_lgbm=False)),
    ]
    ro = b._aggregate_rolling_origin(per_origin)
    assert "lgbm" not in ro["aggregate"]
    assert "ridge" in ro["aggregate"] and "nn" in ro["aggregate"]
    # per_origin still records the lgbm number where it exists.
    assert "lgbm_mae" in ro["per_origin"][0] and "lgbm_mae" not in ro["per_origin"][1]


def test_rolling_origin_reports_rmse_first_without_averaging_incomplete_series(capsys):
    origins = [
        (2024, {**_summary("RB", 4.7, 4.6), "ridge_rmse": 6.0, "nn_rmse": 6.5}),
        (2025, {**_summary("RB", 4.5, 4.4), "ridge_rmse": 7.0}),
    ]
    ro = b._aggregate_rolling_origin(origins)
    assert ro["aggregate"]["ridge"]["rmse_mean"] == 6.5
    assert ro["aggregate"]["ridge"]["rmse_std"] == round(statistics.stdev([6.0, 7.0]), 4)
    assert ro["per_origin"][0]["nn_rmse"] == 6.5
    assert "nn_rmse" not in ro["per_origin"][1]
    assert ro["aggregate"]["nn"]["rmse_mean"] is None
    assert ro["aggregate"]["nn"]["rmse_std"] is None
    b._print_rolling_origin_table([{"position": "RB", "rolling_origin": ro}])
    out = " ".join(capsys.readouterr().out.split())
    assert "ridge RMSE 6.5000 +/- 0.7071 MAE 4.6000" in out
    assert "nn RMSE — +/- — MAE 4.5000" in out


def test_aggregate_single_origin_std_is_zero():
    ro = b._aggregate_rolling_origin([(2025, _summary("K", 3.0, 2.9))])
    assert ro["n_origins"] == 1
    assert ro["aggregate"]["ridge"]["mae_std"] == 0.0


def test_rolling_origin_equal_season_rmse_and_coverage_survive_parallel_merge(capsys):
    from src.benchmarking.parallel_train import _merge_cell_results
    from src.config import ROLLING_ORIGIN_TEST_SEASONS

    assert ROLLING_ORIGIN_TEST_SEASONS == [2022, 2023, 2024, 2025]
    cells, results = [], {}
    for i, year in enumerate(ROLLING_ORIGIN_TEST_SEASONS):
        key = f"K:{year}"
        cells.append((key, "K", year))
        results[key] = {
            **_summary("K", 3.0, 2.9),
            "ridge_rmse": 4.0 + i,
            "ridge_bias": -2.0 + i,
            "ridge_n": 500 + i * 10,
            "ridge_missing": 0,
            "ridge_n_weeks": 18,
            "ridge_top24_lineup_regret": 15.0 + i,
            "seed": 42,
            "evaluation_record": {"evaluation_data_id": str(year)},
            "cohorts": {"weekly_reference_top24": {"status": "unavailable", "n": None}},
        }
    rows, ordered, failed = _merge_cell_results(["K"], cells[::-1], results, rolling_origin=True)
    assert ordered == ["K"] and not failed
    ro = json.loads(json.dumps(rows, allow_nan=False))[0]["rolling_origin"]
    assert ro["served_model"] == "ridge"
    assert ro["weighting"] == "equal_season"
    assert ro["incomplete_served_seasons"] == []
    assert ro["prospective"] is False
    stats = ro["aggregate"]["ridge"]
    assert stats["rmse_mean"] == 5.5
    assert stats["rmse_std"] == round(statistics.stdev([4, 5, 6, 7]), 4)
    assert stats["bias_mean"] == -0.5
    assert stats["worst_rmse_season"] == 2025
    assert stats["top24_lineup_regret_mean"] == 16.5
    assert stats["n"] == 2060
    assert ro["by_role"]["development"]["aggregate"]["ridge"]["rmse_mean"] == 4.5
    assert ro["by_role"]["retrospective_confirmation"]["test_seasons"] == [2024, 2025]
    origin = ro["per_origin"][0]
    assert origin["train_seasons"] == list(range(2015, 2021))
    assert origin["val_seasons"] == [2021]
    assert origin["test_season"] == 2022
    assert origin["seed"] == 42
    assert origin["evaluation_record"] == {"evaluation_data_id": "2022"}
    assert origin["cohorts"]["weekly_reference_top24"]["status"] == "unavailable"
    b._print_rolling_origin_table(rows)
    output = capsys.readouterr().out
    assert "served model ridge" in output
    assert "RMSE 5.5000" in output
    assert "worst RMSE season 2025" in output


def test_rolling_origin_missing_metrics_do_not_silently_average_partial_years(capsys):
    one = {
        **_summary("K", 1, 2),
        "ridge_rmse": 3,
        "ridge_n": 40,
        "ridge_missing": 0,
        "ridge_n_weeks": 18,
    }
    two = {**one, "ridge_rmse": float("nan"), "ridge_n": 0}
    three = {**one, "ridge_n_weeks": 17}
    four = {**one, "cohorts": {"all": {"actual_rows_unavailable": 1}}}
    ro = b._aggregate_rolling_origin([(2022, one), (2023, two), (2024, three), (2025, four)])
    json.dumps(ro, allow_nan=False)
    assert ro["aggregate"]["ridge"]["rmse_mean"] is None
    assert ro["aggregate"]["ridge"]["worst_rmse_season"] is None
    assert ro["incomplete_served_seasons"] == [2023, 2024, 2025]
    b._print_rolling_origin_table([{"position": "K", "rolling_origin": ro}])
    assert "[incomplete coverage]" in capsys.readouterr().out


def test_future_year_replay_cannot_claim_prospective_status():
    ro = b._aggregate_rolling_origin([(2027, _summary("QB", 4, 3))])
    assert ro["per_origin"][0]["role"] == "historical_replay"
    assert not ro["prospective"]
    assert ro["incomplete_served_seasons"] == [2027]  # no attention results


def test_rolling_origin_separates_configured_dst_totals_from_shared_metrics():
    from src.shared.benchmark_utils import summarize_pipeline_result
    from src.shared.comparison_scoring import ACTUAL_BASIS

    result = {
        "ridge_metrics": {"total": {"mae": 7, "rmse": 8, "r2": 0.4}},
        "nn_metrics": {"total": {"mae": 6, "rmse": 7, "r2": 0.5}},
        "cohorts": {
            "all": {
                "actual_basis": ACTUAL_BASIS,
                "models": {"Ridge": {"mae": 1.0, "rmse": 2.0, "r2": 0.1, "n": 500, "bias": -0.5}},
            },
            "weekly_reference_top24": {"status": "partial", "n": 400},
        },
    }
    summary = summarize_pipeline_result("DST", result)
    final = b.finalize_rolling_origin("DST", [(2025, summary)])
    assert final["ridge_rmse"] == 8  # existing History contract
    report = final["rolling_origin"]
    assert report["aggregate"]["ridge"]["rmse_mean"] == 2.0
    assert report["aggregate"]["ridge"]["bias_mean"] == -0.5
    assert report["aggregate"]["nn"]["rmse_mean"] is None
    assert report["per_origin"][0]["actual_basis"] == ACTUAL_BASIS
    assert "weekly_reference_top24" in report["per_origin"][0]["incomplete_cohorts"]


def test_rolling_rejects_duplicate_seasons_wrong_position_and_missing_regression():
    qb = _summary("QB", 4, 3)
    with pytest.raises(ValueError, match="distinct scoring"):
        b._aggregate_rolling_origin([(2022, qb), (2022, qb)])
    with pytest.raises(ValueError, match="different positions"):
        b._aggregate_rolling_origin([(2022, qb), (2023, _summary("WR", 4, 3))])
    with pytest.raises(ValueError, match="regression origin"):
        b.finalize_rolling_origin("QB", [(2022, qb)])
    with pytest.raises(ValueError, match="different scoring definitions"):
        b._aggregate_rolling_origin([(2022, qb), (2023, {**qb, "shared_actual_basis": "v3"})])
    counts = {
        "train": {str(y): 100 for y in range(2013, 2021)},
        "validation": {"2021": 100},
        "score": {"2022": 100},
    }
    qb["split_counts"] = counts
    assert b._aggregate_rolling_origin([(2022, qb)])["per_origin"][0]["split_counts"] == counts
    del counts["train"]["2018"]
    with pytest.raises(ValueError, match="missing or unexpected train seasons"):
        b._aggregate_rolling_origin([(2022, qb)])


def test_run_rolling_origin_assembles_block_and_keeps_flat_keys(monkeypatch):
    # te placeholder carries the season int so the mocked scorer returns per-origin data.
    origins = [(ts, None, None, ts) for ts in (2023, 2024, 2025)]
    canned = {
        2023: _summary("RB", 4.9, 4.8),
        2024: _summary("RB", 4.8, 4.7),
        2025: _summary("RB", 4.7, 4.6),  # production origin
    }
    monkeypatch.setattr(b, "_rolling_origin_inputs", lambda pos: (origins, None))
    monkeypatch.setattr(b, "_score_origin", lambda pos, tr, va, te, cfg: dict(canned[te]))

    s = b.run_rolling_origin("RB")
    # Flat keys equal the production origin (test==TEST_SEASONS[0]==2025), so the
    # row stays comparable to a normal single-split run in the History tab.
    assert s["ridge_mae"] == 4.7
    assert s["nn_mae"] == 4.6
    ro = s["rolling_origin"]
    assert ro["n_origins"] == 3
    assert ro["test_seasons"] == [2023, 2024, 2025]
    assert ro["aggregate"]["ridge"]["mae_mean"] == round(statistics.mean([4.9, 4.8, 4.7]), 4)
    # Whole summary (flat keys + nested rolling_origin block) is JSON-serializable.
    json.dumps(s)


def test_score_one_origin_returns_only_the_requested_origin(monkeypatch):
    # The cell entry point: selects the origin whose test season matches and scores
    # only it (loading the position's folds once), returning (test_season, summary).
    origins = [(ts, None, None, ts) for ts in (2023, 2024, 2025)]
    canned = {
        2023: _summary("RB", 4.9, 4.8),
        2024: _summary("RB", 4.8, 4.7),
        2025: _summary("RB", 4.7, 4.6),
    }
    scored = []

    def _fake_score(pos, tr, va, te, cfg, seed=42):
        scored.append((te, seed))
        return dict(canned[te])

    monkeypatch.setattr(b, "_rolling_origin_inputs", lambda pos: (origins, None))
    monkeypatch.setattr(b, "_score_origin", _fake_score)

    ts, summary = b.score_one_origin("RB", 2024)
    assert ts == 2024
    assert summary["ridge_mae"] == 4.8 and summary["nn_mae"] == 4.7
    assert scored == [(2024, 42)]  # only the requested origin scored, default seed


def test_score_one_origin_raises_on_unknown_origin(monkeypatch):
    origins = [(ts, None, None, ts) for ts in (2023, 2024, 2025)]
    monkeypatch.setattr(b, "_rolling_origin_inputs", lambda pos: (origins, None))
    monkeypatch.setattr(b, "_score_origin", lambda *a, **k: pytest.fail("must not score"))
    with pytest.raises(ValueError, match="not a rolling origin"):
        b.score_one_origin("RB", 1999)


def test_sequential_rolling_origin_marks_history(tmp_path, monkeypatch, capsys):
    _patch_benchmark_io(monkeypatch, tmp_path)
    calls = []

    def fake_rolling_origin(pos):
        calls.append(pos)
        return _rolling_summary(pos)

    monkeypatch.setattr(b, "run_rolling_origin", fake_rolling_origin)
    b.main(["RB", "--rolling-origin", "--no-sync", "--sequential"])

    out = capsys.readouterr().out
    assert "# BENCHMARKING RB (ROLLING-ORIGIN)" in out
    assert calls == ["RB"]

    history_files = list((tmp_path / "history").glob("*.json"))
    assert len(history_files) == 1
    with open(history_files[0]) as f:
        entry = json.load(f)
    assert entry["mode"] == "rolling_origin"
    assert entry["purpose"] == "historical_walk_forward"
    assert entry["results"][0]["rolling_origin"]["test_seasons"] == [2025]


@pytest.mark.parametrize("position", ["K", "DST"])
def test_rolling_origin_uses_native_fold_preparation(monkeypatch, position):
    from src.config import ROLLING_ORIGIN_TEST_SEASONS
    from src.shared import position_data

    seasons = list(range(2012, max(ROLLING_ORIGIN_TEST_SEASONS) + 1))
    weekly = pd.DataFrame({"season": seasons})
    prepared = object()

    def native(pos, cfg):
        assert pos == position and cfg
        return weekly, prepared

    monkeypatch.setattr(position_data, "native_frame_and_config", native)
    origins, config = b._rolling_origin_inputs(position)
    assert config is prepared
    assert [origin[0] for origin in origins] == list(ROLLING_ORIGIN_TEST_SEASONS)
    for season, train, val, test in origins:
        assert train.season.min() == (2015 if position == "K" else 2013)
        assert train.season.max() == season - 2
        assert val.season.tolist() == [season - 1]
        assert test.season.tolist() == [season]
