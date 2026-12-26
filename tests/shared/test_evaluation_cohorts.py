"""Contract tests for pregame selection, common truth, and serialized cohort reporting."""

import json
import time

import numpy as np
import pandas as pd
import pytest

from src.shared.evaluation_cohorts import (
    REFERENCE_VERSION,
    build_cohorts,
    merge_cohorts,
    reference_selection,
    regular_season_rows,
    seasonal_top_mask,
)

pytestmark = pytest.mark.unit


def frame(n=30):
    return pd.DataFrame(
        {
            "player_id": [f"p{i:02}" for i in range(n)],
            "position": "WR",
            "season": 2025,
            "week": 1,
            "fantasy_points": np.arange(n, dtype=float),
            "receiving_yards": np.arange(n, dtype=float) * 10,
            "receiving_tds": 0.0,
            "receptions": 0.0,
            "fumbles_lost": 0.0,
            "fg_yard_points": np.arange(n, dtype=float),
            "pat_points": 0.0,
            "fg_misses": 0.0,
            "xp_misses": 0.0,
            "prior_season_mean_shared_component_points": np.arange(n, dtype=float),
            "pred_ridge_total": np.arange(n, dtype=float) + 1,
            "pred_nn_total": np.arange(n, dtype=float) - 2,
        }
    )


def reference(n=30):
    return pd.DataFrame(
        {
            "player_id": [f"p{i:02}" for i in range(n)],
            "position": "WR",
            "season": 2025,
            "week": 1,
            "reference_rank": np.arange(1, n + 1),
            "reference_version": REFERENCE_VERSION,
        }
    )


def test_weekly_reference_cannot_change_with_actuals_or_model_forecasts():
    original = frame()
    first, _ = reference_selection("WR", original, reference(), 24)
    changed = original.assign(
        fantasy_points=999 - original.fantasy_points,
        pred_ridge_total=-100 * original.pred_ridge_total,
    )
    second, _ = reference_selection("WR", changed, reference(), 24)
    assert original.loc[first, "player_id"].tolist() == changed.loc[second, "player_id"].tolist()
    assert original.loc[first, "player_id"].tolist() == [f"p{i:02}" for i in range(24)]


def test_depth_chart_starters_ignore_outcomes_and_forecasts():
    from src.shared.evaluation_cohorts import depth_chart_starters

    base = frame().assign(depth_chart_rank=[1.0, 2.0, -1.0, np.nan, 1.0] * 6)
    mask, meta = depth_chart_starters(base, "WR")
    assert meta == {
        "status": "partial",
        "selection_basis": "pregame_depth_chart_rank_1",
        "unknown_membership": 12,
    }
    assert mask.isna().sum() == 12
    assert mask.sum() == 12
    changed = base.assign(fantasy_points=-base.fantasy_points, pred_ridge_total=0.0)
    assert depth_chart_starters(changed, "WR")[0].equals(mask)
    for position in ("K", "DST"):
        every, meta = depth_chart_starters(base.drop(columns="depth_chart_rank"), position)
        assert every.all() and meta["selection_basis"] == "one_unit_per_team_game"
    missing, meta = depth_chart_starters(base.drop(columns="depth_chart_rank"), "WR")
    assert not missing.any() and meta["reason"] == "depth_chart_missing"
    none, meta = depth_chart_starters(base.assign(depth_chart_rank=2.0), "WR")
    assert not none.any() and meta["reason"] == "no_depth_chart_starters"


def test_prior_importance_and_elite_selection_use_only_the_prior_season():
    from src.shared.evaluation_cohorts import (
        PRIOR_IMPORTANCE_COLUMN,
        elite_selection,
        prior_season_importance,
    )

    current = frame().drop(columns=PRIOR_IMPORTANCE_COLUMN)
    prior = frame().assign(season=2024, receiving_yards=np.arange(30, dtype=float)[::-1] * 10)
    importance = prior_season_importance(current, [prior], "WR")
    # Prior-season shared-component points: p00 scored the most in 2024.
    assert importance.iloc[0] == 29.0 and importance.iloc[29] == 0.0
    assert prior_season_importance(current, [], "WR").isna().all()
    ranked = current.assign(**{PRIOR_IMPORTANCE_COLUMN: importance})
    mask, meta = elite_selection(ranked, 24)
    assert meta["selected_players"] == 24 and meta["status"] == "available"
    assert ranked.loc[mask, "player_id"].tolist() == [f"p{i:02}" for i in range(24)]
    # This season's outcomes and forecasts cannot change membership.
    changed = ranked.assign(fantasy_points=-ranked.fantasy_points, pred_ridge_total=0.0)
    assert elite_selection(changed, 24)[0].equals(mask)
    empty, meta = elite_selection(current, 24)
    assert not empty.any() and meta["reason"] == "prior_season_scores_missing"


def test_elite_rank_precedes_current_season_participation_and_retains_ties():
    from src.shared.evaluation_cohorts import PRIOR_RANK_COLUMN, prior_season_standings

    # All tied. The first two by player ID never return, so p24 and p25
    # cannot be substituted for them. Do not count any postseason scores.
    prior = frame(26).assign(season=2024, receiving_yards=10.0)
    prior = pd.concat([prior, prior.iloc[[-1]].assign(week=19, receiving_yards=999)])
    current = frame(26).iloc[2:].copy()
    standings = prior_season_standings(current, [prior], "WR")
    assert standings[PRIOR_RANK_COLUMN].tolist() == list(range(3, 27))
    block = build_cohorts("WR", current, prior_frames=(prior,), reference=reference())
    assert block["elite_top24"]["n"] == 22
    assert block["elite_top24"]["selected_players"] == 22
    assert block["elite_top24"]["models"]["Ridge"]["mae"] == 1


def test_unobserved_depth_is_distinct_from_backup_and_keeps_partial_coverage():
    data = frame(4).assign(depth_chart_rank=1, depth_chart_rank_raw=[1, 2, -1, np.nan])
    block = build_cohorts("WR", data, reference=reference())["weekly_depth_starters"]
    assert block["status"] == "partial" and block["unknown_membership"] == 2
    assert block["n"] == 1
    blank = data.assign(depth_chart_rank_raw=-1)
    missing = build_cohorts("WR", blank, reference=reference())["weekly_depth_starters"]
    assert missing["status"] == "unavailable" and missing["unknown_membership"] == 4
    assert missing["n"] is None


def test_missing_actuals_do_not_promote_reference_rank_25():
    observed = frame().iloc[1:]
    mask, meta = reference_selection("WR", observed, reference(), 24)
    assert int(mask.sum()) == 23
    assert "p24" not in set(observed.loc[mask, "player_id"])
    assert meta["reference_n"] == 24


def test_seasonal_selection_excludes_playoffs_and_keeps_full_fantasy_truth():
    regular = frame().assign(season_type="REG")
    playoff = regular.iloc[[0]].assign(season_type="POST", week=19, fantasy_points=10000)
    data = regular_season_rows(pd.concat([regular, playoff], ignore_index=True))
    assert len(data) == 30
    selected = data[seasonal_top_mask(data, 24)]
    assert "p00" not in set(selected.player_id)
    assert "p29" in set(selected.player_id)


def test_legacy_week_numbers_exclude_postseason_without_type_column():
    data = pd.DataFrame({"season": [2020, 2020, 2025, 2025], "week": [17, 18, 18, 19]})
    assert regular_season_rows(data).index.tolist() == [0, 2]


def test_cohorts_have_distinct_definitions_and_shared_component_errors():
    data = frame()
    data["fantasy_points"] += 7  # e.g. WR rushing points outside the receiving heads
    block = build_cohorts("WR", data, reference=reference())
    assert block["weekly_reference_top24"]["n"] == 24
    assert block["elite_top24"]["n"] == 24
    assert block["weekly_reference_top24"]["cohort_hash"] != block["elite_top24"]["cohort_hash"]
    assert block["weekly_reference_top24"]["models"]["Ridge"]["bias"] == 1
    assert block["weekly_reference_top24"]["models"]["Ridge"]["mae"] == 1
    assert block["weekly_reference_top24"]["actual_basis"] == "shared_projected_components_v2"
    assert block["weekly_actual_top24"]["models"]["Ridge"]["hit_rate"] == 1


def test_reference_reader_isolated_by_run_context_and_explicit_directory(tmp_path):
    from src.shared import evaluation_cohorts as cohorts
    from src.training.context import RunContext, use_context

    first = RunContext(tmp_path / "out-one", tmp_path / "data-one")
    second = RunContext(tmp_path / "out-two", tmp_path / "data-two")
    for context in (first, second):
        context.raw_root.mkdir(parents=True)
    reference().to_parquet(first.raw_root / cohorts.REFERENCE_FILENAME)
    reversed_reference = reference().assign(reference_rank=np.arange(30, 0, -1))
    reversed_reference.to_parquet(second.raw_root / cohorts.REFERENCE_FILENAME)
    data = frame()
    data["pred_ridge_total"] = data["fantasy_points"] + np.arange(len(data))
    with use_context(first):
        one = build_cohorts("WR", data)["weekly_reference_top24"]
        assert cohorts.reference_path().parent == first.raw_root
        explicit = build_cohorts("WR", data, reference_dir=second.raw_root)[
            "weekly_reference_top24"
        ]
    with use_context(second):
        two = build_cohorts("WR", data)["weekly_reference_top24"]
    assert one["cohort_hash"] != two["cohort_hash"]
    assert one["models"]["Ridge"]["mae"] == 11.5
    assert two["models"]["Ridge"]["mae"] == 17.5
    assert explicit == two


def test_missing_run_reference_never_falls_back_to_ambient_cache(tmp_path, monkeypatch):
    from src.shared import evaluation_cohorts as cohorts
    from src.training.context import RunContext, use_context

    ambient = tmp_path / "ambient"
    ambient.mkdir()
    reference().to_parquet(ambient / cohorts.REFERENCE_FILENAME)
    monkeypatch.setattr(cohorts, "CACHE_DIR", str(ambient))
    assert cohorts.load_reference() is not None
    context = RunContext(tmp_path / "outputs", tmp_path / "missing-inputs")
    with use_context(context):
        assert cohorts.load_reference() is None
        result = build_cohorts("WR", frame())["weekly_reference_top24"]
    assert result["status"] == "unavailable"
    assert result["reason"] == "reference_artifact_missing"


def test_missing_reference_and_prior_information_are_explicit(monkeypatch):
    monkeypatch.setattr("src.shared.evaluation_cohorts.load_reference", lambda: None)
    block = build_cohorts("WR", frame().drop(columns="prior_season_mean_shared_component_points"))
    for name in ("elite_top24", "weekly_reference_top24"):
        assert block[name]["status"] == "unavailable"
        assert block[name]["n"] is None
        assert block[name]["reason"]
    assert "seasonal_actual_top24" in block


def test_k_does_not_use_offensive_prior_scores():
    data = frame().assign(position="K", prior_season_mean_fantasy_points=0)
    past = frame().assign(position="K", season=2024)
    without = build_cohorts("K", data, reference=reference())
    assert without["elite_top24"]["status"] == "unavailable"
    with_native_totals = build_cohorts("K", data, prior_frames=(past,), reference=reference())
    assert with_native_totals["elite_top24"]["n"] == 24


def test_full_fantasy_prior_mean_is_not_a_shared_component_prior():
    data = frame().rename(
        columns={"prior_season_mean_shared_component_points": "prior_season_mean_fantasy_points"}
    )
    block = build_cohorts("WR", data, reference=reference())
    assert block["elite_top24"]["reason"] == "prior_season_scores_missing"


def test_batch_extract_merge_and_history_summary_preserve_identical_cohorts():
    from src.batch.train import _extract_metrics, _merged_split_metrics
    from src.shared.benchmark_utils import summarize_pipeline_result

    data = frame()
    all_cohorts = build_cohorts("WR", data, reference=reference())
    total = {"total": {"mae": 1.0, "r2": 0.5, "rmse": 1.0}}
    cpu = {
        "ridge_metrics": total,
        "cohorts": build_cohorts("WR", data.drop(columns="pred_nn_total"), reference=reference()),
    }
    nn = {
        "nn_metrics": total,
        "cohorts": build_cohorts(
            "WR", data.drop(columns="pred_ridge_total"), reference=reference()
        ),
    }
    serialized = [_extract_metrics("WR", result) for result in (nn, cpu)]
    serialized = json.loads(json.dumps(serialized))
    merged = _merged_split_metrics("WR", "test", *serialized, {}, time.monotonic())
    summary = summarize_pipeline_result("WR", json.loads(json.dumps(merged)))
    assert summary["cohorts"] == all_cohorts


def test_split_merge_rejects_different_truth_or_reference_membership():
    a = build_cohorts("WR", frame().drop(columns="pred_nn_total"), reference=reference())
    b = build_cohorts(
        "WR",
        frame().drop(columns="pred_ridge_total").assign(receiving_yards=9999),
        reference=reference(),
    )
    with pytest.raises(ValueError, match="cohort mismatch"):
        merge_cohorts(a, b)


def test_rolling_origin_serialization_retains_each_origins_cohorts():
    from src.benchmarking.benchmark import finalize_rolling_origin

    cohort = build_cohorts("WR", frame(), reference=reference())
    rows = [(year, {"position": "WR", "ridge_mae": 1, "cohorts": cohort}) for year in (2024, 2025)]
    result = json.loads(json.dumps(finalize_rolling_origin("WR", rows)))
    assert all(row["cohorts"] == cohort for row in result["rolling_origin"]["per_origin"])


def test_time_slices_and_per_model_coverage_leave_missing_predictions_ungraded():
    data = frame(7).assign(week=[1, 4, 5, 14, 15, 18, 19])
    data.loc[1, "pred_ridge_total"] = np.nan
    data.loc[5, "pred_ridge_total"] = np.inf
    block = build_cohorts("WR", data, reference=reference())
    assert block["all"]["n"] == block["all"]["n_weeks"] == 6
    assert [block[key]["n"] for key in ("weeks_1_4", "weeks_5_14", "weeks_15_18")] == [2, 2, 2]
    assert block["all"]["models"]["Ridge"] == {
        "n": 4,
        "n_weeks": 4,
        "missing": 2,
        "rmse": 1.0,
        "mae": 1.0,
        "r2": round(1 - 4 / 8.75, 4),
        "bias": 1.0,
    }
    assert block["all"]["models"]["NN"]["n"] == 6
    json.dumps(block, allow_nan=False)


def test_cohorts_distinguish_rookies_from_unseen_ids_including_a_short_season_veteran(tmp_path):
    from src.config import SEASONS

    data = frame(4).assign(is_rookie=1)
    players = data[["player_id", "season"]].assign(
        entry_year=[2020, 2024, None, None], rookie_year=[None, None, 2025, None]
    )
    players.to_parquet(tmp_path / f"rosters_{SEASONS[0]}_{SEASONS[-1]}.parquet")
    fit = frame(1).assign(season=2023)
    val = frame(2).assign(season=2024)
    block = build_cohorts(
        "WR", data, prior_frames=(fit, val), reference=reference(), reference_dir=tmp_path
    )
    assert block["unseen_in_fit"]["n"] == 3
    assert block["rookie"]["n"] == 1
    assert block["rookie"]["unknown_membership"] == 1
    assert block["rookie"]["status"] == "partial"
    refitted = build_cohorts(
        "WR", data, prior_frames=(val, val), reference=reference(), reference_dir=tmp_path
    )
    assert refitted["unseen_in_fit"]["n"] == 2
    assert refitted["rookie"]["cohort_hash"] == block["rookie"]["cohort_hash"]
    assert build_cohorts("WR", data, reference_dir=tmp_path)["unseen_in_fit"]["n"] is None


def test_transitions_use_chronology_and_observed_ranks_before_truth_filtering():
    data = frame(7).assign(
        player_id="repeat",
        week=[2, 1, 3, 7, 6, 5, 4],
        recent_team=["KC", "KC", "KC", "BUF", "BUF", "BUF", "KC"],
        depth_chart_rank=1,
        depth_chart_rank_raw=[1, 2, 1, 1, -1, 1, 2],
        actual_projected_total=[np.nan, 1, 2, 3, 4, 5, 6],
    )
    data.loc[1, "depth_chart_rank"] = 2
    block = build_cohorts("WR", data, reference=reference())
    assert block["all"]["n"] == 6
    assert block["weekly_depth_starters"]["n"] == 3
    # Week 2 had no truth and Week 3 was already a starter. Week 5 changed
    # team, and Week 7 follows an unknown rank. None establishes promotion.
    assert block["newly_promoted"]["n"] == 0
    assert block["changing_teams"]["n"] == 1
    data.loc[0, "actual_projected_total"] = 0
    block = build_cohorts("WR", data, reference=reference())
    assert block["newly_promoted"]["n"] == 1
    assert block["weekly_depth_starters"]["n"] == 4


def test_elite_membership_is_selected_before_losing_current_unavailable_actuals():
    data = frame(25)
    data.loc[24, "receptions"] = np.nan
    cohort = build_cohorts("WR", data, reference=reference())["elite_top24"]
    assert cohort["selected_players"] == 24
    assert cohort["n"] == 23


def test_native_units_report_depth_without_offense_metadata():
    k = build_cohorts("K", frame(10).assign(position="K"), reference=reference())
    assert k["weekly_depth_starters"]["n"] == 10
    assert k["weekly_depth_starters"]["selection_basis"] == "one_unit_per_team_game"
    assert k["newly_promoted"]["status"] == "unavailable"
