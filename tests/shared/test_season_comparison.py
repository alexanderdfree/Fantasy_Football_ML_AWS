"""Statistical contracts for the paired walk-forward report."""

import json
from copy import deepcopy
from itertools import product

import numpy as np
import pytest

from src.evaluation.season_comparison import summarize_comparison

pytestmark = pytest.mark.unit


def cell(year, variant, seed, errors):
    return {
        "position": "QB",
        "model": "attn_nn",
        "variant": variant,
        "season": year,
        "seed": seed,
        "provenance": {
            "code_id": "main",
            "data_id": "fixed",
            "execution": {"seed": seed, "regime": "eager"},
            "policy_id": "frozen",
        },
        "rows": [
            {
                "player_id": f"QB-{i}",
                "season": year,
                "week": week,
                "actual": float(i),
                "prediction": float(i) + err,
            }
            for week, group in enumerate(errors, 1)
            for i, err in enumerate(group)
        ],
    }


def report(records, *, years=(2023,), seeds=(42,), variants=("baseline", "refit")):
    data = summarize_comparison(
        records, positions=["QB"], seasons=list(years), seeds=list(seeds), variants=list(variants)
    )
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    return data


def test_weight_seasons_equally_and_resample_whole_weeks_on_paired_truth():
    records = [
        cell(2022, "baseline", 42, [[3, 3], [3]]),
        cell(2022, "refit", 42, [[0, 0], [6]]),
        cell(2023, "baseline", 42, [[1] * 4, [1] * 2]),
        cell(2023, "refit", 42, [[-3] * 4, [-3] * 2]),
    ]
    summary = report(records, years=[2022, 2023])
    records[1]["rows"].reverse()
    assert report(records[::-1], years=[2022, 2023]) == summary
    assert summary["complete"] and not summary["coverage_complete"]
    comparison = summary["comparisons"][0]
    a, b = comparison["by_season"]
    assert (a["n"], b["n"]) == (3, 6)
    # Two equally likely week blocks with unequal sizes. The intermediate
    # draw must use all three rows in their original proportions.
    assert a["metrics"]["mae"]["delta_mean"] == -1
    assert a["metrics"]["rmse"]["delta_mean"] == pytest.approx(np.sqrt(12) - 3)
    assert a["metrics"]["rmse"]["week_ci95"] == [-3, 3]
    assert [row["metrics"]["mae"]["delta_mean"] for row in a["by_week"]] == [-3, 3]
    assert a["metrics"]["lineup_regret"] is None
    assert b["metrics"]["bias"]["delta_mean"] == -4
    avg = comparison["equal_season"]["mae"]
    assert avg["delta_mean"] == 0.5
    assert avg["season_sd"] == pytest.approx(3 / np.sqrt(2))
    assert avg["week_ci95"] == [-0.5, 2.5]
    assert avg["worst_season"] == 2023
    assert avg["worst_delta"] == 2


def test_seed_spread_is_paired_and_distinct_from_week_interval():
    # In every draw the average paired RMSE change is -1. Stacking seeds
    # into a single population and computing a pooled RMSE would be wrong.
    records = [
        cell(2023, "baseline", 7, [[2], [2]]),
        cell(2023, "baseline", 42, [[0], [0]]),
        cell(2023, "refit", 7, [[0], [0]]),
        cell(2023, "refit", 42, [[0], [0]]),
    ]
    summary = report(records, seeds=[42, 7])
    metrics = summary["comparisons"][0]["by_season"][0]["metrics"]
    assert metrics["rmse"]["paired_deltas"] == [0, -2]
    assert metrics["rmse"]["delta_mean"] == -1
    assert metrics["rmse"]["delta_sd"] == pytest.approx(np.sqrt(2))
    assert metrics["rmse"]["week_ci95"] == [-1, -1]


def test_missing_seed_suppresses_summary_and_reports_exact_missing_cell():
    records = [
        cell(y, v, s, [[1]]) for y, s, v in product([2022, 2023], [42, 7], ["baseline", "refit"])
    ]
    result = report(records[:-1], years=[2022, 2023], seeds=[7, 42])
    assert not result["complete"]
    assert result["missing"] == [dict(position="QB", season=2023, seed=7, variant="refit")]
    comp = result["comparisons"][0]
    assert comp["equal_season"] is None
    assert [r["season"] for r in comp["by_season"]] == [2022]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("player_id", "", "player identities"),
        ("player_id", "replacement", "Mismatched"),
        ("week", 19, "regular season"),
        ("week", 1.5, "regular season"),
        ("season_type", "POST", "regular season"),
        ("season", 2024, "regular season"),
        ("actual", np.inf, "Nonfinite"),
        ("actual", 0.00001, "Mismatched"),
        ("prediction", np.nan, "Nonfinite"),
    ],
)
def test_invalid_or_unpaired_rows_rejected(field, value, reason):
    records = [cell(2023, v, 42, [[1, 2]]) for v in ["baseline", "refit"]]
    records[1]["rows"][0][field] = value
    with pytest.raises(ValueError, match=reason):
        report(records)


def test_duplicate_rows_cells_or_missing_provenance_rejected():
    records = [cell(2023, v, 42, [[0]]) for v in ["baseline", "refit"]]
    with pytest.raises(ValueError, match="duplicate campaign"):
        report([*records, records[1]])
    records[1]["rows"] *= 2
    with pytest.raises(ValueError, match="Duplicate player-week"):
        report(records)
    records[1]["rows"].pop()
    records[1]["provenance"]["execution"]["regime"] = "stacked"
    with pytest.raises(ValueError, match="Inconsistent campaign provenance"):
        report(records)
    records[1]["provenance"]["execution"]["regime"] = "eager"
    records[1]["provenance"]["data_id"] = "foreign"
    with pytest.raises(ValueError, match="Inconsistent campaign provenance"):
        report(records)
    del records[1]["provenance"]
    with pytest.raises(ValueError, match="Incomplete provenance"):
        report(records)


def test_protected_coverage_and_fit_dependent_subgroups():
    records = [cell(2023, v, 42, [[1]] * 18) for v in ["baseline", "refit"]]
    meta = {
        "n": 18,
        "cohort_hash": "same",
        "status": "available",
        "models": {"Attention NN": {"mae": 1.0, "rmse": 1.0, "bias": 1.0, "n": 18}},
    }
    for r in records:
        r["cohorts"] = {
            name: deepcopy(meta)
            for name in (
                "weekly_depth_starters",
                "elite_top24",
                "weekly_reference_top24",
                "unseen_in_fit",
            )
        }
    records[1]["cohorts"]["unseen_in_fit"]["cohort_hash"] = "different"
    records[1]["cohorts"]["elite_top24"]["models"]["Attention NN"]["rmse"] = 1.5
    result = report(records)
    assert result["coverage_complete"]
    row = result["comparisons"][0]["by_season"][0]
    assert row["protected_error_increases"] == ["elite_top24.rmse"]
    groups = row["cohorts"]
    assert groups["unseen_in_fit"]["reason"] == "unmatched_cohorts"
    assert "metrics" not in groups["unseen_in_fit"]
    assert groups["elite_top24"]["metrics"]["mae"]["paired_deltas"] == [0.0]
    partial = report([{**r, "unavailable_actuals": 1} for r in records])
    assert partial["complete"] and not partial["coverage_complete"]
    assert partial["comparisons"][0]["by_season"][0]["unavailable_actuals"] == 1
    for r in records:
        r["cohorts"]["weekly_reference_top24"] = {"status": "unavailable", "reason": "no_archive"}
        r["cohorts"]["weekly_depth_starters"]["models"]["Attention NN"]["n"] = 17
    result = report(records)
    assert not result["coverage_complete"]
    groups = result["comparisons"][0]["by_season"][0]["cohorts"]
    assert groups["weekly_reference_top24"]["reason"] == "no_archive"
    assert groups["weekly_depth_starters"]["reason"] == "incomplete_model_scores"


def test_rankings_use_common_weekly_slate_and_one_week_has_no_interval():
    records = [
        cell(2023, "baseline", 42, [[0] * 25]),
        cell(2023, "refit", 42, [[100] + [0] * 24]),
    ]
    year = report(records)["comparisons"][0]["by_season"][0]
    assert year["ranked_weeks"] == 1
    assert year["metrics"]["lineup_regret"]["delta_mean"] == 1
    assert year["metrics"]["hit_rate"]["candidate"] == round(23 / 24, 4)
    assert year["metrics"]["mae"]["week_ci95"] is None
    assert year["metrics"]["mae"]["delta_sd"] is None


def test_window_comparison_holds_refit_policy_fixed_and_preserves_all_pairs():
    variants = ["baseline", "refit", "refit6"]
    records = [cell(2023, v, 42, [[error]]) for v, error in zip(variants, [4, 3, 1], strict=True)]
    result = report(records, variants=variants)
    assert [r["equal_season"]["mae"]["delta_mean"] for r in result["comparisons"]] == [-1, -3]
    window = result["window_comparisons"][0]
    assert (window["baseline"], window["variant"]) == ("refit", "refit6")
    assert window["equal_season"]["mae"]["delta_mean"] == -2
    records[2]["unavailable_actuals"] = 1
    with pytest.raises(ValueError, match="Inconsistent actual coverage"):
        report(records, variants=variants)


def test_all_served_position_models_use_correct_cohort_column():
    from src.contracts.api import SERVED_MODEL
    from src.shared.evaluation_cohorts import MODEL_COLUMNS

    records = []
    for pos, model in SERVED_MODEL.items():
        label = next(k for k, v in MODEL_COLUMNS.items() if v == f"pred_{model}_total")
        for variant in ("baseline", "refit"):
            record = cell(2023, variant, 42, [[1]])
            record.update(position=pos, model=model)
            record["cohorts"] = {
                "weekly_depth_starters": {
                    "status": "available",
                    "n": 1,
                    "cohort_hash": "fixed",
                    "models": {label: {"n": 1, "mae": 1, "rmse": 1, "bias": 1}},
                }
            }
            records.append(record)
    summary = summarize_comparison(
        records,
        positions=list(SERVED_MODEL),
        seasons=[2023],
        seeds=[42],
        variants=["baseline", "refit"],
    )
    assert len(summary["comparisons"]) == 6
    for row in summary["comparisons"]:
        assert row["model"] == SERVED_MODEL[row["position"]]
        cohort = row["by_season"][0]["cohorts"]["weekly_depth_starters"]
        assert cohort["status"] == "available"
        assert cohort["metrics"]["mae"]["delta_mean"] == 0
