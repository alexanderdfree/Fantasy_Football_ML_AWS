"""Unit tests for src/tuning/ablate_scheduler_type.py.

No training happens — ``run_position`` is driven with a fake ``run_fn`` and a
fake ``base_cfg`` so we test the config-swap, the data-identity sentinel, and the
verdict logic without a GPU or the real pipeline.
"""

from __future__ import annotations

import pytest

from src.tuning import ablate_scheduler_type as ast

pytestmark = pytest.mark.unit


# A cosine-production base config (QB/RB/WR/DST shape).
def _cosine_base():
    return {
        "scheduler_type": "cosine_warm_restarts",
        "cosine_t0": 40,
        "cosine_t_mult": 2,
        "cosine_eta_min": 1e-5,
        "nn_lr": 1e-3,
        "targets": ["a", "b"],
        "train_lightgbm": True,
    }


def _onecycle_base():
    return {
        "scheduler_type": "onecycle",
        "onecycle_max_lr": 1e-3,
        "onecycle_pct_start": 0.3,
        "nn_lr": 3e-4,
        "targets": ["a", "b"],
        "train_lightgbm": True,
    }


def test_canonical_params_per_type():
    cfg = _cosine_base()
    assert ast._canonical_params(cfg, "cosine_warm_restarts") == {
        "cosine_t0": 40,
        "cosine_t_mult": 2,
        "cosine_eta_min": 1e-5,
    }
    # onecycle peaks at 4x nn_lr.
    oc = ast._canonical_params(cfg, "onecycle")
    assert oc["onecycle_max_lr"] == pytest.approx(4e-3)
    assert oc["onecycle_pct_start"] == 0.3
    assert ast._canonical_params(cfg, "plateau") == {
        "plateau_factor": 0.5,
        "plateau_patience": 8,
    }


def test_scheduler_params_production_keeps_tuned_alt_canonical():
    base = _onecycle_base()  # production = onecycle, tuned max_lr 1e-3
    # Production type -> the position's own tuned params.
    assert ast._scheduler_params(base, "onecycle") == {
        "onecycle_max_lr": 1e-3,
        "onecycle_pct_start": 0.3,
    }
    # Alternative type -> canonical (cosine family-standard).
    assert ast._scheduler_params(base, "cosine_warm_restarts") == {
        "cosine_t0": 40,
        "cosine_t_mult": 2,
        "cosine_eta_min": 1e-5,
    }


def test_make_cfg_swaps_scheduler_and_drops_other_type_keys():
    base = _cosine_base()
    cfg = ast._make_cfg(base, "onecycle")
    assert cfg["scheduler_type"] == "onecycle"
    assert cfg["onecycle_max_lr"] == pytest.approx(4e-3)
    assert cfg["onecycle_pct_start"] == 0.3
    # Stale cosine keys removed so the active config is unambiguous.
    assert "cosine_t0" not in cfg
    assert "cosine_eta_min" not in cfg
    # LightGBM disabled (scheduler-free); base untouched (deep copy).
    assert cfg["train_lightgbm"] is False
    assert base["train_lightgbm"] is True
    assert base["scheduler_type"] == "cosine_warm_restarts"


def _fake_run_factory(attn_by_sched, ridge_by_sched=None, rmse_by_sched=None):
    """Build a fake run_fn returning per-scheduler metrics in the pipeline shape."""

    def fake_run(*frames, seed=42, config=None):
        sched = config["scheduler_type"]
        targets = config["targets"]
        attn = attn_by_sched[sched]
        rmse = (rmse_by_sched or {}).get(sched, attn + 1.5)
        ridge = (ridge_by_sched or {}).get(sched, 5.0)
        return {
            "attn_nn_metrics": {
                "total": {"rmse": rmse, "mae": attn},
                **{t: {"rmse": rmse / 2, "mae": attn / 2} for t in targets},
            },
            "nn_metrics": {
                "total": {"rmse": rmse + 0.05, "mae": attn + 0.05},
                **{t: {"mae": attn / 2} for t in targets},
            },
            "ridge_metrics": {"total": {"mae": ridge}},
        }

    return fake_run


def test_run_position_returns_summary_and_picks_best():
    base = _cosine_base()
    run_fn = _fake_run_factory({"onecycle": 4.2, "cosine_warm_restarts": 4.0, "plateau": 4.1})
    out = ast.run_position("RB", [42], run_fn=run_fn, base_cfg=base)
    summary = out["summary"]
    assert summary["sentinel_ok"] is True  # ridge constant across types
    assert len(out["rows"]) == 3
    # cosine (4.0) is best AND production → verdict winner == production.
    assert summary["verdict"]["winner"] == "cosine_warm_restarts"
    assert summary["production_type"] == "cosine_warm_restarts"
    # Aggregated means recorded for each scheduler.
    assert summary["aggregated"]["onecycle"]["attn_fp_mae_mean"] == pytest.approx(4.2)


def test_run_position_uses_rmse_when_mae_favors_production(capsys):
    run_fn = _fake_run_factory(
        {"onecycle": 4.0, "plateau": 4.2},
        rmse_by_sched={"onecycle": 6.1, "plateau": 5.8},
    )
    result = ast.run_position(
        "K", [42], ["onecycle", "plateau"], run_fn=run_fn, base_cfg=_onecycle_base()
    )
    summary = result["summary"]
    assert summary["primary_metric"] == "rmse"
    assert summary["aggregated"]["plateau"]["attn_targets_rmse_mean"]["a"] == pytest.approx(2.9)
    verdict = summary["verdict"]
    assert verdict["winner"] == "plateau"
    assert verdict["winner_attn_fp_rmse"] == pytest.approx(5.8)
    assert verdict["winner_attn_fp_mae"] == pytest.approx(4.2)
    assert verdict["margin_vs_production"] == pytest.approx(0.3)

    legacy_rows = [
        {k: v for k, v in row.items() if not k.endswith("rmse")} for row in result["rows"]
    ]
    legacy = ast.print_position_summary("K", legacy_rows, "onecycle", ["a", "b"])
    assert legacy["verdict"]["winner"] == "onecycle"
    assert "winner_attn_fp_rmse" not in legacy["verdict"]
    del legacy["primary_metric"]  # Prior uploads do not have a metric marker.
    capsys.readouterr()
    ast.print_cross_position([summary, legacy])
    output = capsys.readouterr().out
    assert "RMSE" in output and "6.1000" in output
    assert "MAE" in output and "4.0000" in output


def test_run_position_flags_alt_candidate_single_seed():
    base = _onecycle_base()  # production onecycle
    # cosine (alt) clearly beats production onecycle by > flat threshold.
    run_fn = _fake_run_factory({"onecycle": 4.30, "cosine_warm_restarts": 4.00, "plateau": 4.25})
    out = ast.run_position("K", [42], run_fn=run_fn, base_cfg=base)
    v = out["summary"]["verdict"]
    assert v["winner"] == "cosine_warm_restarts"
    assert v["margin_vs_production"] == pytest.approx(0.30)
    assert v["note"] == "alt_candidate_single_seed"


def test_run_position_sentinel_fails_on_ridge_mismatch():
    base = _cosine_base()
    run_fn = _fake_run_factory(
        {"onecycle": 4.2, "cosine_warm_restarts": 4.0, "plateau": 4.1},
        ridge_by_sched={"onecycle": 5.0, "cosine_warm_restarts": 5.5, "plateau": 5.0},
    )
    out = ast.run_position("RB", [42], run_fn=run_fn, base_cfg=base)
    assert out["summary"]["sentinel_ok"] is False
    assert out["summary"]["verdict"]["note"] == "sentinel_failed"


@pytest.mark.parametrize("only", [["onecycle"], ["plateau"], ["cosine_warm_restarts", "plateau"]])
def test_scheduler_subset_without_complete_comparison_still_reports(only):
    result = ast.run_position(
        "QB",
        [42],
        scheds=only,
        run_fn=_fake_run_factory(dict.fromkeys(ast.SCHEDULERS, 4.0)),
        base_cfg=_onecycle_base(),
    )
    assert len(result["rows"]) == len(only)
    assert result["summary"]["verdict"]["note"] == "incomplete"


def test_production_winner_noise_uses_alternative_dispersion():
    agg = {
        "onecycle": {"attn_fp_rmse_mean": 4.0, "attn_fp_rmse_std": 0.0},
        "plateau": {"attn_fp_rmse_mean": 4.1, "attn_fp_rmse_std": 1.0},
    }
    scores = {"onecycle": {1: 4.0, 2: 4.0, 3: 4.0}, "plateau": {1: 3.1, 2: 4.1, 3: 5.1}}
    result = ast._position_verdict("QB", agg, list(agg), "onecycle", scores, True)
    assert result["pooled_std"] == pytest.approx(1.0)
    assert result["paired_std"] == pytest.approx(1.0)
    assert result["note"] == "production_best_flat"


def test_scheduler_verdict_pairs_correlated_scores_by_seed():
    def run(*, seed, config):
        scores = {"onecycle": float(seed), "plateau": seed - 0.1}
        fake_run = _fake_run_factory(dict.fromkeys(scores, 3.0), rmse_by_sched=scores)
        return fake_run(seed=seed, config=config)

    result = ast.run_position(
        "QB", [4, 5, 6], ["onecycle", "plateau"], run_fn=run, base_cfg=_onecycle_base()
    )
    # Reverse one arm to ensure matching by seed, never by row order.
    rows = result["rows"][::2] + result["rows"][::-2]
    verdict = ast.print_position_summary("QB", rows, "onecycle", ["a", "b"])["verdict"]
    assert verdict["margin_vs_production"] == pytest.approx(0.1)
    assert verdict["paired_n"] == 3
    assert verdict["paired_std"] == pytest.approx(0.0)
    assert verdict["note"] == "alt_candidate_multiseed"
    incomplete = ast.print_position_summary("QB", rows[:-1], "onecycle", ["a", "b"])
    assert incomplete["verdict"]["note"] == "incomplete"


def test_result_is_json_serializable():
    import json

    base = _cosine_base()
    run_fn = _fake_run_factory({"onecycle": 4.2, "cosine_warm_restarts": 4.0, "plateau": 4.1})
    out = ast.run_position("RB", [42], run_fn=run_fn, base_cfg=base)
    # Must round-trip — the Batch container uploads this dict as JSON to S3.
    json.dumps(out)
