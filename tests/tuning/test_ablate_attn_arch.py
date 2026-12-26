"""Exercise actual model arguments, paired metrics and eager ablation reports."""

from __future__ import annotations

import pytest

from src.shared.position_config import attention_kwargs
from src.tuning import ablate_attn_arch as aaa
from src.tuning.ablation_runner import AblationJob, AblationResult

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Module surface checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("nested", [False, True])
def test_variants_reach_the_attention_constructor(nested):
    from src.shared.registry import get_config
    from src.training.contracts import resolve_recipe

    position = "K" if nested else "QB"
    base = {**get_config(position), "attn_positional_encoding": True}
    baseline = attention_kwargs(
        resolve_recipe(position, base, require_runtime=False), nested=nested
    )
    expected = {
        "baseline": {},
        "temp": {"learn_attn_temperature": True},
        "seqdrop": {"history_dropout": 0.1},
        "swiglu": {"use_swiglu_encoder": True},
        "entropy": {"attn_entropy_coeff": 0.01},
        "alibi": {"use_alibi_bias": True},
        "alibi_only": {"use_alibi_bias": True, "use_positional_encoding": False},
        "selfattn": {"self_attn_layers": 1},
        "condq": {"condition_queries_on_static": True},
    }
    assert list(aaa.VARIANTS) == list(expected)
    for name, (_, overrides) in aaa.VARIANTS.items():
        cfg = aaa._make_cfg(base, overrides)
        actual = attention_kwargs(
            resolve_recipe(position, cfg, require_runtime=False), nested=nested
        )
        assert actual == {**baseline, **expected[name]}, name
        for key, value in expected[name].items():
            assert type(actual[key]) is type(value)


# ---------------------------------------------------------------------------
# _make_cfg
# ---------------------------------------------------------------------------


def test_make_cfg_disables_lightgbm_applies_override_and_deep_copies():
    base = {
        "targets": ["rushing_yards", "rushing_tds"],
        "train_lightgbm": True,
        "huber_deltas": {"rushing_yards": 15.0},
    }
    cfg = aaa._make_cfg(base, {"attn_use_alibi_bias": True})

    assert cfg["train_lightgbm"] is False
    assert cfg["attn_use_alibi_bias"] is True
    # Base config is untouched (deep copy, no leak).
    assert base["train_lightgbm"] is True
    assert "attn_use_alibi_bias" not in base
    # Nested containers are copied, not shared.
    cfg["huber_deltas"]["rushing_yards"] = 1.0
    assert base["huber_deltas"]["rushing_yards"] == 15.0


def test_make_cfg_baseline_only_disables_lightgbm():
    """Baseline override is empty — only LightGBM is flipped."""
    base = {"targets": ["rushing_yards"], "train_lightgbm": True, "train_ridge": True}
    cfg = aaa._make_cfg(base, {})
    assert cfg["train_lightgbm"] is False
    assert cfg["train_ridge"] is True


# ---------------------------------------------------------------------------
# _extract_run_payload
# ---------------------------------------------------------------------------


def test_extract_run_payload_raises_when_metrics_missing():
    with pytest.raises(RuntimeError, match="missing metrics"):
        aaa._extract_run_payload(
            {"attn_nn_metrics": None, "nn_metrics": None, "ridge_metrics": None},
            targets=["rushing_yards"],
            metadata={},
        )


def test_extract_run_payload_raises_when_only_attn_present():
    result = {
        "attn_nn_metrics": {"total": {"mae": 4.0}, "rushing_yards": {"mae": 20.0}},
        # nn_metrics and ridge_metrics missing
    }
    with pytest.raises(RuntimeError, match="missing metrics"):
        aaa._extract_run_payload(result, targets=["rushing_yards"], metadata={})


def test_extract_run_payload_maps_all_fields():
    result = {
        "attn_nn_metrics": {
            "total": {"mae": 4.21, "rmse": 5.90},
            "rushing_yards": {"mae": 20.5, "rmse": 28.1},
            "rushing_tds": {"mae": 0.3, "rmse": 0.5},
        },
        "nn_metrics": {"total": {"mae": 4.50, "rmse": 6.10}},
        "ridge_metrics": {"total": {"mae": 4.72, "rmse": 6.30}},
    }
    payload = aaa._extract_run_payload(
        result,
        targets=["rushing_yards", "rushing_tds"],
        metadata={"variant_label": "alibi"},
    )

    assert payload["metrics"]["attn_fp_mae"] == pytest.approx(4.21)
    assert payload["metrics"]["base_fp_mae"] == pytest.approx(4.50)
    assert payload["metrics"]["ridge_fp_mae"] == pytest.approx(4.72)
    assert payload["metrics"]["attn_fp_rmse"] == pytest.approx(5.90)
    assert payload["metrics"]["base_fp_rmse"] == pytest.approx(6.10)
    assert payload["metrics"]["ridge_fp_rmse"] == pytest.approx(6.30)
    assert payload["metrics"]["attn_targets"] == {
        "rushing_yards": pytest.approx(20.5),
        "rushing_tds": pytest.approx(0.3),
    }
    assert payload["metrics"]["attn_targets_rmse"] == {
        "rushing_yards": pytest.approx(28.1),
        "rushing_tds": pytest.approx(0.5),
    }
    assert payload["timings"] == {}
    assert payload["metadata"]["variant_label"] == "alibi"


# ---------------------------------------------------------------------------
# _build_jobs
# ---------------------------------------------------------------------------


def test_build_jobs_produces_correct_job_count_and_shape():
    jobs = aaa._build_jobs(
        position="RB",
        seeds=[42, 43, 44],
        variants=["baseline", "alibi", "seqdrop"],
    )
    # 3 seeds × 3 variants = 9 jobs
    assert len(jobs) == 9
    assert all(isinstance(j, AblationJob) for j in jobs)
    assert all(j.position == "RB" for j in jobs)
    assert all(j.run_fn is aaa._execute_attn_arch_job for j in jobs)
    assert all(j.metadata["run_kind"] == "experiment" for j in jobs)
    # Every (seed, variant) pair appears exactly once.
    pairs = [(j.seed, j.variant) for j in jobs]
    assert len(set(pairs)) == 9


# ---------------------------------------------------------------------------
# print_summary (decision table + sentinel)
# ---------------------------------------------------------------------------


def _make_result(
    variant: str,
    seed: int,
    attn: float,
    base: float,
    ridge: float,
    targets: dict[str, float] | None = None,
    attn_rmse: float | None = None,
) -> AblationResult:
    return AblationResult(
        position="RB",
        seed=seed,
        variant=variant,
        metrics={
            "attn_fp_mae": attn,
            "base_fp_mae": base,
            "ridge_fp_mae": ridge,
            "attn_fp_rmse": attn_rmse if attn_rmse is not None else attn + 1.5,
            "base_fp_rmse": base + 1.5,
            "ridge_fp_rmse": ridge + 1.5,
            "attn_targets": targets or {"rushing_yards": 20.2, "rushing_tds": 0.29},
            "attn_targets_rmse": {"rushing_yards": 28.0, "rushing_tds": 0.5},
        },
        timings={},
        metadata={"run_kind": "experiment"},
    )


def test_print_summary_handles_empty_results():
    """Edge case: empty results list must not raise."""
    ok = aaa.print_summary([], ["rushing_yards"], [aaa.BASELINE])
    assert ok is False


def test_print_summary_sentinel_passes_when_ridge_matches(capsys):
    targets = ["rushing_yards", "rushing_tds"]
    results = [
        _make_result("baseline", 42, 4.21, 4.15, 4.72),
        _make_result("alibi", 42, 4.18, 4.15, 4.72),
    ]
    ok = aaa.print_summary(results, targets, ["baseline", "alibi"])
    out = capsys.readouterr().out
    assert ok is True
    assert "VERDICT" in out
    assert "Δ vs baseline" in out


def test_print_summary_sentinel_fails_when_ridge_differs(capsys):
    """A Ridge-MAE mismatch means the variants saw different data/seed — flag it
    (False) rather than report a bogus flag delta."""
    targets = ["rushing_yards", "rushing_tds"]
    results = [
        _make_result("baseline", 42, 4.21, 4.15, 4.72),
        _make_result("alibi", 42, 4.18, 4.15, 4.99),
    ]
    ok = aaa.print_summary(results, targets, ["baseline", "alibi"])
    out = capsys.readouterr().out
    assert ok is False
    assert "MISMATCH" in out


def test_print_summary_verdict_labels_promising_and_flat(capsys):
    """A variant better than FLAT_NOISE_THRESHOLD gets 'PROMISING'; a tiny delta
    stays 'FLAT'. Uses two seeds so stdev is defined."""
    targets = ["rushing_yards"]
    results = [
        # seed 42
        _make_result("baseline", 42, 4.50, 4.00, 4.72),
        _make_result("alibi", 42, 4.40, 4.00, 4.72),  # Δ = -0.10 (promising)
        _make_result("temp", 42, 4.495, 4.00, 4.72),  # Δ = -0.005 (flat)
        # seed 43
        _make_result("baseline", 43, 4.50, 4.00, 4.72),
        _make_result("alibi", 43, 4.40, 4.00, 4.72),
        _make_result("temp", 43, 4.496, 4.00, 4.72),
    ]
    ok = aaa.print_summary(results, targets, ["baseline", "alibi", "temp"])
    out = capsys.readouterr().out
    assert ok is True
    assert "PROMISING" in out
    assert "FLAT" in out


def test_print_summary_verdict_single_seed_note(capsys):
    """Single-seed run prints the 'Directional only' caveat."""
    targets = ["rushing_yards"]
    results = [
        _make_result("baseline", 42, 4.50, 4.00, 4.72),
        _make_result("alibi", 42, 4.30, 4.00, 4.72),  # Δ = -0.20 (clearly promising)
    ]
    aaa.print_summary(results, targets, ["baseline", "alibi"])
    out = capsys.readouterr().out
    assert "Directional only" in out
    assert "PROMISING" not in out


def test_verdict_counts_finite_pairs_for_each_variant(capsys):
    results = [_make_result("baseline", seed, 4.5, 4.0, 4.72) for seed in (42, 43, 44)]
    results.extend(
        [
            _make_result("alibi", 42, 4.1, 4.0, 4.72),
            _make_result("alibi", 43, 4.1, 4.0, 4.72, attn_rmse=float("nan")),
            _make_result("temp", 42, 4.3, 4.0, 4.72),
            _make_result("temp", 43, 4.3, 4.0, 4.72),
        ]
    )
    aaa.print_summary(results, ["rushing_yards"], ["baseline", "alibi", "temp"])
    verdict = capsys.readouterr().out.split("VERDICT")[-1]
    alibi = next(line for line in verdict.splitlines() if line.strip().startswith("alibi"))
    temp = next(line for line in verdict.splitlines() if line.strip().startswith("temp"))
    assert "n=1" in alibi and "Directional only" in alibi
    assert "n=2" in temp and "PROMISING" in temp
    assert "confirm ['temp']" in verdict


def test_print_summary_errors_are_skipped(capsys):
    """Results with error set are excluded from the table gracefully."""
    targets = ["rushing_yards"]
    results = [
        _make_result("baseline", 42, 4.50, 4.00, 4.72),
        AblationResult(
            position="RB",
            seed=42,
            variant="alibi",
            metrics={},
            timings={},
            metadata={},
            error="RuntimeError: something went wrong",
        ),
    ]
    # Only baseline is present → not enough for a paired delta.
    ok = aaa.print_summary(results, targets, ["baseline", "alibi"])
    # Sentinel sees only 1 value → skips the spread check → remains True.
    assert ok is True


def test_per_target_deltas_pair_successful_seeds_for_each_metric(capsys):
    baseline = _make_result("baseline", 42, 4.5, 4.0, 4.72, {"rushing_yards": 8.0})
    variant = _make_result("alibi", 42, 4.5, 4.0, 4.72, {"rushing_yards": 9.0})
    baseline.metrics["attn_targets_rmse"] = {"rushing_yards": 10.0, "rushing_tds": 1.2}
    variant.metrics["attn_targets_rmse"] = {"rushing_yards": 11.0, "rushing_tds": None}
    second = _make_result("baseline", 43, 4.5, 4.0, 4.72, {"rushing_yards": 12.0})
    partial = _make_result("alibi", 43, 4.5, 4.0, 4.72, {"rushing_yards": 7.0})
    second.metrics["attn_targets_rmse"] = {"rushing_yards": 20.0}
    partial.metrics["attn_targets_rmse"] = {"rushing_tds": 1.3, "rushing_yards": float("nan")}
    results = [
        baseline,
        variant,
        second,
        partial,
        _make_result("baseline", 44, 4.5, 4.0, 4.72, {"rushing_yards": 22.0}),
        AblationResult("RB", 44, "alibi", {}, {}, {}, error="failed"),
    ]
    aaa.print_summary(results, ["rushing_yards", "rushing_tds"], ["baseline", "alibi"])
    output = capsys.readouterr().out
    rmse, mae = output.split("Per-target attention-NN MAE")
    assert "rushing_yards=+1.0000" in rmse  # Only seed 42 has both RMSE values.
    assert "rushing_yards=-2.0000" in mae  # Seeds 42 and 43 have both MAE values.
    assert "rushing_tds=" not in output  # No shared seed.


def test_print_summary_shows_rmse_row(capsys):
    """The RMSE headline row appears when results carry ``attn_fp_rmse`` — a flag
    can be MAE-flat but RMSE-better (the condq case), which only RMSE surfaces."""
    targets = ["rushing_yards"]
    results = [
        _make_result("baseline", 42, 4.50, 4.00, 4.72, attn_rmse=6.00),
        _make_result("condq", 42, 4.50, 4.00, 4.72, attn_rmse=5.90),  # MAE flat, RMSE -0.10
        _make_result("baseline", 43, 4.50, 4.00, 4.72, attn_rmse=6.00),
        _make_result("condq", 43, 4.50, 4.00, 4.72, attn_rmse=5.92),
    ]
    aaa.print_summary(results, targets, ["baseline", "condq"])
    out = capsys.readouterr().out
    assert out.index("FP RMSE") < out.index("FP MAE")
    assert "VERDICT (attention NN FP RMSE, headline)" in out
    assert "PROMISING" in out


def test_print_summary_tolerates_missing_rmse(capsys):
    """Older MAE-only result JSONs (no ``attn_fp_rmse``) must still print — the
    RMSE row is skipped, no KeyError (the optional-key guard in _vals)."""
    targets = ["rushing_yards"]
    mae_only = {
        "attn_fp_mae": 4.5,
        "base_fp_mae": 4.0,
        "ridge_fp_mae": 4.72,
        "attn_targets": {"rushing_yards": 20.2},
    }
    results = [
        AblationResult("RB", 42, "baseline", dict(mae_only), {}, {"run_kind": "experiment"}),
        AblationResult("RB", 42, "condq", dict(mae_only), {}, {"run_kind": "experiment"}),
    ]
    aaa.print_summary(results, targets, ["baseline", "condq"])
    out = capsys.readouterr().out
    assert "FP MAE" in out
    assert "FP RMSE" not in out  # skipped gracefully
    assert "VERDICT (attention NN FP MAE, headline)" in out
