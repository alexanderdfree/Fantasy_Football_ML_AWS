"""Unit tests for the stacked DoE specs (ab_feature_screen + ab_knob_doe).

No training here (that's the GPU-fleet harness run; local training SIGSEGVs on
the macOS libomp triple-load anyway). Coverage is the pure logic these specs
add on top of the shared ``ab_harness`` execution + #720 PB engine:

  * spec resolution + design shape (1 baseline + 12 Plackett-Burman rows; the
    correct ``expect_ridge_identical`` per spec — feature drops MUST move Ridge,
    attention-only knob arms must keep Ridge byte-identical),
  * the cfg mutators against the REAL runtime cfg shape (no ``include_features``
    key — the #1172 null-result bug): the feature drop still removes columns from both model paths; knob arms apply overrides and run the full pipeline,
  * the main-effects estimators recover a single planted effect and leave the
    orthogonal factors at zero (the PB design is balanced 6/6, so the contrast
    is clean).
"""

from __future__ import annotations

import pytest

from src.tuning import ab_feature_screen as F
from src.tuning import ab_harness as H
from src.tuning import ab_knob_doe as K
from src.tuning.attn_knob_experiments import ATTN_KNOBS, KNOB_NAMES, plackett_burman_design
from src.tuning.feature_groups import main_effects

pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# spec resolution + design shape
# --------------------------------------------------------------------------- #
def test_feature_screen_resolves_with_pb_rows():
    spec = H.resolve_spec("src.tuning.ab_feature_screen")
    assert spec.dotted == "src.tuning.ab_feature_screen"
    assert spec.positions == ["RB"]
    assert spec.baseline == "baseline"
    # 1 baseline + 12 PB rows
    assert len(spec.variants) == 1 + len(plackett_burman_design(len(F.SCREENED_FAMILIES)))
    assert spec.variants["baseline"].is_baseline_shape  # identity = keep all families
    for name, v in spec.variants.items():
        if name == "baseline":
            continue
        assert v.cfg_mutator is not None
        # MUST move Ridge — a Δ=0 (drop didn't take) fails loud (#1172 fix).
        assert v.expect_ridge_identical is False


def test_knob_doe_resolves_attention_only_must_keep_ridge():
    spec = H.resolve_spec("src.tuning.ab_knob_doe")
    assert spec.positions == ["RB"]
    assert spec.baseline == "baseline"
    assert len(spec.variants) == 1 + len(plackett_burman_design(len(ATTN_KNOBS)))
    # baseline is the identity (production knobs, full pipeline); the PB arms
    # apply knob overrides and are attention-only → Ridge must stay identical.
    assert spec.variants["baseline"].is_baseline_shape
    for name, v in spec.variants.items():
        if name == "baseline":
            continue
        assert v.cfg_mutator is not None
        assert v.expect_ridge_identical is True


# --------------------------------------------------------------------------- #
# feature-family drop mutator
# --------------------------------------------------------------------------- #
def _runtime_like_cfg() -> dict:
    """A cfg shaped like the REAL runtime pipeline cfg: NO ``include_features``
    key (build_pipeline_config flattens it into get_feature_columns_fn), just the
    two feature paths populated with real RB columns. This is the shape the #1172
    bug silently no-opped on."""
    from src.rb.config import POSITION_CONFIG

    inc = POSITION_CONFIG.include_features
    flat = [c for fam in inc for c in inc[fam]]
    static = [
        c
        for fam in ("prior_season", "matchup", "contextual", "weather_vegas")
        for c in inc.get(fam, [])
    ]
    return {
        "get_feature_columns_fn": (lambda f=list(flat): list(f)),
        "attn_static_features": list(static),
    }


@pytest.mark.parametrize("variant", F.VARIANTS[1:], ids=lambda variant: variant.name)
def test_core_screen_applies_exact_pb_row_to_both_paths_and_keeps_production_pca(variant):
    """Exercise the runtime shape without include_features, including #1172."""
    from src.rb.config import POSITION_CONFIG

    cfg = _runtime_like_cfg()
    cfg["ridge_pca_components"] = 30
    flat = cfg["get_feature_columns_fn"]()
    static = cfg["attn_static_features"]
    design = plackett_burman_design(len(F.SCREENED_FAMILIES))
    signs = design[int(variant.name[2:]) - 1]
    dropped = {
        column
        for family, sign in zip(F.SCREENED_FAMILIES, signs, strict=True)
        if sign < 0
        for column in POSITION_CONFIG.include_features.get(family, ())
    }
    assert dropped
    updated = variant.cfg_mutator(cfg)
    assert updated["get_feature_columns_fn"]() == [
        column for column in flat if column not in dropped
    ]
    assert updated["attn_static_features"] == [column for column in static if column not in dropped]
    assert updated["ridge_pca_components"] == 30


# --------------------------------------------------------------------------- #
# knob override mutator
# --------------------------------------------------------------------------- #
def test_knob_baseline_is_identity():
    """Baseline = production knobs + FULL pipeline (no model-disabling), so the
    stacked Phase-A reaches the test_df return (#1172 fix)."""
    baseline = K.VARIANTS[0]
    assert baseline.name == "baseline"
    assert baseline.cfg_mutator is None  # identity
    assert baseline.is_baseline_shape


def test_knob_pb_arm_applies_overrides_without_disabling_models():
    pb01 = K.VARIANTS[1]
    assert pb01.name == "pb01"
    cfg = pb01.cfg_mutator({})
    # every screened knob is set to one of its two bounds
    for knob in ATTN_KNOBS:
        assert cfg[knob.name] in (knob.low, knob.high)
    # the #1172 fix: PB arms must NOT disable the non-attn models (that dropped
    # the stacked Phase-A into the early-return path that omits test_df).
    assert "train_lightgbm" not in cfg
    assert "train_base_nn" not in cfg


# --------------------------------------------------------------------------- #
# main-effects estimators recover a planted effect on the orthogonal design
# --------------------------------------------------------------------------- #
def test_feature_main_effects_recovers_single_planted_effect():
    design = plackett_burman_design(len(F.SCREENED_FAMILIES))
    target = "rolling"
    # synthetic: dropping `target` adds +0.1 MAE; all else flat. Same drop logic
    # the estimator reconstructs internally, evaluated on two identical seeds.
    variant_seed_mae: dict[str, dict[int, float]] = {}
    for idx, signs in enumerate(design, start=1):
        drop = {fam for fam, s in zip(F.SCREENED_FAMILIES, signs, strict=True) if s < 0}
        mae = 1.0 + (0.1 if target in drop else 0.0)
        variant_seed_mae[f"pb{idx:02d}"] = {42: mae, 43: mae}

    effects = main_effects(variant_seed_mae, F.ROW_DROPS, F.SCREENED_FAMILIES)
    assert effects[target]["mean_effect"] == pytest.approx(0.1)
    assert effects[target]["std_effect"] == pytest.approx(0.0)  # identical seeds
    # the orthogonal PB columns leave every other family's contrast at zero
    for fam in F.SCREENED_FAMILIES:
        if fam != target:
            assert effects[fam]["mean_effect"] == pytest.approx(0.0, abs=1e-9)


def test_knob_main_effects_recovers_single_planted_effect():
    design = plackett_burman_design(len(ATTN_KNOBS))
    target = "attn_lr"
    target_idx = KNOB_NAMES.index(target)
    variant_seed_mae: dict[str, dict[int, float]] = {}
    for idx, signs in enumerate(design, start=1):
        # plant the effect on the HIGH bound of the target knob
        mae = 1.0 + (0.1 if signs[target_idx] > 0 else 0.0)
        variant_seed_mae[f"pb{idx:02d}"] = {42: mae, 43: mae}

    effects = K.knob_main_effects(variant_seed_mae)
    assert effects[target]["mean_effect"] == pytest.approx(0.1)
    for name in KNOB_NAMES:
        if name != target:
            assert effects[name]["mean_effect"] == pytest.approx(0.0, abs=1e-9)


def test_knob_cli_prints_and_persists_effects_only_for_complete_designs(monkeypatch, capsys):
    saved = {}
    rows = [
        {
            "position": "RB",
            "variant": name,
            "seed": 42,
            "ok": True,
            "ridge_mae": 3.0,
            "metrics": {"Attention NN": {"mae": 2.0 + ("attn_lr" in high)}},
        }
        for name, high in {"baseline": set(), **K._HIGH_KNOBS}.items()
    ]
    spec = H.resolve_spec(K, seeds=[42])
    monkeypatch.setattr(H, "run_sequential", lambda *args: rows)
    monkeypatch.setattr(
        "src.tuning.history.append_tuning_run", lambda kind, data: saved.update(data)
    )
    H.ab_main("src.tuning.ab_knob_doe", ["--no-stacked-seeds", "--sequential", "--seeds", "42"])
    assert "mean_effect" in capsys.readouterr().out
    assert saved["RB"]["execution_regime"] == "eager"
    assert "attn_patience" in saved["RB"]["effects"]
    assert saved["RB"]["ridge_sentinel_ok"] is True
    assert saved["RB"]["effects"]["attn_lr"]["mean_effect"] == pytest.approx(1.0)
    assert not H.aggregate(spec, rows[:-1])["diagnostics"]["RB"]["effects"]
    stacked = [dict(row, stacked=True, fixed_epochs=30) for row in rows]
    report = H.aggregate(spec, stacked)["diagnostics"]["RB"]
    assert report["execution_regime"] == "stacked"
    assert report["fixed_epochs"] == 30
    assert report["unmeasured"] == ["attn_patience"]
    assert set(report["effects"]) == set(KNOB_NAMES) - {"attn_patience"}
    assert not H.aggregate(spec, [rows[0], *stacked[1:]])["diagnostics"]["RB"]["effects"]
    rows[-1]["ridge_mae"] += 1
    assert not H.aggregate(spec, rows)["diagnostics"]["RB"]["effects"]
    example = H.resolve_spec("src.tuning.ab_example")
    assert "diagnostics" not in H.aggregate(example, [])


@pytest.mark.parametrize("position,extra", [("TE", "rushing_tds"), ("RB", "passing_tds")])
def test_knob_mae_uses_available_projected_components_and_live_member_totals(position, extra):
    import pandas as pd

    from src.shared.comparison_scoring import scoring_components
    from src.shared.comparison_truth import attach_comparison_actuals

    frame = pd.DataFrame(0.0, index=range(4), columns=scoring_components(position))
    frame[extra] = [1, 0, 0, 0]
    frame["fantasy_points"] = [6, 0, 0, 0]
    frame["receiving_yards"] = [0, 0, float("nan"), 0]
    frame["pred_ridge_total"] = frame["pred_attn_nn_total"] = [0, 0, 9, 0]
    result = {"test_df": frame, "attn_nn_metrics": {"total": {"mae": 99.0}}}
    score = K.metric_fn(result, position)["Attention NN"]
    assert score["mae"] == 0 and score["n"] == 3

    # A missing observation filled for training must remain unavailable for scoring.
    frame["receiving_yards"] = 0.0
    attach_comparison_actuals(frame, position, pd.Series([True, True, False, True]))
    # Stacked mode replaces the attention total only. Ignore Phase A's stale metrics.
    frame["pred_attn_nn_total"] = [0, 3, 9, float("nan")]
    score = K.metric_fn(result, position)["Attention NN"]
    assert score["mae"] == pytest.approx(1.5) and score["n"] == 2
    assert frame["fantasy_points"].iloc[0] == 6


@pytest.mark.parametrize(
    "failed,options,expected",
    [
        (True, [], 1),
        (True, ["--only", "pb01"], 1),
        (False, [], 1),
        (False, ["--no-history"], 1),
        (False, ["--only", "pb01"], 0),
    ],
)
def test_knob_cli_does_not_publish_failed_or_partial_designs(
    monkeypatch, failed, options, expected
):
    result = {
        "failed": [{"error": "worker stopped"}] if failed else [],
        "diagnostics": {"RB": {"status": "incomplete design or Ridge drift", "effects": {}}},
    }
    monkeypatch.setattr(H, "run_ab", lambda *a, **kw: result)
    monkeypatch.setattr(
        "src.tuning.history.append_tuning_run",
        lambda *args: pytest.fail("an incomplete design was persisted"),
    )
    assert H.ab_main("src.tuning.ab_knob_doe", options) == expected
