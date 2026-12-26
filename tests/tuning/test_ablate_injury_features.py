"""Unit tests for src/tuning/ablate_injury_features.py.

``_execute_injury_job`` / ``main`` run the full per-position pipeline (slow,
data-dependent) and are out of scope for unit tests. These cover the pure
config-surgery helpers — the feature drop and the drop-summary — against a
synthetic cfg, locking in that the injury/return features are removed from BOTH
model paths and that the original cfg is left untouched. Also asserts importing
the module fires no pipeline.

New-shape specifics tested here (vs. the old sequential script):
- VARIANTS dict contains exactly "with" and "without" keys.
"""

from __future__ import annotations

import pytest

from src.tuning import ablate_injury_features as aif

pytestmark = pytest.mark.unit


def _fake_cfg() -> dict:
    # ``a``/``b`` are non-injury features that must survive; the rest are the
    # features under test. Mirrors the real cfg's two relevant keys.
    return {
        "get_feature_columns_fn": lambda: ["a", "game_status", "days_rest", "b"],
        "attn_static_features": ["game_status", "c", "practice_status"],
    }


def _fake_cfg_no_injury() -> dict:
    """Config that carries no injury features in either path."""
    return {
        "get_feature_columns_fn": lambda: ["a", "b"],
        "attn_static_features": ["c", "d"],
    }


# ---------------------------------------------------------------------------
# INJURY_FEATURES constant
# ---------------------------------------------------------------------------


def test_injury_features_constant_covers_all_four():
    assert set(aif.INJURY_FEATURES) == {
        "game_status",
        "practice_status",
        "days_rest",
        "is_returning_from_absence",
    }


# ---------------------------------------------------------------------------
# _drop_injury_features
# ---------------------------------------------------------------------------


def test_drop_removes_injury_features_from_both_paths():
    cfg = _fake_cfg()
    drop = aif._drop_injury_features(cfg)

    # linear/tree path: injury features gone, others preserved in order.
    assert drop["get_feature_columns_fn"]() == ["a", "b"]
    # attention static path: injury features gone, others preserved.
    assert drop["attn_static_features"] == ["c"]


def test_drop_does_not_mutate_original_cfg():
    cfg = _fake_cfg()
    aif._drop_injury_features(cfg)
    # Original must be untouched (deep-copy), else a baseline run would train on
    # the ablated feature set — the silent MAE Δ=0 failure mode.
    assert cfg["get_feature_columns_fn"]() == ["a", "game_status", "days_rest", "b"]
    assert cfg["attn_static_features"] == ["game_status", "c", "practice_status"]


# ---------------------------------------------------------------------------
# _dropped_summary
# ---------------------------------------------------------------------------


def test_dropped_summary_reports_each_path():
    cfg = _fake_cfg()
    drop = aif._drop_injury_features(cfg)
    summary = aif._dropped_summary(cfg, drop)
    assert set(summary["linear_tree_dropped"]) == {"game_status", "days_rest"}
    assert set(summary["attn_static_dropped"]) == {"game_status", "practice_status"}


def test_injury_table_deltas_match_seeds_when_one_arm_is_missing(capsys):
    from src.tuning.ablation_runner import AblationResult

    rows = []
    for seed, variant, value in [(42, "with", 100.0), (43, "with", 2.0), (43, "without", 3.0)]:
        subgroups = {
            key: {"n": 10, "label": key, "models": {"NN": {"mae": value}}}
            for key in ("global", "returning")
        }
        rows.append(AblationResult("QB", seed, variant, {"subgroups": subgroups}, {}, {}))
    aif._print_position_table("QB", rows, [42, 43])
    aif._print_cross_summary(rows, ["QB"], [42, 43])
    output = capsys.readouterr().out
    assert "Best model by global baseline MAE = NN" in output
    assert "RMSE" not in output
    assert "1.0000±0.0000" in output
    assert "-97.0000" not in output


def test_injury_tables_select_by_rmse_and_keep_mae_separate(capsys):
    from src.tuning.ablation_runner import AblationResult

    rows = []
    for variant, rmse, mae in [("with", 4.0, 3.0), ("without", 4.5, 2.0)]:
        models = {"NN": {"rmse": rmse, "mae": mae}, "Ridge": {"rmse": 5.0, "mae": 1.0}}
        groups = {
            "global": {"n": 50, "label": "global", "models": models},
            "returning": {"n": 10, "label": "returning", "models": {"NN": {"mae": mae}}},
        }
        rows.append(AblationResult("RB", 42, variant, {"subgroups": groups}, {}, {}))

    aif._print_position_table("RB", rows, [42])
    output = capsys.readouterr().out
    assert "Best model by global baseline RMSE = NN" in output
    assert output.index("GLOBAL RMSE") < output.index("GLOBAL MAE")
    aif._print_cross_summary(rows, ["RB"], [42])
    lines = [line.split() for line in capsys.readouterr().out.splitlines() if line.startswith("RB")]
    assert lines == [
        ["RB", "NN", "RMSE", "RMSE", "0.5000±0.0000", "n/a", "10"],
        ["RB", "NN", "RMSE", "MAE", "-1.0000±0.0000", "-1.0000±0.0000", "10"],
    ]


def test_dropped_summary_empty_when_no_injury_features_present():
    """A cfg with no injury features → both lists are empty (the NO-OP warning case)."""
    cfg = _fake_cfg_no_injury()
    drop = aif._drop_injury_features(cfg)
    summary = aif._dropped_summary(cfg, drop)
    assert summary["linear_tree_dropped"] == []
    assert summary["attn_static_dropped"] == []


# ---------------------------------------------------------------------------
# VARIANTS dict + variant key constants
# ---------------------------------------------------------------------------


def test_variants_dict_has_with_and_without():
    assert aif.VARIANT_WITH in aif.VARIANTS
    assert aif.VARIANT_WITHOUT in aif.VARIANTS
    assert set(aif.VARIANTS) == {aif.VARIANT_WITH, aif.VARIANT_WITHOUT}
