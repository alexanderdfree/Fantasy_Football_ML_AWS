"""Plackett–Burman high-minus-low screen for the eight attention knobs (#720).

Use the full pipeline so stacked Phase A returns test_df (#1172). Every
arm must leave Ridge unchanged. Confirm effects separately because the
two-level design confounds main effects with interactions.

    python -m src.tuning.ab_knob_doe --list
    python -m src.tuning.ab_knob_doe --positions RB --no-stacked-seeds
    python -m src.tuning.launch_ab --spec src.tuning.ab_knob_doe --stacked-seeds
"""

from __future__ import annotations

import math

from src.tuning.ab_harness import Spec, Variant, ab_main
from src.tuning.attn_knob_experiments import (
    ATTN_KNOBS,
    KNOB_NAMES,
    doe_overrides,
    plackett_burman_design,
)
from src.tuning.feature_groups import extract_variant_seed_metric, main_effects

POSITIONS = ["RB"]


def _make_mutator(overrides: dict):
    """Bind one PB row's knob overrides into a cfg mutator (no late-binding)."""

    def _mut(cfg, _ov=overrides):
        cfg.update(_ov)
        return cfg

    return _mut


BASELINE = "baseline"
VARIANTS = [Variant(BASELINE, label="production attention knobs")]
# The contrast here is high minus low. Feature screens use dropped minus kept.
_HIGH_KNOBS: dict[str, frozenset[str]] = {}
for idx, signs in enumerate(plackett_burman_design(len(ATTN_KNOBS)), start=1):
    name = f"pb{idx:02d}"
    overrides = doe_overrides(signs)
    _HIGH_KNOBS[name] = frozenset(k for k, sign in zip(KNOB_NAMES, signs, strict=True) if sign > 0)
    VARIANTS.append(
        Variant(
            name,
            cfg_mutator=_make_mutator(overrides),
            expect_ridge_identical=True,
            label=", ".join(f"{k}={overrides[k]}" for k in KNOB_NAMES),
        )
    )


def knob_main_effects(
    variant_seed_mae: dict[str, dict[int, float]],
) -> dict[str, dict[str, float]]:
    """Mean within-seed difference between high and low attention settings."""
    return main_effects(variant_seed_mae, _HIGH_KNOBS, KNOB_NAMES)


def summary_fn(spec: Spec, results: list[dict], sentinel: list[dict]) -> dict:
    """Only complete, Ridge-identical designs support the high-minus-low estimate."""
    summaries = {}
    for pos in spec.positions:
        values = extract_variant_seed_metric(results, pos, "Attention NN")
        checks = [row for row in sentinel if row["position"] == pos]
        complete = all(
            math.isfinite(values.get(arm, {}).get(seed, math.nan))
            for arm in (BASELINE, *_HIGH_KNOBS)
            for seed in spec.seeds
        )
        ridge_ok = len(checks) == len(spec.seeds) * len(_HIGH_KNOBS) and all(
            row["identical"] for row in checks
        )
        summaries[pos] = {
            "design": "plackett_burman_12",
            "ridge_sentinel_ok": ridge_ok,
            "attention_test_mae": values,
            "effects": knob_main_effects(values) if complete and ridge_ok else {},
            "status": "ok" if complete and ridge_ok else "incomplete design or Ridge drift",
        }
    return summaries


if __name__ == "__main__":
    ab_main(__spec__.name)
