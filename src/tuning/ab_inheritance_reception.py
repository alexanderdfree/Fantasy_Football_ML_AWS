"""Isolate the corrected zero-truncated NB reception expectation (from #1575).

Two arms on production configurations through the shared isolated A/B harness.
``legacy`` reports ``sigmoid(gate) * mu`` (the pre-correction law);
``expectation_only`` reports ``sigmoid(gate) * E[Y | Y > 0]`` via
``nn_correct_ztnb_mean=True``. Only RB/WR/TE carry a ``hurdle_negbin``
reception head and support this experiment. The full 2x2 grid
(inheritance magnitude scaling x expectation, plus ``both``) lives in #1575's
version of this module; the magnitude arms set component 1's
``nn_magnitude_features``, which this branch does not carry.

Both arms use the same development season (``FF_DEVELOPMENT_SEASON``) and
shared projected components. A missing or incomplete weekly reference is
reported separately and never scored as a complete slate. Saved models/scalers
are reconstructed through the serving primitives in every eager cell, so an
apparently good training result cannot hide inference drift. Use ``--fresh``
when collecting fresh training evidence instead of replaying exact fits.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.shared.comparison_scoring import comparison_actuals
from src.shared.evaluation_cohorts import load_reference, reference_selection, regular_season_rows
from src.shared.registry import get_config, get_inference_spec
from src.training.context import RunContext, current_context
from src.tuning.ab_harness import Variant, ab_main, default_metric_fn, run_ab
from src.tuning.development import development_split, general_frames

POSITIONS = ["RB", "WR", "TE"]
SUPPORTED_POSITIONS = tuple(POSITIONS)
SEEDS = [42, 123, 7]
BASELINE = "legacy"
SUPPORTS_STACKED = False  # The observer requires per-head saved attention artifacts.
_ARM = "unset"


def _recipe(config, arm, expectation):
    global _ARM
    if "receptions" not in (config.get("gated_targets") or ()):
        raise ValueError("The reception experiment requires a gated RB, WR or TE reception head")
    _ARM = arm
    config["nn_correct_ztnb_mean"] = expectation
    return config


def legacy(config):
    return _recipe(config, "legacy", False)


def expectation_only(config):
    return _recipe(config, "expectation_only", True)


VARIANTS = [
    Variant("legacy", cfg_mutator=legacy),
    Variant("expectation_only", cfg_mutator=expectation_only, expect_ridge_identical=True),
]


def _metrics(frame, col):
    error = frame[col].to_numpy(dtype=float) - frame.fantasy_points.to_numpy(dtype=float)
    return {
        "n": len(frame),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "bias": float(error.mean()),
    }


def _check_mean_versions(state_dict, config, arm):
    """Require the requested law on each saved gate, including unchanged TDs."""
    from src.shared.position_config import effective_head_losses

    if arm not in {"legacy", "expectation_only"}:
        raise AssertionError(f"Unknown expectation arm: {arm}")
    losses = effective_head_losses(config)
    expected = {
        f"heads.{target}._ztnb_mean_version": int(
            arm == "expectation_only" and losses.get(target) == "hurdle_negbin"
        )
        for target in config.get("gated_targets") or ()
    }
    versions = {
        key: value.item() for key, value in state_dict.items() if key.endswith("_ztnb_mean_version")
    }
    if not expected or versions != expected:
        raise AssertionError(f"{arm}: gated-head expectation versions {versions} != {expected}")
    return versions


def metric_fn(result, position):
    # The Batch launcher resolves spec metadata without the training image.
    import torch

    from src.analysis.artifact_eval import build_test_df_from_artifacts
    from src.shared.artifact_integrity import unwrap_state_dict
    from src.shared.pipeline import _nn_device

    context = current_context() or RunContext.defaults()
    split = development_split()
    frame = regular_season_rows(result["test_df"]).copy()
    if set(frame["season"]) != {split["season"]}:
        raise ValueError(f"Reception comparison must use the declared development split {split}")
    frame["fantasy_points"] = comparison_actuals(frame, position)
    if frame.fantasy_points.isna().any():
        raise ValueError("Shared actual components unavailable")
    out = default_metric_fn({**result, "test_df": frame}, position)
    top, reference = reference_selection(
        position, frame, load_reference(cache_dir=context.raw_root), 24
    )
    # Batch aggregates numeric fields. Keep unavailability explicit without
    # inventing an error of zero or using a different player pool.
    out["weekly_reference_top24"] = {
        status: int(reference["status"] == status)
        for status in ("available", "partial", "unavailable")
    }
    subsets = {"inheritors": frame.inherited_opportunity.gt(0)}
    if reference["status"] == "available":
        subsets["pregame24"] = top
    for name, mask in subsets.items():
        sub = frame[mask]
        for model in ("ridge", "nn", "attn_nn", "lgbm"):
            col = f"pred_{model}_total"
            if col not in frame or not np.isfinite(frame[col]).all():
                raise ValueError(f"Missing/nonfinite {model} predictions")
            if sub.empty:
                raise ValueError(f"No rows in required {name} cohort")
            out[f"{model}_{name}"] = _metrics(sub, col)

    # Knob-changed sentinel: the Ridge sentinel is blind to an NN-only no-op, so
    # the saved attention checkpoint must carry this arm's expectation version
    # on every gated NB head (0 = legacy law, 1 = corrected ZTNB mean).
    model_dir = context.output_dir(position) / "models"
    checkpoint = torch.load(
        model_dir / get_inference_spec(position)["attn_nn_file"],
        map_location="cpu",
        weights_only=True,
    )
    state_dict, _ = unwrap_state_dict(checkpoint)
    config = getattr(result, "recipe", None) or get_config(position)
    versions = _check_mean_versions(state_dict, config, _ARM)
    out["ztnb_mean_versions"] = versions

    # Reconstruct the just-saved artifacts with the same loaders/factories
    # used by serving; saved legacy modes must override current new defaults.
    # Replay the same chronological fold as ab_harness without opening
    # validation or test parquets reserved for retrospective confirmation.
    splits = general_frames(origin=split["season"])
    # A prediction-cache hit would skip loading the cell's saved model entirely.
    device = (result.get("execution") or {}).get("device")
    restored = build_test_df_from_artifacts(
        position,
        *splits,
        model_dir=str(model_dir),
        fresh=True,
        device=torch.device(device) if device else _nn_device(),
    )
    keys = ["player_id", "season", "week"]
    restored = restored.set_index(keys).loc[pd.MultiIndex.from_frame(frame[keys])]
    out["inference_parity"] = {}
    for model in ("ridge", "nn", "attn_nn", "lgbm"):
        for col in (c for c in frame if c.startswith(f"pred_{model}_")):
            np.testing.assert_allclose(restored[col], frame[col], atol=2e-5, rtol=1e-6)
        col = f"pred_{model}_total"
        out["inference_parity"][model] = float(
            np.abs(restored[col].to_numpy() - frame[col].to_numpy()).max()
        )

    if folder := os.environ.get("FF_FIX_AB_OUTPUT"):
        destination = Path(folder)
        destination.mkdir(parents=True, exist_ok=True)
        # Replayed fits skip training and leave the process RNG seed untouched.
        stem = f"{position}_{_ARM}_{context.seed}_{split['season']}"
        frame.to_parquet(destination / f"{stem}.parquet", index=False)
        (destination / f"{stem}.json").write_text(
            json.dumps(
                {
                    "position": position,
                    "arm": _ARM,
                    "seed": context.seed,
                    "evaluation_split": split,
                    "reuse": result.get("reuse", {}),
                    "cohorts": result.get("cohorts", {}),
                    "metrics": out,
                    "reference": reference,
                },
                indent=2,
            )
        )
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--list" in argv:
        return ab_main(__spec__.name, argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--positions", nargs="+", type=str.upper, choices=SUPPORTED_POSITIONS, default=POSITIONS
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--fresh", action="store_true", help="Bypass exact fit reuse")
    parser.add_argument("-j", "--jobs", type=int)
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)
    if args.device:
        os.environ["FF_DEVICE"] = args.device
    aggregate = run_ab(
        __spec__.name,
        positions=args.positions,
        seeds=args.seeds,
        only=args.only,
        jobs=args.jobs,
        sequential=args.sequential,
        fresh=args.fresh,
        stacked_seeds=False,
    )
    if folder := os.environ.get("FF_FIX_AB_OUTPUT"):
        Path(folder).mkdir(parents=True, exist_ok=True)
        split = development_split()
        (Path(folder) / f"aggregate_{split['season']}.json").write_text(
            json.dumps({**aggregate, "evaluation_split": split}, indent=2)
        )
    return int(bool(aggregate["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
