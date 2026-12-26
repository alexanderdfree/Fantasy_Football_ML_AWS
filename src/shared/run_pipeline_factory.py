"""Command-line dispatch and smoke-test configuration for all six positions."""

from __future__ import annotations

import argparse
import importlib
import os
from typing import Any

from src.shared.position import Position
from src.training.context import runner_context

_TINY_OVERRIDES: dict[str, Any] = {
    "nn_backbone_layers": [8, 8],
    "nn_head_hidden": 4,
    "nn_dropout": 0.0,
    "nn_head_hidden_overrides": None,
    "nn_lr": 1e-3,
    "nn_weight_decay": 0.0,
    "nn_epochs": 1,
    "nn_batch_size": 64,
    "nn_patience": 1,
    "nn_log_every": 100,
    "scheduler_type": "cosine_warm_restarts",
    "cosine_t0": 1,
    "cosine_t_mult": 2,
    "cosine_eta_min": 1e-5,
    "ridge_cv_folds": 2,
    "ridge_refine_points": 0,
    "ridge_pca_components": None,
    "train_attention_nn": False,
    "train_lightgbm": False,
}


def build_tiny_config(position: str) -> dict:
    """Use the production recipe, then common and per-position smoke settings."""
    from src.shared.position_pipeline import build_pipeline_config

    position = position.upper()
    if position not in Position.values():
        raise ValueError(f"Unknown position {position!r}")

    config_mod = importlib.import_module(f"src.{position.lower()}.config")
    cfg = build_pipeline_config(position, config_mod.POSITION_CONFIG)
    cfg.update(_TINY_OVERRIDES)

    cfg["ridge_alpha_grids"] = {target: [1.0, 10.0] for target in cfg["targets"]}
    cfg.update(config_mod.CONFIG_TINY)
    return cfg


@runner_context
def run(position, train_df=None, val_df=None, test_df=None, seed=42, config=None, *, context=None):
    from src.shared.pipeline import run_pipeline
    from src.shared.registry import get_config

    return run_pipeline(
        position, config or get_config(position), train_df, val_df, test_df, seed, context=context
    )


@runner_context
def run_cv(position, full_df=None, test_df=None, seed=42, config=None, *, context=None):
    from src.shared.pipeline import run_cv_pipeline
    from src.shared.registry import get_config

    return run_cv_pipeline(
        position, config or get_config(position), full_df, test_df, seed, context=context
    )


@runner_context
def run_native(position, seed=42, config=None, *, context=None, cross_validation=False):
    """K and DST own their inputs and expose seed as the first positional argument."""
    from src.shared.pipeline import run_cv_pipeline, run_pipeline
    from src.shared.position_data import provide_native_dataset
    from src.shared.registry import get_config

    cfg = get_config(position) if config is None else config
    frames, cfg = provide_native_dataset(position, cfg, cross_validation=cross_validation)
    pipeline = run_cv_pipeline if cross_validation else run_pipeline
    return pipeline(position, cfg, *frames, seed, context=context)


def cli_main(position, run, run_cv):
    """All positions support holdout and expanding-window cross-validation."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", action="store_true", help="Use expanding-window CV")
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Use shrunk smoke-test config",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default=None,
        help="Override FF_DEVICE for this run. Auto selects CUDA or CPU. MPS is opt-in.",
    )
    args = parser.parse_args()
    if args.device is not None:
        os.environ["FF_DEVICE"] = args.device
    config = build_tiny_config(position) if args.tiny else None
    runner = run_cv if args.cv else run
    runner(config=config)
