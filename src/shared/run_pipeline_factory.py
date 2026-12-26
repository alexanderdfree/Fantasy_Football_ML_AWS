"""Command-line dispatch and smoke-test configuration for all six positions."""

from __future__ import annotations

import argparse
import importlib
import os
from collections.abc import Callable
from typing import Any

from src.shared.position import Position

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


def cli_main(
    *,
    position_name: str,
    default_config: dict,
    run_fn: Callable[..., Any],
    run_cv_fn: Callable[..., Any],
) -> None:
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
    config = build_tiny_config(position_name) if args.tiny else default_config
    if args.cv:
        run_cv_fn(config=config)
    else:
        run_fn(config=config)
