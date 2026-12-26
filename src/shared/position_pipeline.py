"""Translate each position's explicit model settings into a runtime pipeline config."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from functools import partial
from typing import Any

from src.config import MIN_GAMES_PER_SEASON
from src.shared.aggregate_targets import aggregate_fn_for
from src.shared.position import Position
from src.shared.position_config import PositionConfig, position_targets, selection_metric_for

# Required cfg keys that ``run_pipeline`` accesses unconditionally via
# ``cfg["..."]`` — missing these crashes deep inside the pipeline.
REQUIRED_PIPELINE_CFG_KEYS: frozenset[str] = frozenset(
    {
        # Targets + callables
        "targets",
        "specific_features",
        "filter_fn",
        "compute_targets_fn",
        "add_features_fn",
        "fill_nans_fn",
        "get_feature_columns_fn",
        # Ridge
        "ridge_alpha_grids",
        # Per-head loss family
        "loss_weights",
        "huber_deltas",
        # Neural net
        "nn_backbone_layers",
        "nn_head_hidden",
        "nn_dropout",
        "nn_lr",
        "nn_weight_decay",
        "nn_epochs",
        "nn_batch_size",
        "nn_patience",
        # Scheduler — the type field is always read; the variant-specific
        # fields (cosine_t0 / onecycle_max_lr / etc.) are only required if
        # the chosen scheduler_type uses them, so they stay optional below.
        "scheduler_type",
    }
)


class PipelineConfigError(ValueError):
    """Raised by :func:`validate_pipeline_config` when required keys are missing."""


def validate_pipeline_config(cfg: dict[str, Any], *, context: str = "") -> None:
    """Reject incomplete configs before loading data or fitting a model."""
    missing = sorted(REQUIRED_PIPELINE_CFG_KEYS - cfg.keys())
    if missing:
        context_str = f" for {context}" if context else ""
        raise PipelineConfigError(
            f"Pipeline config{context_str} missing required keys: {missing}. "
            f"build_pipeline_config(pos, POSITION_CONFIG) is the canonical "
            f"constructor; if you've built the dict by hand, mirror the "
            f"REQUIRED_PIPELINE_CFG_KEYS set in src/shared/position_pipeline.py."
        )
    # K and DST: aggregate_fn must be a callable, not None / missing.
    if context in ("K", "DST") and cfg.get("aggregate_fn") is None:
        raise PipelineConfigError(
            f"Pipeline config for {context} requires a non-None 'aggregate_fn' "
            f"(K uses a sign-vectored sum; DST uses tier-mapped PA/YA bonuses). "
            f"The fallback ``sum(preds[t] for t in targets)`` would silently "
            f"miscompute fantasy-point totals. Use "
            f"``aggregate_fn_for('{context}')`` from src.shared.aggregate_targets."
        )


def build_position_callables(pos: str) -> dict[str, Callable]:
    """Resolve a position's data/features/targets callables by convention."""
    pos_lower = pos.lower()
    features_mod = importlib.import_module(f"src.{pos_lower}.features")
    if pos in (Position.K, Position.DST):
        filter_fn = importlib.import_module(f"src.{pos_lower}.data").filter_to_position
        targets_fn = importlib.import_module(f"src.{pos_lower}.targets").compute_targets
    else:
        from src.shared.position_data import compute_offense_targets, filter_to_position

        filter_fn = partial(filter_to_position, pos_code=pos)
        targets_fn = partial(compute_offense_targets, position=pos)
    return {
        "filter_fn": filter_fn,
        "compute_targets_fn": targets_fn,
        "add_features_fn": features_mod.add_specific_features,
        "fill_nans_fn": features_mod.fill_nans,
        "get_feature_columns_fn": features_mod.get_feature_columns,
    }


# These fields pass through unchanged for every position. Keep the allowlist
# explicit so adding metadata to PositionConfig cannot change a training recipe.
_COMMON_FIELDS = (
    "targets",
    "ridge_alpha_grids",
    "ridge_selection_metric",
    "loss_weights",
    "huber_deltas",
    "head_losses",
    "scheduler_type",
    "nn_backbone_layers",
    "nn_head_hidden",
    "nn_dropout",
    "nn_head_hidden_overrides",
    "nn_non_negative_targets",
    "nn_lr",
    "nn_weight_decay",
    "nn_epochs",
    "nn_batch_size",
    "nn_patience",
    "nn_selection_metric",
    "nn_use_amp",
    "nn_bounded_flag_range",
    "nn_correct_ztnb_mean",
    "train_attention_nn",
    "attn_d_model",
    "attn_n_heads",
    "attn_encoder_hidden_dim",
    "attn_positional_encoding",
    "attn_dropout",
    "attn_static_features",
    "attn_condition_queries_on_static",
    "attn_lr",
    "attn_weight_decay",
    "attn_batch_size",
    "attn_patience",
    "attn_project_kv",
    "attn_gated_fusion",
    "train_lightgbm",
    "lgbm_n_estimators",
    "lgbm_learning_rate",
    "lgbm_num_leaves",
    "lgbm_subsample",
    "lgbm_colsample_bytree",
    "lgbm_reg_lambda",
    "lgbm_reg_alpha",
    "lgbm_min_child_samples",
    "lgbm_min_split_gain",
    "lgbm_objective",
    "lgbm_selection_metric",
    "train_tabpfn",
    "tabpfn_n_estimators",
    "tabpfn_pca_components",
    "tabpfn_ignore_pretraining_limits",
    "tabpfn_softmax_temperature",
    "tabpfn_auto_scale_n_estimators",
    "tabpfn_inference_config",
)

# Absent means inherit the pipeline or scheduler default. Passing None to
# dict.get would suppress that default.
_OPTIONAL_FIELDS = (
    "attn_max_seq_len",
    "attn_cosine_eta_min",
    "attn_onecycle_max_lr",
    "attn_scheduler_type",
    "attn_cosine_t0",
    "attn_cosine_t_mult",
    "attn_onecycle_pct_start",
    "ridge_pca_components",
    "ridge_cv_folds",
    "ridge_refine_points",
    "cv_split_column",
)


def resolve_selection_metrics(cfg: dict[str, Any], pos: str) -> None:
    """Bind selection to the final position and heads, including runtime overrides."""
    for family in ("ridge", "nn", "lgbm"):
        key = f"{family}_selection_metric"
        try:
            cfg[key] = selection_metric_for(family, cfg["targets"], cfg.get(key), position=pos)
        except ValueError as exc:
            raise PipelineConfigError(str(exc)) from exc


def build_pipeline_config(
    pos: str, position_config: PositionConfig, **overrides: Any
) -> dict[str, Any]:
    """Resolve training and scoring inputs, then apply caller overrides."""
    pc = position_config
    cfg = {key: getattr(pc, key) for key in _COMMON_FIELDS}
    for key in _OPTIONAL_FIELDS:
        value = getattr(pc, key)
        if value is not None:
            cfg[key] = value
    cfg.update(build_position_callables(pos))
    cfg["aggregate_fn"] = aggregate_fn_for(pos, targets=overrides.get("targets", pc.targets))
    cfg["min_games_per_season"] = (
        MIN_GAMES_PER_SEASON if pc.min_games_per_season is None else pc.min_games_per_season
    )
    # K includes the contextual weather columns in its training-mean fill.
    cfg["specific_features"] = pc.all_features if pos == Position.K else pc.specific_features

    if pc.cosine_t0 is not None:
        cfg.update(
            cosine_t0=pc.cosine_t0, cosine_t_mult=pc.cosine_t_mult, cosine_eta_min=pc.cosine_eta_min
        )
    if pc.onecycle_max_lr is not None:
        cfg.update(onecycle_max_lr=pc.onecycle_max_lr, onecycle_pct_start=pc.onecycle_pct_start)
    if pc.attn_history_stats:
        cfg["attn_history_stats"] = pc.attn_history_stats
    if pc.gated_targets:
        cfg["gated_targets"] = pc.gated_targets
    if pc.opp_attn_history_stats:
        cfg.update(
            opp_attn_history_stats=pc.opp_attn_history_stats,
            opp_attn_max_seq_len=pc.opp_attn_max_seq_len,
        )
        if pc.opp_attn_kind != "defense":
            cfg["opp_attn_kind"] = pc.opp_attn_kind

    if pos == Position.K:
        cfg.update(
            attn_history_structure="nested",
            attn_static_from_df=True,
            attn_kick_dim=pc.attn_kick_dim,
            attn_max_games=pc.attn_max_games,
            attn_max_kicks_per_game=pc.attn_max_kicks_per_game,
        )
    else:
        cfg.update(attn_gated=pc.attn_gated, attn_no_history_embedding=pc.attn_no_history_embedding)
    if pos not in (Position.K, Position.DST):
        cfg.update(attn_gate_hidden=pc.attn_gate_hidden, attn_gate_weight=pc.attn_gate_weight)
    if pos != Position.QB:
        cfg["lgbm_max_depth"] = pc.lgbm_max_depth
    if pos == Position.DST or pc.poisson_targets:
        cfg["poisson_targets"] = pc.poisson_targets
    if pos == Position.RB:
        cfg["two_stage_targets"] = pc.two_stage_targets if pc.td_model_type == "two_stage" else {}
        cfg["classification_targets"] = {
            "ordinal": pc.ordinal_targets,
            "gated_ordinal": pc.gated_ordinal_targets,
        }.get(pc.td_model_type, {})

    # Subsetting production heads also subsets the inherited per-head
    # settings. Apply explicit replacements afterwards, so resolve_recipe
    # can still reject unknown targets in caller-supplied settings.
    omitted = position_targets(pos) - set(overrides.get("targets", pc.targets))
    if omitted:
        for key in (
            "ridge_alpha_grids",
            "loss_weights",
            "head_losses",
            "huber_deltas",
            "nn_head_hidden_overrides",
            "two_stage_targets",
            "classification_targets",
        ):
            if cfg.get(key):
                cfg[key] = {t: value for t, value in cfg[key].items() if t not in omitted}
        for key in ("gated_targets", "poisson_targets"):
            if cfg.get(key):
                cfg[key] = [t for t in cfg[key] if t not in omitted]
        if cfg.get("nn_non_negative_targets"):
            cfg["nn_non_negative_targets"] = set(cfg["nn_non_negative_targets"]) - omitted
    cfg.update(overrides)
    # Resolve only after overrides so replacing the target list cannot
    # silently force an incomplete raw-stat recipe through a PPR formula.
    resolve_selection_metrics(cfg, pos)
    validate_pipeline_config(cfg, context=pos)
    return cfg
