"""Generic position model pipeline.

Each position calls run_pipeline() with a config dict that bundles all
position-specific callables and hyperparameters.
"""

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import replace
from typing import Literal

import matplotlib
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")

from src.config import (
    CACHE_DIR,
    MIN_GAMES_PER_SEASON,
    SEASONS,
    SPLITS_DIR,
    TRAIN_SEASONS,
    VAL_SEASONS,
)
from src.data.split import expanding_window_folds, read_split, read_splits
from src.evaluation.metrics import CANONICAL_PRED_COLUMNS
from src.features.engineer import (
    OPP_ATTN_PER_GAME_BUILDERS,
    build_game_history_arrays,
    build_opp_defense_history_arrays,
    get_attn_static_columns,
)
from src.shared import feature_cache, shared_prepared
from src.shared.aggregate_targets import predictions_to_fantasy_points
from src.shared.backtest import run_weekly_simulation
from src.shared.comparison_scoring import comparison_model_totals, scoring_components
from src.shared.comparison_truth import ACTUAL_BASIS, ACTUAL_METADATA, SOURCE_AVAILABLE
from src.shared.core_pool import lease_cores
from src.shared.evaluation import (
    build_gate_info,
    compute_metrics,
    compute_ranking_metrics,
    compute_target_metrics,
    print_comparison_table,
)
from src.shared.evaluation_cohorts import build_cohorts, regular_season_rows
from src.shared.feature_build import (
    BOUNDED_FLAG_DOMAINS,
    apply_bounded_flag_scaling,
    build_position_features,
    scale_and_clip,
)
from src.shared.models import (
    LightGBMMultiTarget,
    RidgeMultiTarget,
    SeasonAverageBaseline,
    TabPFNMultiTarget,
)
from src.shared.neural_net import (
    build_multihead_net,
    build_multihead_net_with_history,
    build_multihead_net_with_nested_history,
    load_warm_start_state,
)
from src.shared.position_config import selection_metric_for
from src.shared.training import MultiHeadTrainer, MultiTargetLoss, make_dataloaders
from src.shared.utils import (
    cuda_enabled,
    cuda_graph_opt_enabled,
    mps_enabled,
    seed_everything,
    timed,
)
from src.training.context import (
    current_context,
    raw_data_dir,
    runner_context,
    training_entrypoint,
    trial_memo,
)
from src.training.contracts import PreparedDataset, training_result
from src.training.effects import save_artifacts, save_figures
from src.training.ridge_folds import LinearFold, LinearFoldSource, expanding_indices


def _resolve_nn_log_every(cfg):
    """Resolve nn_log_every: cfg wins, else LOG_EVERY env var, else 10.

    Batch jobs set LOG_EVERY=1 via containerOverrides so training prints every
    epoch without requiring a code edit. Position runners that don't know about
    that env var still get sensible behavior via the cfg key.
    """
    if "nn_log_every" in cfg and cfg["nn_log_every"] is not None:
        return int(cfg["nn_log_every"])
    env_val = os.environ.get("LOG_EVERY")
    if env_val is not None:
        try:
            return int(env_val)
        except ValueError:
            pass
    return 10


# ---------------------------------------------------------------------------
# Shared NN training scaffolding
#
# Every neural-net training path in this module (the flat ``_train_nn``, the
# two attention variants, and the per-fold training inside
# ``run_cv_pipeline``) repeats the same structure: fit a StandardScaler,
# clip, build an optimizer + scheduler + loss + Trainer, run
# ``trainer.train``. Centralising that scaffolding prevents the class of
# drift documented in TODO.md archive "``run_cv_pipeline`` missing
# ``non_negative_targets`` on MultiHeadNet" — adding a new training-loop
# concern (scheduler warmup, loss kwarg, etc.) requires one edit instead
# of four.
# ---------------------------------------------------------------------------


def _nn_device() -> torch.device:
    if cuda_enabled():
        # Batch shapes are stable across epochs (DataLoader uses fixed
        # batch_size with drop_last=True on train), so the autotuner's
        # selected kernels stay valid; the one-time search cost amortises
        # across the epoch loop. Idempotent — safe to set on every call.
        #
        # cuDNN benchmark can introduce per-run kernel-selection variation
        # under unstable shapes or memory pressure. Disable it whenever the
        # caller has opted into deterministic algorithms (so a single global
        # toggle drives the whole reproducibility story), and expose
        # ``FF_DETERMINISTIC=1`` as an out-of-band override for debugging
        # numerical drift without having to touch ``use_deterministic_algorithms``.
        force_deterministic = os.environ.get("FF_DETERMINISTIC", "").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        deterministic = force_deterministic or torch.are_deterministic_algorithms_enabled()
        torch.backends.cudnn.benchmark = not deterministic
        # TF32 for FP32 matmuls on Ampere+ (sm_80+: A10G sm_86, L4 sm_89, RTX
        # 5080 sm_120). Hardware no-op on Turing (T4, sm_75) and CPU, so the
        # T4/Mac/CI numerics are unchanged. Since the 2026-06-22 FP16->FP32 flip
        # (amp_dtype() returns None by default, AMP off) the whole training
        # fwd/bwd runs in FP32, so TF32 now accelerates the *primary* GEMM path,
        # not just the residual FP32 GEMMs left over under the old FP16-autocast
        # default. Skipped under deterministic mode, where full-precision FP32 is
        # the contract.
        if not deterministic:
            torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    # MPS is opt-in (FF_DEVICE=mps) and never reached on the auto/cpu/cuda paths,
    # so the default CUDA-or-CPU selection above stays byte-identical. The
    # GPU-resident batcher (_gpu_resident_device) and FP16 AMP (_autocast) are
    # CUDA-only by design, so an MPS run uses the DataLoader + FP32 path.
    if mps_enabled():
        return torch.device("mps")
    return torch.device("cpu")


def _maybe_compile(model: torch.nn.Module) -> torch.nn.Module:
    """Opt-in ``torch.compile`` for sm_80+ GPUs; a no-op everywhere by default.

    D12 measured ``torch.compile(model, dynamic=True)`` at **+32%** wall-clock on
    the T4 (cb3c960 train-ec2 run): the T4 is sm_75 with too few SMs for
    ``max_autotune_gemm`` (Inductor logged "Not enough SMs"), and the attention
    path's variable padded-sequence lengths trigger dynamic-shape guard re-checks
    that never amortize. **That decision stands for the T4** — so this stays a
    no-op on T4 and, crucially, a no-op *everywhere unless explicitly opted in*,
    keeping AWS T4 production and CPU/Mac/CI byte-identical to today.

    It is re-enabled ONLY when ``FF_COMPILE`` is truthy AND the GPU is sm_80+
    (e.g. RTX 5080 ``sm_120``, which has many more SMs than the T4), as a local
    experiment. The +32% was a *T4* result; sm_80+ may win — but the dynamic-
    shape caveat above is hardware-independent, so **benchmark before trusting
    it** (diff ``benchmark_history/`` with vs without ``FF_COMPILE=1``).
    """
    if os.environ.get("FF_COMPILE", "").lower() not in {"1", "true", "yes", "on"}:
        return model
    if not cuda_enabled():
        return model
    # sm_80 (Ampere) is the first generation with enough SMs for the GEMM
    # autotune path; T4 (sm_75) stays on the proven no-compile path (D12).
    if torch.cuda.get_device_capability()[0] < 8:
        return model
    return torch.compile(model, dynamic=True)


def _maybe_force_dropout_zero(cfg: dict) -> dict:
    """Test-only (``FF_FORCE_DROPOUT_ZERO``): return a cfg copy with every NN
    dropout rate zeroed; a no-op (returns ``cfg`` unchanged) by default.

    Sole purpose is the CUDA-graph Part-1 inertness gate: with dropout off the
    forward draws no random masks, so an ``FF_CUDA_GRAPH=0`` vs ``=1`` A/B can
    assert *exact* (per-target MAE Δ=0.0000) kernel inertness instead of the
    seed-noise band live dropout forces — graph capture's warmup iters and RNG
    offset stepping perturb *which* masks are drawn, not the kernel math. Never
    set in production; it changes the model (regularisation), not just the
    launch mechanics.
    """
    if os.environ.get("FF_FORCE_DROPOUT_ZERO", "").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return cfg
    out = dict(cfg)
    for key in ("nn_dropout", "attn_dropout", "attn_history_dropout", "attn_self_dropout"):
        out[key] = 0.0
    return out


def _scale_xs(
    *X_arrays: np.ndarray,
    cfg: dict | None = None,
    feature_cols: list[str] | None = None,
) -> tuple[StandardScaler, list[np.ndarray]]:
    """Fit the NN scaler on train, apply requested policies, and transform/clip.

    Returns ``(scaler, [X_train_s, X_val_s, ...])``. Callers unpack the list
    with as many positional targets as they passed in. See
    ``src/shared/feature_build.py::scale_and_clip`` for the clip rationale.

    When ``cfg["nn_bounded_flag_range"]`` is set (a positive float), the fitted
    scaler's stats for bounded ordinal flag columns are replaced so their
    semantic domain maps onto ``[-range, +range]`` before anything is
    transformed (see ``BOUNDED_FLAG_DOMAINS``). ``feature_cols`` must then be the
    feature-column list matching the arrays' column order.

    Both failure modes raise rather than degrade: a missing column list would
    silently fall back to plain scaling, and an override that matches no column
    would report as a genuine "no effect" A/B result. Neither is recoverable at
    this depth and both are invisible in a fleet run's aggregate table.
    """
    scaler = StandardScaler()
    flag_range = (cfg or {}).get("nn_bounded_flag_range")
    if flag_range is None:
        # Preserve main's fit_transform path exactly while the experiment is off.
        scaled = [scale_and_clip(scaler, X_arrays[0], fit=True)]
        # A validation-free refit or a selection run without a scored
        # season retains the empty partition's shape for history builders.
        scaled.extend(scale_and_clip(scaler, X) if len(X) else X for X in X_arrays[1:])
        return scaler, scaled

    if feature_cols is None:
        raise ValueError(
            "nn_bounded_flag_range is set but no column list reached _scale_xs; "
            "the override cannot be positioned without one."
        )
    scaler.fit(X_arrays[0])
    touched = apply_bounded_flag_scaling(scaler, feature_cols, target_range=flag_range)
    if not touched:
        raise ValueError(
            f"nn_bounded_flag_range={flag_range} is set but none of "
            f"{sorted(BOUNDED_FLAG_DOMAINS)} is among the {len(feature_cols)} scaled "
            "columns — the knob would be a silent no-op."
        )
    print(f"  Bounded-flag scaling (range={flag_range}) applied to: {touched}")
    scaled = [scale_and_clip(scaler, X) if len(X) else X for X in X_arrays]
    return scaler, scaled


def _a3_capturable(fused: bool, per_batch: bool) -> bool:
    """Whether AdamW should be built ``capturable=True`` for the A3 graph.

    True only when the optimizer-tail CUDA graph (Lever A3) can engage: a fused
    CUDA optimizer, a per-EPOCH scheduler (OneCycleLR mutates LR per step, which
    the baked single-LR-tensor graph can't track), and the A3 gate on. Pure
    logic so the wiring is unit-testable without a CUDA build (the trainer's
    ``_maybe_graph_full_opt`` re-checks every precondition before capturing).
    """
    return fused and not per_batch and cuda_graph_opt_enabled()


def _run_nn_training(
    *,
    model: torch.nn.Module,
    train_loader,
    val_loader,
    cfg: dict,
    targets: list[str],
    attention: Literal["flat", "nested"] | None = None,
) -> dict:
    """Run one base or attention fit with the same settings for holdout and CV."""
    scheduler_prefix = "attn_" if attention else ""
    lr, weight_decay, patience = cfg["nn_lr"], cfg["nn_weight_decay"], cfg["nn_patience"]
    if attention:
        lr = cfg.get("attn_lr", lr)
        weight_decay = cfg.get("attn_weight_decay", weight_decay)
        patience = cfg.get("attn_patience", patience)

    # ``fused=True`` does the whole parameter update in one CUDA kernel instead
    # of the default ``foreach`` multi-tensor path's several launches — a
    # launch-overhead win for this small, host-bound model (~20% GPU util).
    # CUDA-only; ``fused=False`` is the valid no-op on CPU/MPS.
    _first_param = next(model.parameters(), None)
    _fused = _first_param is not None and _first_param.is_cuda
    # ``capturable=True`` (Lever A3): keeps Adam's step counter + LR on-device so
    # the whole AdamW step can be replayed inside the per-step ``_GraphedFullStep``
    # CUDA graph (the optimizer-tail capture). Enable ONLY when A3 is eligible —
    # fused, NOT a per-batch scheduler (OneCycleLR mutates the LR every step, which
    # the baked single-LR-tensor graph can't track), and the A3 gate is on. It is
    # math-inert vs ``capturable=False`` over identical grads (verified Δ=0), but
    # it costs a few extra device ops per step when NOT graphed, so it is gated on
    # the same condition the graph engages under rather than set unconditionally.
    # The scheduler-type pre-check reads the same value ``_build_scheduler`` will,
    # WITHOUT reordering construction (OneCycleLR.__init__ writes into the
    # optimizer's param_groups, so the scheduler is still built after the optimizer).
    _sched_type = _scheduler_value(cfg, "scheduler_type", scheduler_prefix)
    _per_batch = _sched_type == "onecycle"
    _capturable = _a3_capturable(_fused, _per_batch)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        fused=_fused,
        capturable=_capturable,
    )
    scheduler, scheduler_per_batch = _build_scheduler(
        optimizer, cfg, train_loader, scheduler_prefix=scheduler_prefix
    )
    # If the model has no GatedHead, hurdle families are not supported (no
    # value_mu / value_log_alpha emissions). Transparently downgrade those
    # entries to huber so base NN / nested-attention paths run cleanly without
    # requiring callers to maintain a parallel head_losses config.
    from src.shared.neural_net import GatedHead  # local import avoids circular deps

    head_losses = cfg.get("head_losses")
    if head_losses and not any(isinstance(m, GatedHead) for m in model.modules()):
        head_losses = {
            n: ("huber" if lt in ("hurdle_negbin", "hurdle_poisson") else lt)
            for n, lt in head_losses.items()
        }

    criterion = MultiTargetLoss(
        target_names=targets,
        loss_weights=cfg["loss_weights"],
        huber_deltas=cfg["huber_deltas"],
        poisson_targets=cfg.get("poisson_targets"),
        head_losses=head_losses,
        gate_weight=cfg.get("attn_gate_weight", 1.0) if attention else 1.0,
        gated_targets=cfg.get("gated_targets") if attention else None,
    )
    budget = cfg.get("refit_budget")
    trainer = MultiHeadTrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        device=next(model.parameters()).device,
        target_names=targets,
        patience=patience,
        scheduler_per_batch=scheduler_per_batch,
        log_every=_resolve_nn_log_every(cfg),
        # Only the attention phase feeds Optuna's pruning trajectory.
        epoch_callback=cfg.get("epoch_callback") if attention else None,
        # Nested kick attention remains eager even on graph-capable hosts.
        allow_cuda_graph=attention != "nested",
        selection_metric=selection_metric_for("nn", targets, cfg.get("nn_selection_metric")),
        use_amp=cfg.get("nn_use_amp", False),
        require_checkpoint=(
            not cfg.get("fit_without_score")
            or cfg.get("_artifact_branch") == "nn"
            or cfg.get("train_refit_policy", {}).get("role") == "forward"
        ),
        **({"refit": True} if budget is not None else {}),
    )
    if budget is not None:
        # Recreate the original schedule with the new loader length. OneCycle
        # must keep its original horizon, then stop at the selected prefix.
        family = "attn_nn" if attention else "nn"
        return trainer.train(train_loader, None, n_epochs=budget[family])
    return trainer.train(train_loader, val_loader, n_epochs=cfg["nn_epochs"])


# ---------------------------------------------------------------------------
# Ridge hyperparameter tuning helpers
# ---------------------------------------------------------------------------


def _build_expanding_cv_folds(split_values, n_folds):
    """Build expanding-window cross-validation fold indices.

    Args:
        split_values: Array of season or week labels for each row.
        n_folds: Number of CV folds.

    Returns:
        List of (train_indices, val_indices) tuples.
    """
    return expanding_indices(split_values, n_folds)


def _eval_alpha_cv(bases, target, alpha, *, legacy_mae=False):
    """Mean fold RMSE or legacy MAE on each training-only projection."""
    scores = []
    for fold in bases:
        errors = fold.predict_ridge(target, alpha) - fold.y_val[target]
        scores.append(np.mean(np.abs(errors)) if legacy_mae else np.sqrt(np.mean(errors**2)))
    return np.mean(scores)


def _tune_ridge_alphas_cv(
    X_train,
    y_train_dict,
    split_values,
    targets,
    alpha_grids,
    n_cv_folds=4,
    refine_points=5,
    pca_n_components=None,
    n_jobs=-1,
    cfg=None,
    selection_info=None,
    fold_source=None,
):
    """Tune Ridge alphas with expanding-window CV.

    All six positions use joint out-of-fold PPR RMSE by default, including
    special heads in every candidate's score. The independent search below
    supports explicit legacy ``raw_mae`` and uses raw-stat RMSE when only a
    subset of targets is available and no selector has been specified.
    Pass 1: coarse grid search across CV folds.
    Pass 2: fine refinement around the best coarse alpha.

    Each pass fans its alpha grid out over ``joblib.Parallel(n_jobs=-1,
    prefer="threads")``. Threads (not processes) because sklearn's Ridge
    delegates the normal-equation solve to BLAS, which releases the GIL —
    actual parallelism without process-spawn / pickle / nested-pool costs that
    bite on macOS. Each ``_eval_alpha_cv`` call is pure and the final
    best-alpha selection uses ``argmin``, so execution order is immaterial and
    output is numerically identical to the serial version.

    Returns dict mapping each target name to its optimal alpha.
    """
    # Frame-based callers always supply a source. Index slicing is only for
    # callers with standalone arrays and no data-dependent preprocessing.
    folds = (
        fold_source.folds
        if fold_source is not None
        else _build_expanding_cv_folds(split_values, n_cv_folds)
    )
    cfg = {"targets": targets, **(cfg or {})}
    metric = selection_metric_for("ridge", cfg["targets"], cfg.get("ridge_selection_metric"))
    if metric == "fantasy_rmse_ppr":
        from src.shared.model_selection import tune_ridge_ppr

        return tune_ridge_ppr(
            X_train,
            y_train_dict,
            folds,
            targets,
            alpha_grids,
            cfg,
            refine_points=refine_points,
            pca_n_components=pca_n_components,
            n_jobs=n_jobs,
            selection_info=selection_info,
        )
    if metric not in ("raw_rmse", "raw_mae"):
        raise ValueError("Unknown Ridge selection metric")
    if fold_source is None:
        folds = [
            LinearFold(
                X_train[tr],
                X_train[va],
                {t: y_train_dict[t][tr] for t in targets},
                {t: y_train_dict[t][va] for t in targets},
            )
            for tr, va in folds
        ]
    bases = [fold.ridge_basis(pca_n_components) for fold in folds]
    legacy_mae = metric == "raw_mae"
    label = "MAE" if legacy_mae else "RMSE"
    best_alphas = {}

    def score_grid(target, candidates):
        return Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_eval_alpha_cv)(bases, target, alpha, legacy_mae=legacy_mae)
            for alpha in candidates
        )

    for target in targets:
        grid = list(alpha_grids[target])

        # --- Pass 1: coarse search ---
        coarse_scores = score_grid(target, grid)
        best_idx = int(np.argmin(coarse_scores))
        best_score = float(coarse_scores[best_idx])
        best_alpha = grid[best_idx]

        # --- Pass 2: fine refinement ---
        if refine_points > 0 and len(grid) >= 2:
            log_step = np.log10(grid[1]) - np.log10(grid[0])
            center = np.log10(best_alpha)
            fine_grid = list(np.logspace(center - log_step, center + log_step, refine_points))
            fine_scores = score_grid(target, fine_grid)
            fine_best = int(np.argmin(fine_scores))
            if fine_scores[fine_best] < best_score:
                best_score = float(fine_scores[fine_best])
                best_alpha = fine_grid[fine_best]

        best_alphas[target] = round(best_alpha, 6)
        print(f"  {target}: best alpha={best_alphas[target]:.4f} (CV {label}={best_score:.3f})")

    return best_alphas


def _scheduler_value(cfg: dict, key: str, scheduler_prefix: str):
    """Return a scheduler value, preferring an optional prefixed override."""
    if scheduler_prefix:
        override_key = f"{scheduler_prefix}{key}"
        if cfg.get(override_key) is not None:
            return cfg[override_key]
    return cfg[key]


def _build_scheduler(optimizer, cfg, train_loader, *, scheduler_prefix: str = ""):
    """Create the LR scheduler from config."""
    # Prefix-aware so the attention path (scheduler_prefix="attn_") can override
    # the scheduler TYPE too, not just the LR-scale values — falls back to the
    # shared ``scheduler_type`` when ``attn_scheduler_type`` is unset (#792).
    sched_type = _scheduler_value(cfg, "scheduler_type", scheduler_prefix)
    if sched_type == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=_scheduler_value(cfg, "onecycle_max_lr", scheduler_prefix),
            epochs=cfg["nn_epochs"],
            steps_per_epoch=len(train_loader),
            pct_start=_scheduler_value(cfg, "onecycle_pct_start", scheduler_prefix),
        ), True  # scheduler_per_batch=True
    elif sched_type == "cosine_warm_restarts":
        return torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=_scheduler_value(cfg, "cosine_t0", scheduler_prefix),
            T_mult=_scheduler_value(cfg, "cosine_t_mult", scheduler_prefix),
            eta_min=_scheduler_value(cfg, "cosine_eta_min", scheduler_prefix),
        ), False  # scheduler_per_batch=False
    elif sched_type == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=_scheduler_value(cfg, "plateau_factor", scheduler_prefix),
            patience=_scheduler_value(cfg, "plateau_patience", scheduler_prefix),
        ), False  # scheduler_per_batch=False
    else:
        raise ValueError(f"Unknown scheduler type: {sched_type}")


def _prepare_position_data_uncached(position, cfg, train_df, val_df, test_df=None):
    """Filter to position, compute targets, add features, build arrays.

    Returns:
        PreparedDataset with ordered features, raw-stat targets and source frames.
    """
    pos = position
    data_id = feature_cache.cache_key(position, train_df, val_df, test_df, cfg)

    # Filter to position
    pos_train = cfg["filter_fn"](train_df)
    pos_val = cfg["filter_fn"](val_df)
    pos_test = cfg["filter_fn"](test_df) if test_df is not None else None

    # Compute targets — raw-stat only, does not depend on schedule features, so it
    # runs before the schedule merge inside build_position_features. Done BEFORE the
    # min-games filter (it's per-row, so it commutes with the row filter → Δ0 for
    # the surviving rows) so the UNFILTERED train captured below carries targets —
    # RB/WR compute per-game share/HHI/career features over that full frame and
    # select the filtered rows back, so the dropped low-volume players don't
    # undercount those denominators/sums (#574/#531).
    pos_train = cfg["compute_targets_fn"](pos_train)
    pos_val = cfg["compute_targets_fn"](pos_val)
    if pos_test is not None:
        pos_test = cfg["compute_targets_fn"](pos_test)

    # Min-games filter: training only. Per-position via cfg["min_games_per_season"]
    # (None → the global MIN_GAMES_PER_SEASON). Relaxing it adds low-volume
    # player-seasons back to TRAIN, which helps the cold-start test subgroup the
    # model would otherwise never see (TODO.md min-games entry).
    # ``full_train`` is the pre-filter (targeted) train: RB/WR's add_specific_features
    # computes its per-game team-total / share / HHI / career features over it and
    # returns only the filtered rows, so those aggregates see the full player set.
    # fill_nans + the StandardScaler still fit on the FILTERED train below (#569).
    full_train = pos_train
    min_games = cfg.get("min_games_per_season")
    if min_games is None:
        min_games = MIN_GAMES_PER_SEASON
    games_per_season = pos_train.groupby(["player_id", "season"])["week"].transform("count")
    pos_train = pos_train[games_per_season >= min_games].copy()

    dfs_for_features = [pos_train, pos_val] + ([pos_test] if pos_test is not None else [])
    sizes = ", ".join(
        f"{name}={len(df)}"
        for name, df in zip(["train", "val", "test"], dfs_for_features, strict=False)
    )
    print(f"  {pos} splits: {sizes}")

    feature_cols = cfg["get_feature_columns_fn"]()
    pos_train, pos_val, pos_test = build_position_features(
        pos_train, pos_val, pos_test, cfg, feature_cols, full_train=full_train
    )

    return _assemble_prepared_data(
        pos_train, pos_val, pos_test, feature_cols, cfg["targets"], data_id
    )


def _assemble_prepared_data(pos_train, pos_val, pos_test, feature_cols, targets, data_id):
    """Project either freshly computed or verified split frames into model arrays."""
    X_train = pos_train[feature_cols].values.astype(np.float32)
    X_val = pos_val[feature_cols].values.astype(np.float32)
    X_test = pos_test[feature_cols].values.astype(np.float32) if pos_test is not None else None

    # .astype(np.float32) gives a writable float32 copy — matches X above and
    # avoids PyTorch's non-writable-tensor warning when these feed into
    # MultiTargetDataset (torch.FloatTensor refuses to borrow read-only numpy
    # buffers that pandas arithmetic produces on computed columns).
    y_train_dict = {t: pos_train[t].values.astype(np.float32) for t in targets}
    y_val_dict = {t: pos_val[t].values.astype(np.float32) for t in targets}
    y_test_dict = (
        {t: pos_test[t].values.astype(np.float32) for t in targets}
        if pos_test is not None
        else None
    )

    pos_train.attrs["prepared_data_id"] = data_id
    return PreparedDataset(
        X_train,
        X_val,
        X_test,
        y_train_dict,
        y_val_dict,
        y_test_dict,
        pos_train,
        pos_val,
        pos_test,
        tuple(feature_cols),
        data_id,
    )


def _prepare_position_data(position, cfg, train_df, val_df, test_df=None) -> PreparedDataset:
    """Cached wrapper around ``_prepare_position_data_uncached``.

    The cache key is content-hashed on (position, train_df, val_df, test_df,
    relevant cfg keys). Each CV fold's (train, val) is unique within a single
    process, so the within-run benefit is from re-runs (Optuna trials, CLI
    iteration) — but the disk cache means the second pipeline run on the same
    data skips feature engineering entirely.

    Bypass local caches with ``FF_FEATURE_CACHE_DISABLE=1``. A separately
    enabled split-job handoff checks the same inputs before and after transfer.
    """
    handoff = shared_prepared.take_handoff(position, cfg.get("_artifact_branch"))
    if handoff and handoff.branch == "nn" and test_df is not None:
        prepared = handoff.receive(
            lambda: feature_cache.cache_key(position, train_df, val_df, test_df, cfg),
            cfg,
            _assemble_prepared_data,
        )
        if prepared is not None:
            return prepared

    for _attempt in range(3):
        prepared = feature_cache.load_or_compute(
            position,
            train_df,
            val_df,
            test_df,
            cfg,
            lambda: _prepare_position_data_uncached(position, cfg, train_df, val_df, test_df),
        )
        if prepared.data_id == feature_cache.cache_key(position, train_df, val_df, test_df, cfg):
            if handoff and handoff.branch == "cpu" and test_df is not None:
                handoff.publish(prepared)
            return prepared
        # A cold loader may have materialized a side artifact, or an update
        # landed during the split merges. Repeat with the actual new snapshot.
    raise RuntimeError(
        "Feature inputs changed repeatedly during preparation; retry with stable inputs"
    )


@runner_context
def build_train_matrix(
    position: str, cfg: dict, *, context=None
) -> tuple[np.ndarray, dict, list[str]]:
    """Rebuild the training feature matrix + target dict for a position.

    Entry point for diagnostics that need the exact ``X_train`` the pipeline
    sees (SHAP, permutation importance, ablation scripts). Delegates to
    ``_prepare_position_data`` so there's no parallel feature-building logic to
    drift — diagnostic scripts that inline their own pipeline setup miss
    target renames and silently use stale data prep.

    Val is built and discarded; training-side feature engineering is agnostic
    to whether val is present, so the work is cheap and the interface stays
    single-purpose.
    """
    split_dir = current_context().splits_dir if current_context() is not None else SPLITS_DIR
    train_df = read_split(f"{split_dir}/train.parquet")
    val_df = read_split(f"{split_dir}/val.parquet")
    prepared = _prepare_position_data(position, cfg, train_df, val_df)
    return prepared.X_train, prepared.y_train, list(prepared.feature_columns)


def _recipe_metrics(cfg, truth, predictions, *, gate_info=None):
    """Score raw heads and use the weekly backtest's aggregator for totals."""
    return compute_target_metrics(
        truth,
        predictions,
        cfg["targets"],
        gate_info=gate_info,
        aggregate_fn=cfg.get("aggregate_fn"),
    )


def _train_nn(prepared, cfg, seed, *, validation=False):
    """Fit the dense NN and score either the CV validation fold or the holdout."""
    if not validation:
        seed_everything(seed)
        cfg = _maybe_force_dropout_zero(cfg)
    targets = cfg["targets"]
    inputs = (prepared.X_train, prepared.X_val)
    if not validation:
        inputs += (prepared.X_test,)
    scaler, scaled = _scale_xs(*inputs, cfg=cfg, feature_cols=list(prepared.feature_columns))
    device = _nn_device()
    train_loader, val_loader = make_dataloaders(
        scaled[0],
        prepared.y_train,
        scaled[1],
        prepared.y_val,
        batch_size=cfg["nn_batch_size"],
        device=device,
    )
    model = build_multihead_net(cfg, input_dim=scaled[0].shape[1], targets=targets).to(device)
    history = _run_nn_training(
        model=_maybe_compile(model),
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        targets=targets,
    )
    if not validation and prepared.y_test is None:
        return model, scaler, None, None, history
    preds = model.predict_numpy(scaled[-1], device)
    truth = prepared.y_val if validation else prepared.y_test
    return model, scaler, preds, _recipe_metrics(cfg, truth, preds), history


def _splits_stat_key() -> tuple:
    """Filesystem identity of the three split parquets.

    Cheap staleness guard for the per-worker trial-data memo: catches a
    splits rebuild mid-process without paying the per-trial parquet read +
    content hash the memo exists to skip.
    """
    splits_dir = current_context().splits_dir if current_context() is not None else SPLITS_DIR
    return tuple(
        (
            os.path.realpath(f"{splits_dir}/{name}"),
            st.st_dev,
            st.st_ino,
            st.st_mtime_ns,
            st.st_ctime_ns,
            st.st_size,
        )
        for name in ("train.parquet", "val.parquet", "test.parquet")
        for st in (os.stat(f"{splits_dir}/{name}"),)
    )


def _attention_static_inputs(prepared, cfg):
    """Return the matrices and their exact column order for scaling and publication."""
    whitelist = cfg["attn_static_features"]
    if cfg.get("attn_static_from_df", False):
        # K has static inputs outside the base feature matrix.
        frames = prepared.train, prepared.val, prepared.test
        return list(whitelist), tuple(
            frame[whitelist].to_numpy(dtype=np.float32) for frame in frames
        )
    columns = get_attn_static_columns(prepared.feature_columns, whitelist)
    selected = set(columns)
    indices = [i for i, col in enumerate(prepared.feature_columns) if col in selected]
    matrices = prepared.X_train, prepared.X_val, prepared.X_test
    return columns, tuple(x[:, indices] for x in matrices)


def _nested_histories(frames, cfg):
    """Keep each kick tensor with its masks and optional per-game features."""
    histories = []
    for frame in frames:
        kicks, outer, inner = cfg["attn_history_builder_fn"](frame)
        histories.append((kicks, np.asarray(outer, dtype=bool), np.asarray(inner, dtype=bool)))
    stats = cfg.get("attn_history_stats")
    if stats:
        window = histories[0][0].shape[1]
        histories = [
            (*history, build_game_history_arrays(frame, history_stats=stats, max_seq_len=window)[0])
            for frame, history in zip(frames, histories, strict=True)
        ]
    return histories


def _flat_histories(position, cfg, frames, opp_source_frames):
    """Build one tuple of positional model inputs per split, including any opponent stream."""
    stats = cfg.get("attn_history_stats")
    window = cfg.get("attn_max_seq_len", 17)
    opp_stats = cfg.get("opp_attn_history_stats")
    opp_window = cfg.get("opp_attn_max_seq_len", window)
    kind = cfg.get("opp_attn_kind", "defense")
    weekly = f"{raw_data_dir(CACHE_DIR)}/weekly_{SEASONS[0]}_{SEASONS[-1]}.parquet"
    memo = None if feature_cache._disabled() else trial_memo(cfg)
    if memo is not None:
        fingerprint = {
            "history_stats": list(stats or []),
            "max_seq_len": window,
            "opp_history_stats": list(opp_stats or []),
            "opp_max_seq_len": opp_window,
            "opp_kind": kind,
            "prepared_data_id": feature_cache.cache_key(position, *frames, cfg),
        }
        if opp_stats:
            fingerprint["opponent_source"] = (
                feature_cache._file_fingerprint(weekly)
                if kind == "offense"
                else [feature_cache._df_fingerprint(frame) for frame in opp_source_frames]
            )
        entry = memo.get(("attn_arrays", position))
        if entry is not None and entry["fp"] == fingerprint:
            return entry["histories"]

    histories = [
        build_game_history_arrays(frame, history_stats=stats, max_seq_len=window)
        for frame in frames
    ]
    if opp_stats:
        if kind == "offense":
            # DST frames lack offensive stats. Match the regular-season split filter.
            source = pd.read_parquet(weekly)
            if "season_type" in source:
                source = source[source["season_type"] == "REG"].copy()
        else:
            source = pd.concat(opp_source_frames, ignore_index=True)
        per_game = OPP_ATTN_PER_GAME_BUILDERS[kind](source)
        histories = [
            (*history, *build_opp_defense_history_arrays(frame, per_game, opp_stats, opp_window))
            for frame, history in zip(frames, histories, strict=True)
        ]
    if memo is not None:
        memo[("attn_arrays", position)] = {"fp": fingerprint, "histories": histories}
    return histories


def _train_attention_holdout(
    position, cfg, seed, prepared, opp_source_frames, init_state_dict=None
):
    """Fit flat or nested attention using the exact same inputs on cache hits and misses."""
    frames = prepared.train, prepared.val, prepared.test
    columns, matrices = _attention_static_inputs(prepared, cfg)
    structure = cfg.get("attn_history_structure", "flat")
    train, val, test = (
        _nested_histories(frames, cfg)
        if structure == "nested"
        else _flat_histories(position, cfg, frames, opp_source_frames)
    )
    print(f"  {structure} history shape: {train[0].shape}, {len(columns)} static features")
    seed_everything(seed)
    cfg = _maybe_force_dropout_zero(cfg)
    targets = cfg["targets"]
    scaler, (x_train, x_val, x_test) = _scale_xs(*matrices, cfg=cfg, feature_cols=columns)
    device = _nn_device()
    train_loader, val_loader = make_dataloaders(
        (x_train, *train),
        prepared.y_train,
        (x_val, *val),
        prepared.y_val,
        batch_size=cfg.get("attn_batch_size", cfg["nn_batch_size"]),
        device=device,
    )
    if structure == "nested":
        model = build_multihead_net_with_nested_history(
            cfg,
            static_dim=x_train.shape[1],
            targets=targets,
            kick_dim=train[0].shape[-1],
            max_games=train[0].shape[1],
            game_dim=train[3].shape[-1] if len(train) == 4 else 0,
        )
    else:
        model = build_multihead_net_with_history(
            cfg,
            static_dim=x_train.shape[1],
            targets=targets,
            game_dim=train[0].shape[-1],
            opp_game_dim=train[2].shape[-1] if len(train) == 4 else None,
        )
    model = model.to(device)
    if init_state_dict is not None:
        load_warm_start_state(model, init_state_dict)
    history = _run_nn_training(
        model=_maybe_compile(model),
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        targets=targets,
        attention=structure,
    )
    if prepared.y_test is None:
        return model, scaler, None, None, history, columns
    if structure == "nested":
        kicks, outer, inner, *game = test
        predictions = model.predict_numpy(x_test, kicks, outer, inner, device, *game)
    else:
        games, mask, *opponent = test
        predictions = model.predict_numpy(x_test, games, mask, device, *opponent)
    gates = build_gate_info(predictions, cfg.get("gated_targets") or [])
    metrics = _recipe_metrics(cfg, prepared.y_test, predictions, gate_info=gates)
    return model, scaler, predictions, metrics, history, columns


def _build_lgbm(targets, cfg, seed, n_jobs):
    """Construct a ``LightGBMMultiTarget`` from cfg hyperparameters.

    Single source of the 14-kwarg constructor shared by the holdout
    (``_train_lightgbm``) and the per-fold CV path, so the two paths cannot
    drift apart. ``n_jobs`` is threaded by the caller (holdout ``n_jobs`` param
    vs the CV fold's ``lease_cores`` lease).
    """
    return LightGBMMultiTarget(
        target_names=targets,
        n_estimators=cfg.get("lgbm_n_estimators", 500),
        learning_rate=cfg.get("lgbm_learning_rate", 0.05),
        num_leaves=cfg.get("lgbm_num_leaves", 31),
        max_depth=cfg.get("lgbm_max_depth", -1),
        subsample=cfg.get("lgbm_subsample", 0.8),
        colsample_bytree=cfg.get("lgbm_colsample_bytree", 0.8),
        reg_lambda=cfg.get("lgbm_reg_lambda", 1.0),
        reg_alpha=cfg.get("lgbm_reg_alpha", 0.0),
        min_child_samples=cfg.get("lgbm_min_child_samples", 20),
        min_split_gain=cfg.get("lgbm_min_split_gain", 0.0),
        objective=cfg.get("lgbm_objective", "huber"),
        selection_metric=selection_metric_for("lgbm", targets, cfg.get("lgbm_selection_metric")),
        seed=seed,
        n_jobs=n_jobs,
        # Carry the per-head clamp set so the saved model persists it (predict()
        # below still passes it explicitly, so this changes no training metric;
        # it makes the serving reload, which calls predict() without the kwarg,
        # honor the position's choice). ``None`` -> clamp every head (default).
        non_negative_targets=cfg.get("nn_non_negative_targets"),
    )


def _build_tabpfn(targets, cfg, seed):
    """Construct a ``TabPFNMultiTarget`` from cfg hyperparameters.

    Device follows the same FF_DEVICE-aware resolution as the NN (``cuda_enabled``):
    TabPFN runs its forward pass on CUDA when available and the operator hasn't
    pinned CPU, else CPU (TabPFN has no MPS path, so non-CUDA -> CPU).
    """
    return TabPFNMultiTarget(
        target_names=targets,
        device="cuda" if cuda_enabled() else "cpu",
        n_estimators=cfg.get("tabpfn_n_estimators", 8),
        ignore_pretraining_limits=cfg.get("tabpfn_ignore_pretraining_limits", False),
        pca_n_components=cfg.get("tabpfn_pca_components"),
        softmax_temperature=cfg.get("tabpfn_softmax_temperature", 0.9),
        auto_scale_n_estimators=cfg.get("tabpfn_auto_scale_n_estimators", True),
        inference_config=cfg.get("tabpfn_inference_config"),
        seed=seed,
        # Carry the per-head clamp set so heads clamp like every other model
        # (predict() below also passes it explicitly); ``None`` -> clamp every head.
        non_negative_targets=cfg.get("nn_non_negative_targets"),
    )


def _select_ridge(prepared, cfg, fold_source):
    """Tune linear heads on the same PCA basis and folds used for fitting."""
    special = set(cfg.get("two_stage_targets", {})) | set(cfg.get("classification_targets", {}))
    targets = [t for t in cfg["targets"] if t not in special]
    selection = {}
    if not targets:
        return {}, selection
    with lease_cores("ridge_cv") as jobs:
        alphas = _tune_ridge_alphas_cv(
            prepared.X_train,
            prepared.y_train,
            prepared.train[cfg.get("cv_split_column", "season")].values,
            targets=targets,
            alpha_grids={t: cfg["ridge_alpha_grids"][t] for t in targets},
            n_cv_folds=cfg.get("ridge_cv_folds", 4),
            refine_points=cfg.get("ridge_refine_points", 5),
            pca_n_components=cfg.get("ridge_pca_components"),
            n_jobs=jobs,
            cfg=cfg,
            selection_info=selection,
            fold_source=fold_source,
        )
    return alphas, selection


def _fit_ridge(prepared, cfg, alphas):
    model = RidgeMultiTarget(
        target_names=cfg["targets"],
        alpha=alphas,
        two_stage_targets=cfg.get("two_stage_targets", {}),
        classification_targets=cfg.get("classification_targets", {}),
        pca_n_components=cfg.get("ridge_pca_components"),
        non_negative_targets=cfg.get("nn_non_negative_targets"),
    )
    model.fit(prepared.X_train, prepared.y_train)
    return model


def _fit_lightgbm(prepared, cfg, seed):
    with lease_cores("lgbm", default=None) as jobs:
        model = _build_lgbm(cfg["targets"], cfg, seed, jobs)
        if (budget := cfg.get("refit_budget")) is not None:
            model.fit(
                prepared.X_train,
                prepared.y_train,
                feature_names=list(prepared.feature_columns),
                fixed_iterations=budget["lgbm"],
            )
        else:
            model.fit(
                prepared.X_train,
                prepared.y_train,
                prepared.X_val,
                prepared.y_val,
                feature_names=list(prepared.feature_columns),
            )
    return model


def _reporting_frame(frame, cfg, y_true_dict, *, position):
    """Copy an evaluation frame with truth on the reporting basis (ADR-0024).

    Canonical target builders certify ``actual_projected_total`` from the raw
    observation before their training fills (``src.shared.comparison_truth``);
    serving, analysis and the cohort reports already score that column, and
    the pipeline reuses it whenever the configured heads cover the shared
    components under the same canonical scoring. Custom or reduced
    configurations define their truth through their own ``y`` dict instead:
    the configured target aggregation of the observed targets. Either way
    ``fantasy_points`` stays untouched for history and full-fantasy consumers,
    and an absent or nonfinite target is unavailable, never a fallback to that
    broader total.
    """
    result = frame.copy()
    targets = list(cfg["targets"])
    agg = cfg.get("aggregate_fn")
    scoring_format = None
    if getattr(agg, "func", None) is predictions_to_fantasy_points:
        scoring_format = agg.keywords.get("scoring_format", "ppr")
    components = set(scoring_components(position))
    metadata = result.attrs.get(ACTUAL_METADATA) or {}
    certified = (
        "actual_projected_total" in result
        and metadata.get("basis") == ACTUAL_BASIS
        and set(metadata.get("targets") or ()) == components
        and metadata.get("scoring_format") == scoring_format
    )
    if certified and components <= set(targets):
        observed = pd.to_numeric(result["actual_projected_total"], errors="coerce")
        result["actual_projected_total"] = observed.where(np.isfinite(observed))
        return result
    total = np.full(len(frame), np.nan)
    if agg is not None and targets and all(target in y_true_dict for target in targets):
        values = {target: np.asarray(y_true_dict[target], dtype=float) for target in targets}
        if any(value.shape != (len(frame),) for value in values.values()):
            raise ValueError("Reporting targets must contain one value per evaluation row")
        valid = np.logical_and.reduce([np.isfinite(value) for value in values.values()])
        if SOURCE_AVAILABLE in result:
            # Preprocessing certified the raw observation before any fill.
            valid &= result[SOURCE_AVAILABLE].eq(True).to_numpy()
        # DST tiers digitize PA/YA; feed safe values only during arithmetic and
        # mask unavailable observations back out afterwards.
        total = np.asarray(
            agg({target: np.where(valid, value, 0.0) for target, value in values.items()}),
            dtype=float,
        )
        if total.shape != (len(frame),):
            raise ValueError("Reporting aggregation must return one total per evaluation row")
        total = np.where(valid & np.isfinite(total), total, np.nan)
    result["actual_projected_total"] = total
    result.attrs[ACTUAL_METADATA] = {
        "basis": ACTUAL_BASIS,
        "targets": targets,
        "scoring_format": scoring_format,
    }
    return result


def _reporting_scored(report_frame, position):
    """Rows with available truth, with model totals on that truth's component basis.

    The certified DST truth omits the non-shared points-allowed tier
    (ADR-0024), so its ``pred_*_total`` columns are rescored from their raw
    heads; every other basis already shares the configured heads with its
    truth and ``comparison_model_totals`` leaves those totals unchanged.
    """
    metadata = report_frame.attrs.get(ACTUAL_METADATA) or {}
    scored = report_frame.dropna(subset=["actual_projected_total"])
    if set(metadata.get("targets") or ()) == set(scoring_components(position)):
        scored = comparison_model_totals(scored, position)
    return scored


def _reporting_baseline(report_frame):
    """Season-average predictions and errors on the same projected components."""
    truth = report_frame["actual_projected_total"].to_numpy(dtype=float)
    preds = SeasonAverageBaseline().predict(report_frame.assign(fantasy_points=truth))
    valid = np.isfinite(truth) & np.isfinite(preds)
    metrics = (
        compute_metrics(truth[valid], preds[valid])
        if valid.any()
        else dict.fromkeys(("rmse", "mae", "r2"), float("nan"))
    )
    return preds, {"total": metrics}


def _reporting_cohorts(position, report_frame, *, prior_frames):
    """Keep pre-fill availability visible in every mergeable cohort record."""
    regular = regular_season_rows(report_frame)
    available = regular["actual_projected_total"].notna()
    # A reduced recipe can still have all raw actual columns. Do not let
    # comparison_actuals reconstruct a broader total than the forecast.
    metadata = report_frame.attrs.get(ACTUAL_METADATA) or {}
    complete = set(scoring_components(position)).issubset(metadata.get("targets") or ())
    # Compute transitions and pregame membership on the original chronology.
    # Dropping a missing label first can turn a continuing starter into a
    # newly promoted one or promote the next player into an elite cohort.
    eligible = regular if complete and available.any() else regular.iloc[:0]
    cohorts = build_cohorts(position, eligible, prior_frames=prior_frames)
    for cohort in cohorts.values():
        if not complete:
            cohort["reason"] = "shared_forecast_components_missing"
        cohort["evaluation_rows_total"] = int(len(regular))
        cohort["actual_rows_unavailable"] = int((~available).sum())
    return cohorts


def _report_predictions(
    position, cfg, frame, outputs, baseline_preds, baseline_metrics, *, cv=False, phase_seconds=None
):
    """Evaluate the fitted families once on the common reporting basis.

    Split jobs and tuning can omit the base NN or Ridge. They still need
    per-family rankings for merged benchmark rows, but skip the full backtest.
    """
    targets = cfg["targets"]
    predictions = {key: preds for key, (preds, _) in outputs.items() if preds is not None}
    full = "ridge" in predictions and "nn" in predictions
    result = {
        "test_df": frame,
        "per_target_preds": predictions,
    }
    for family, (_, scores) in outputs.items():
        if scores is not None or family in ("ridge", "nn"):
            result[f"{family}_metrics"] = scores

    aggregate = cfg.get("aggregate_fn")
    if aggregate is None:
        if not full:
            # Reduced fixtures without a scoring function cannot rank players.
            return result
        raise ValueError("Pipeline config is missing 'aggregate_fn'; raw stats cannot be summed")

    if full:
        labels = {
            "ridge": "Ridge (per-target CV alphas)" if cv else "Ridge Multi-Target",
            "nn": "Multi-Head NN",
            "attn_nn": "Attention NN",
            "lgbm": "LightGBM",
            "tabpfn": "TabPFN",
        }
        comparison = {"Season Average Baseline": baseline_metrics}
        for family in predictions:
            comparison[f"{position} {labels[family]}"] = result[f"{family}_metrics"]
        print_comparison_table(comparison, position=position, target_names=targets)

        frame["pred_ridge_total"] = aggregate(predictions["ridge"])
        frame["pred_nn_total"] = aggregate(predictions["nn"])
        frame["pred_baseline"] = baseline_preds
        if not cv or position == "DST":
            for target in targets:
                frame[f"pred_ridge_{target}"] = predictions["ridge"][target]
                frame[f"pred_nn_{target}"] = predictions["nn"][target]

    for family, preds in predictions.items():
        if full and family in ("ridge", "nn"):
            continue
        frame[f"pred_{family}_total"] = aggregate(preds)
        # DST comparison scoring reconstructs its total from individual heads.
        if full or position == "DST":
            for target in targets:
                frame[f"pred_{family}_{target}"] = preds[target]

    scored = _reporting_scored(frame, position)
    # Limit the backtest to models fitted here, even for injected input frames
    # that already contain prediction columns from another experiment.
    columns = {f"pred_{family}_total": family for family in predictions}
    backtest_columns = {"Season Avg": "pred_baseline"}
    for label, column in CANONICAL_PRED_COLUMNS.items():
        if column not in columns:
            continue
        backtest_columns[label] = column
        ranking = compute_ranking_metrics(
            scored, pred_col=column, true_col="actual_projected_total"
        )
        result[f"{columns[column]}_ranking"] = ranking
        print(f"{label} Top-12 Hit Rate: {ranking['season_avg_hit_rate']:.3f}")

    if full:
        print("\n=== Weekly Backtest ===")
        with timed("backtest", store=phase_seconds) if phase_seconds is not None else nullcontext():
            sim_results = run_weekly_simulation(
                scored,
                pred_columns=backtest_columns,
                true_col="actual_projected_total",
            )
            for model_name, summary in sim_results["season_summary"].items():
                print(
                    f"  {model_name}: RMSE={summary['rmse']:.3f}, "
                    f"MAE={summary['mae']:.3f}, R2={summary['r2']:.3f}"
                )
            result["sim_results"] = sim_results
    return result


@training_entrypoint
def run_pipeline(position, cfg, train_df=None, val_df=None, test_df=None, seed=42, *, context=None):
    """Prepare a position once, then fit the selected families on the holdout split."""
    seed_everything(seed)
    splits_dir = context.splits_dir
    phase_seconds: dict[str, float] = {}

    # --- Load data ---
    fit_without_score = cfg.get("fit_without_score", False)
    if fit_without_score:
        if train_df is None or val_df is None or test_df is not None:
            raise ValueError("An unscored fit requires explicit train and validation frames only")
        if cfg.get("train_tabpfn"):
            raise ValueError("Unscored fits support Ridge, LightGBM and the two NN families")
        if context.reuse_results:
            raise ValueError("An unscored fit cannot replay scored results")
    # Per-worker trial-data memo (tune-only: src/tuning/tune_nn.py injects the
    # dict post-deepcopy; absent everywhere else). Even an in-process
    # feature-cache LRU hit still pays the per-trial parquet re-read and frame
    # content-hashing — the memo skips both on trials 2+ of a worker. Guarded
    # by split identity and the same recipe/side-input identity as the feature
    # cache. Disk-read path only: caller-passed frames are
    # caller-owned (K/DST rebuild their own; the feature-cache LRU covers
    # the prepared dataset).
    memo = None if feature_cache._disabled() else trial_memo(cfg)
    prepared = None
    frames_from_disk = train_df is None
    preparation_id = (
        feature_cache.preparation_identity(position, cfg)
        if frames_from_disk and memo is not None
        else None
    )
    splits_identity = _splits_stat_key() if frames_from_disk and memo is not None else None
    if frames_from_disk and memo is not None:
        entry = memo.get(("prepared", position))
        if (
            entry is not None
            and entry["splits_stat"] == splits_identity
            and entry.get("preparation_id") == preparation_id
        ):
            train_df, val_df, test_df = entry["frames"]
            prepared = entry["prepared"]
            print(f"  [trial_memo] reusing prepared {position} data")
    if train_df is None:
        print("Loading general splits from disk...")
        train_df, val_df, test_df = read_splits(splits_dir)

    # --- Prepare position data ---
    print(f"Preparing {position} data...")
    with timed("prepare_data", store=phase_seconds):
        if prepared is None:
            prepared = _prepare_position_data(position, cfg, train_df, val_df, test_df)
            if (
                frames_from_disk
                and memo is not None
                and preparation_id == feature_cache.preparation_identity(position, cfg)
                and splits_identity == _splits_stat_key()
            ):
                memo[("prepared", position)] = {
                    "splits_stat": splits_identity,
                    "preparation_id": preparation_id,
                    "frames": (train_df, val_df, test_df),
                    "prepared": prepared,
                }

    source = LinearFoldSource(position, cfg, train_df, _prepare_position_data)
    if frames_from_disk and memo is not None and cfg.get("train_ridge", True):
        # Keep the unfiltered inner partitions behind the outer memo's guard.
        key = ("linear_folds", position)
        identity = (
            prepared.data_id,
            splits_identity,
            cfg.get("cv_split_column", "season"),
            cfg.get("ridge_cv_folds", 4),
        )
        cached = memo.get(key)
        if cached is not None and cached[0] == identity:
            source = cached[1]
        else:
            memo[key] = identity, source

    return _fit_holdout(
        position,
        cfg,
        prepared,
        (train_df, val_df, test_df),
        seed,
        context,
        phase_seconds=phase_seconds,
        fold_source=source,
    )


def _fit_holdout(
    pos,
    cfg,
    prepared,
    frames,
    seed,
    context,
    *,
    phase_seconds=None,
    cv_metrics=None,
    fold_source,
):
    """One final fit, backtest and artifact writer for holdout, CV and split jobs."""
    cv = cv_metrics is not None
    targets = cfg["targets"]
    output_dir = str(context.output_dir(pos))
    feature_cols = list(prepared.feature_columns)
    print(f"  Feature matrix shape: {prepared.X_train.shape}")
    fit_without_score = cfg.get("fit_without_score", False)
    model_data = prepared
    if fit_without_score:
        # Supply only empty shapes for the shared history builders. Preserve
        # the original dataset's missing test partition for provenance.
        model_data = replace(prepared, X_test=prepared.X_val[:0], test=prepared.val.iloc[:0])
        frames = (frames[0], frames[1], frames[1].iloc[:0])
    else:
        report_test = _reporting_frame(prepared.test, cfg, prepared.y_test, position=pos)
        baseline_preds, baseline_metrics = _reporting_baseline(report_test)
        print(
            f"  Season Avg Baseline RMSE: {baseline_metrics['total']['rmse']:.3f}, "
            f"MAE: {baseline_metrics['total']['mae']:.3f}"
        )
        # Preserve short-season players in the prior-year elite cohort when
        # validation becomes part of the refit's training window.
        prior = prepared.val
        if cfg.get("refit_budget") is not None:
            previous = frames[0].loc[frames[0]["season"].eq(frames[0]["season"].max())].copy()
            prior = cfg["compute_targets_fn"](cfg["filter_fn"](previous))

    def score(model, **kwargs):
        preds = model.predict(prepared.X_test, **kwargs)
        return preds, _recipe_metrics(cfg, prepared.y_test, preds)

    def fit_cpu():
        ridge = lgbm = alphas = None
        scores = {}
        if cv or cfg.get("train_ridge", True):
            if (budget := cfg.get("refit_budget")) is not None:
                alphas, selection = budget["ridge"], {}
            else:
                with timed("ridge_tune", store=phase_seconds):
                    alphas, selection = _select_ridge(prepared, cfg, fold_source)
            with timed("ridge_fit", store=phase_seconds):
                ridge = _fit_ridge(prepared, cfg, alphas)
                ridge.selection_info = selection or None
                if not fit_without_score:
                    scores["ridge"] = score(ridge)
        clamp = cfg.get("nn_non_negative_targets")
        if cfg.get("train_lightgbm", False):
            with timed("lgbm_train", store=phase_seconds):
                lgbm = _fit_lightgbm(prepared, cfg, seed)
                if not fit_without_score:
                    scores["lgbm"] = score(lgbm, non_negative_targets=clamp)
        if not cv and cfg.get("train_tabpfn", False):
            with timed("tabpfn_train", store=phase_seconds):
                tabpfn = _build_tabpfn(targets, cfg, seed)
                tabpfn.fit(prepared.X_train, prepared.y_train, feature_names=feature_cols)
                scores["tabpfn"] = score(tabpfn, non_negative_targets=clamp)
        return ridge, lgbm, scores, alphas

    # Ordinary runs overlap independent branches. CV keeps the final fit sequential.
    model = scaler = history = attention = attn_scaler = attn_history = None
    attn_columns = ()
    outputs = dict.fromkeys(("ridge", "nn", "attn_nn", "lgbm", "tabpfn"), (None, None))
    with (
        timed("train_models_total", store=phase_seconds),
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="cpu-branch")
        if not cv
        else nullcontext() as executor,
    ):
        if cv:
            ridge, lgbm, scores, alphas = fit_cpu()
        else:
            future = executor.submit(copy_context().run, fit_cpu)
        if cv or cfg.get("train_base_nn", True):
            with timed("nn_train", store=phase_seconds):
                model, scaler, preds, metrics, history = _train_nn(model_data, cfg, seed)
                outputs["nn"] = preds, metrics
        if cfg.get("train_attention_nn", False):
            with timed("attn_nn_train", store=phase_seconds):
                attention, attn_scaler, preds, metrics, attn_history, attn_columns = (
                    _train_attention_holdout(pos, cfg, seed, model_data, frames)
                )
                outputs["attn_nn"] = preds, metrics
        if not cv:
            ridge, lgbm, scores, alphas = future.result()
    outputs.update(scores)
    models = {"ridge": ridge, "nn": model, "attn_nn": attention, "lgbm": lgbm}
    if fit_without_score:
        result = {
            "history": history,
            "attn_history": attn_history,
            "phase_seconds": phase_seconds,
            "per_target_preds": {},
        }
    else:
        result = _report_predictions(
            pos,
            cfg,
            report_test,
            outputs,
            baseline_preds,
            baseline_metrics,
            cv=cv,
            phase_seconds=phase_seconds,
        )
        result.update(
            ridge_selection=getattr(ridge, "selection_info", None),
            history=history,
            cohorts=_reporting_cohorts(pos, report_test, prior_frames=(prepared.train, prior)),
        )
        if cv:
            result.update(cv_metrics=cv_metrics, best_cv_alphas=alphas)
        else:
            result["phase_seconds"] = phase_seconds
        if attention is not None:
            result["attn_history"] = attn_history
        if lgbm is not None or not cv:
            result["lgbm_selection"] = getattr(lgbm, "selection_info", None)

    full = "sim_results" in result
    branch = cfg.get("_artifact_branch")
    bundle_ids = {}
    if (
        full
        or branch in {"cpu", "nn"}
        or cfg.get("train_refit_policy", {}).get("role") == "forward"
    ):
        if branch == "cpu" and ridge is None:
            raise RuntimeError("CPU split branch did not train Ridge artifacts")
        if branch == "nn" and (model is None or scaler is None):
            raise RuntimeError("NN split branch did not train base NN artifacts")
        with timed("save_artifacts", store=phase_seconds):
            bundle_ids = context.emit_artifacts(
                lambda: save_artifacts(
                    output_dir,
                    pos,
                    cfg,
                    prepared,
                    models,
                    {"nn": scaler, "attn_nn": attn_scaler},
                    attn_columns,
                )
            )
    if full:
        with timed("figures", store=phase_seconds):
            context.emit_report(
                lambda: save_figures(
                    output_dir,
                    pos,
                    targets,
                    feature_cols,
                    models,
                    history,
                    result["sim_results"],
                    prepared.y_test,
                    outputs["nn"][0],
                    None if cv else attn_history,
                )
            )
        print(f"\n{pos} pipeline complete. Outputs saved to {output_dir}/")
    return training_result(result, cfg, prepared, models, context, bundle_ids)


@training_entrypoint
def run_cv_pipeline(position, cfg, full_df=None, test_df=None, seed=42, *, context=None):
    """Run expanding-window cross-validation, then final holdout evaluation.

    Each expanding fold selects its own Ridge alphas. NN and LightGBM use
    their validation fold for early stopping and report diagnostic metrics.
    The final fit follows the ordinary train/validation/test contract.

    Args:
        position: Position abbreviation (e.g. "QB")
        cfg: Position config dict (same as run_pipeline)
        full_df: Combined DataFrame containing all seasons (train + val).
                 If None, loads train + val from disk and concatenates.
        test_df: Holdout test DataFrame. If None, loads from disk.
        seed: Random seed
    """
    seed_everything(seed)

    pos = position
    targets = cfg["targets"]
    splits_dir = context.splits_dir

    # --- Load data ---
    if full_df is None:
        print("Loading splits from disk and combining for CV...")
        train_df = read_split(f"{splits_dir}/train.parquet")
        val_df = read_split(f"{splits_dir}/val.parquet")
        full_df = pd.concat([train_df, val_df], ignore_index=True)
    if test_df is None:
        test_df = read_split(f"{splits_dir}/test.parquet")

    # --- Generate CV folds ---
    print(f"\n{'=' * 60}")
    print(f"  {pos} Expanding-Window Cross-Validation")
    print(f"{'=' * 60}")
    folds = expanding_window_folds(full_df)

    fold_metrics = {"ridge": [], "nn": []}
    if cfg.get("train_lightgbm", False):
        fold_metrics["lgbm"] = []

    for fold_idx, fold_train_df, fold_val_df in folds:
        print(f"\n--- Fold {fold_idx + 1} ---")
        seed_everything(seed)
        fold = _prepare_position_data(position, cfg, fold_train_df, fold_val_df)
        source = LinearFoldSource(position, cfg, fold_train_df, _prepare_position_data)
        alphas, _ = _select_ridge(fold, cfg, source)
        ridge = _fit_ridge(fold, cfg, alphas)
        fold_metrics["ridge"].append(_recipe_metrics(cfg, fold.y_val, ridge.predict(fold.X_val)))
        _, _, _, metrics, _ = _train_nn(fold, cfg, seed, validation=True)
        fold_metrics["nn"].append(metrics)
        if "lgbm" in fold_metrics:
            lgbm = _fit_lightgbm(fold, cfg, seed)
            preds = lgbm.predict(
                fold.X_val, non_negative_targets=cfg.get("nn_non_negative_targets")
            )
            fold_metrics["lgbm"].append(_recipe_metrics(cfg, fold.y_val, preds))

    print(f"\n{pos} Cross-Validation Results ({len(folds)} folds)")
    cv_metrics = {family: {} for family in fold_metrics}
    for model_name, fold_metrics_list in fold_metrics.items():
        for key in ["total"] + targets:
            summary = {}
            for metric in ("rmse", "mae", "r2"):
                values = [fm[key][metric] for fm in fold_metrics_list]
                summary[f"{metric}_mean"] = np.mean(values)
                summary[f"{metric}_std"] = np.std(values)
                summary[f"{metric}_per_fold"] = values
            cv_metrics[model_name][key] = summary

    print(
        f"\n{'Model':<12} {'RMSE (mean +/- std)':>22} "
        f"{'MAE (mean +/- std)':>22} {'R2 (mean +/- std)':>22}"
    )
    print("-" * 81)
    for model_name in cv_metrics:
        m = cv_metrics[model_name]["total"]
        print(
            f"{model_name.upper():<12} {m['rmse_mean']:>8.3f} +/- {m['rmse_std']:<8.3f} "
            f"{m['mae_mean']:>8.3f} +/- {m['mae_std']:<8.3f} "
            f"{m['r2_mean']:>8.3f} +/- {m['r2_std']:<8.3f}"
        )

    frames = (
        full_df[full_df["season"].isin(TRAIN_SEASONS)].copy(),
        full_df[full_df["season"].isin(VAL_SEASONS)].copy(),
        test_df,
    )
    prepared = _prepare_position_data(position, cfg, *frames)
    return _fit_holdout(
        position,
        cfg,
        prepared,
        frames,
        seed,
        context,
        cv_metrics=cv_metrics,
        fold_source=LinearFoldSource(position, cfg, frames[0], _prepare_position_data),
    )
