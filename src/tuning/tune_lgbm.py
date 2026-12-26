"""Optuna-based hyperparameter tuning for LightGBM across positions.

Usage:
    python -m src.tuning.tune_lgbm QB                     # tune one position
    python -m src.tuning.tune_lgbm QB RB WR TE K DST      # tune all LGBM-enabled positions
    python -m src.tuning.tune_lgbm RB --n-trials 100      # more trials
    python -m src.tuning.tune_lgbm RB --timeout 3600      # time limit in seconds
    python -m src.tuning.tune_lgbm RB --seeds 42          # quick single-seed smoke run
    python -m src.tuning.tune_lgbm RB --print-best        # print best params from saved study
"""

import argparse
import contextlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from numbers import Real
from typing import NamedTuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

from src.data.split import rolling_origin_folds
from src.shared.evaluation import compute_ranking_metrics, compute_target_metrics
from src.shared.models import LightGBMMultiTarget
from src.shared.pipeline import _prepare_position_data, _reporting_frame, _reporting_scored
from src.shared.registry import get_config
from src.tuning import search_protocol
from src.tuning._execution import ensure_data_from_s3
from src.tuning.history import append_tuning_run

_DEFAULT_SEEDS = (42, 43, 44)
_OBJECTIVE_VERSION = "ppr_rmse_v1"
_OBJECTIVE_NAME = "mean_cv_ppr_rmse_across_folds_and_seeds"


# Seeded objective + local core-pool helpers
# ---------------------------------------------------------------------------


def _parse_seeds(raw: str) -> tuple[int, ...]:
    """Parse a comma/space separated seed list for multi-seed certainty."""
    parts = [part.strip() for part in raw.replace(",", " ").split() if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--seeds must contain at least one integer seed")

    seeds: list[int] = []
    for part in parts:
        try:
            seed = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"invalid seed {part!r}") from exc
        if seed < 0:
            raise argparse.ArgumentTypeError(f"seed must be non-negative, got {seed}")
        if seed in seeds:
            raise argparse.ArgumentTypeError(f"duplicate seed {seed}")
        seeds.append(seed)
    return tuple(seeds)


def _seed_key(seeds: tuple[int, ...]) -> str:
    return "s" + "-".join(str(seed) for seed in seeds)


def _study_name(pos: str, seeds: tuple[int, ...], version=_OBJECTIVE_VERSION) -> str:
    return f"lgbm_{version}_{_seed_key(seeds)}_{pos.lower()}"


def _study_db_path(pos: str, seeds: tuple[int, ...], version=_OBJECTIVE_VERSION) -> str:
    return f"tune_{_study_name(pos, seeds, version)}.db"


def _physical_core_ids() -> list[int]:
    """Use the benchmark runner's physical-core resolver."""
    from src.benchmarking.parallel_train import physical_cores

    return physical_cores()


@contextlib.contextmanager
def _lease_lgbm_cores(stage: str) -> Iterator[int | None]:
    """Lease LightGBM threads when a core pool is active; otherwise no-op."""
    try:
        from src.shared.core_pool import lease_cores
    except (AttributeError, ImportError):
        yield None
        return

    with lease_cores(stage, default=None) as n_jobs:
        yield n_jobs


class _TrialActivity:
    """Track active Optuna trial threads so the core-pool fair-share cap widens."""

    def __init__(self, set_active_count: Callable[[int], None]):
        self._set_active_count = set_active_count
        self._lock = threading.Lock()
        self._active = 0

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        with self._lock:
            self._active += 1
            self._set_active_count(self._active)
        try:
            yield
        finally:
            with self._lock:
                self._active = max(0, self._active - 1)
                self._set_active_count(max(1, self._active))


@contextlib.contextmanager
def _maybe_local_core_pool(
    n_jobs: int, disabled: bool
) -> Iterator[tuple[_TrialActivity | None, str]]:
    """Start a process-local core pool for parallel local LGBM trials when possible."""
    if disabled or n_jobs <= 1:
        _guard_lgbm_threads(n_jobs)
        yield None, "disabled" if disabled else "not needed"
        return

    tmpdir = tempfile.mkdtemp(prefix="ff-lgbm-tune-")
    try:
        from src.shared.core_pool import ENV_ADDR, ENV_POS, start_coordinator

        phys = _physical_core_ids()
        pool_addr, set_active_count, pool_stop = start_coordinator(phys, tmpdir)
    except Exception as exc:  # noqa: BLE001 - optimization fallback, not a hard dependency
        shutil.rmtree(tmpdir, ignore_errors=True)
        _guard_lgbm_threads(n_jobs)
        yield None, f"fallback: {exc!r}"
        return

    old_addr = os.environ.get(ENV_ADDR)
    old_pos = os.environ.get(ENV_POS)
    os.environ[ENV_ADDR] = pool_addr
    os.environ[ENV_POS] = "tune_lgbm"
    try:
        yield (
            _TrialActivity(set_active_count),
            f"enabled ({len(phys)} physical cores at {pool_addr})",
        )
    finally:
        if old_addr is None:
            os.environ.pop(ENV_ADDR, None)
        else:
            os.environ[ENV_ADDR] = old_addr
        if old_pos is None:
            os.environ.pop(ENV_POS, None)
        else:
            os.environ[ENV_POS] = old_pos
        pool_stop()
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# CV data preparation
# ---------------------------------------------------------------------------


class _SearchFold(NamedTuple):
    """Only matrix inputs survive across trials, never full player histories."""

    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: dict
    y_val: dict
    y_test: dict
    feature_columns: tuple[str, ...]


def _prepare_cv_folds(pos, cfg, origin=search_protocol.DEFAULT_ORIGIN):
    """Materialize the four inner folds once, before searching parameters."""
    print(f"Preparing development folds for {pos}, origin {origin}...")
    years = search_protocol.validation_years(origin, 4)
    frame, cfg = search_protocol.search_frame(pos, cfg, years[-1])
    folds = rolling_origin_folds(frame, test_seasons=years)
    targets = cfg["targets"]

    folds_data = []
    for _, train, stop, score in folds:
        prepared = _prepare_position_data(pos, cfg, train, stop, score)
        folds_data.append(
            _SearchFold(
                prepared.X_train,
                prepared.X_val,
                prepared.X_test,
                prepared.y_train,
                prepared.y_val,
                prepared.y_test,
                prepared.feature_columns,
            )
        )

    print(
        f"  {len(folds_data)} folds prepared, {len(folds_data[0].feature_columns)} features, "
        f"{len(targets)} targets: {targets}"
    )
    return folds_data, targets


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------


def _make_objective(
    folds_data,
    targets,
    lgbm_objective,
    seeds: tuple[int, ...] = _DEFAULT_SEEDS,
    trial_activity: _TrialActivity | None = None,
):
    """Return an Optuna objective function that evaluates LightGBM on CV folds.

    The fitting loss comes from cfg (regression/L2 for all current positions).
    For each inner score year S, select tree prefixes by PPR RMSE on S−1.
    Rank trials by errors on S, at latest T−2 for development origin T.
    """

    def objective(trial):
        ctx = trial_activity.active() if trial_activity is not None else contextlib.nullcontext()
        with ctx:
            # --- Sample hyperparameters ---
            use_max_depth = trial.suggest_categorical("use_max_depth", [True, False])
            max_depth = trial.suggest_int("max_depth", 3, 10) if use_max_depth else -1

            params = dict(
                num_leaves=trial.suggest_int("num_leaves", 8, 64),
                max_depth=max_depth,
                learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                n_estimators=trial.suggest_int("n_estimators", 300, 2000, step=100),
                min_child_samples=trial.suggest_int("min_child_samples", 10, 80),
                subsample=trial.suggest_float("subsample", 0.5, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
                reg_lambda=trial.suggest_float("reg_lambda", 0.01, 10.0, log=True),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                min_split_gain=trial.suggest_float("min_split_gain", 0.0, 0.5),
                objective=lgbm_objective,
            )

            # --- Evaluate across CV folds and seeds ---
            fold_rmses = []
            for fold_i, fold in enumerate(folds_data):
                seed_rmses = []
                for seed in seeds:
                    with _lease_lgbm_cores("tune_lgbm_cv") as leased_n_jobs:
                        model = LightGBMMultiTarget(
                            target_names=targets,
                            seed=seed,
                            n_jobs=leased_n_jobs,
                            selection_metric="fantasy_rmse_ppr",
                            **params,
                        )
                        model.fit(
                            fold.X_train,
                            fold.y_train,
                            fold.X_val,
                            fold.y_val,
                            feature_names=list(fold.feature_columns),
                        )

                    preds = model.predict(fold.X_test)
                    metrics = compute_target_metrics(fold.y_test, preds, targets)
                    seed_rmses.append(metrics["total"]["rmse"])

                fold_rmses.append(float(np.mean(seed_rmses)))

                # Report once per fold so pruning semantics stay fold-level.
                trial.report(float(np.mean(fold_rmses)), fold_i)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            return float(np.mean(fold_rmses))

    return objective


# ---------------------------------------------------------------------------
# Optional before/after comparison on the development season
# ---------------------------------------------------------------------------


def _mean_std(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(arr)) if len(arr) else float("nan"),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
    }


def _is_numeric_metric(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _numeric_metric_names(*metric_dicts: dict) -> tuple[str, ...]:
    return tuple(
        metric
        for metric, value in metric_dicts[0].items()
        if _is_numeric_metric(value)
        and all(_is_numeric_metric(metric_dict.get(metric)) for metric_dict in metric_dicts[1:])
    )


def _aggregate_metric_records(records: list[dict], key: str, metric_keys: list[str]) -> dict:
    out: dict[str, dict] = {}
    for metric_key in metric_keys:
        metrics = _numeric_metric_names(records[0][key][metric_key])
        out[metric_key] = {
            metric: _mean_std([float(record[key][metric_key][metric]) for record in records])
            for metric in metrics
        }
    return out


def _aggregate_ranking_records(records: list[dict], key: str) -> dict:
    metrics = records[0][key].keys()
    return {
        metric: _mean_std([float(record[key][metric]) for record in records]) for metric in metrics
    }


def _delta_metric_records(records: list[dict], metric_keys: list[str]) -> dict:
    out: dict[str, dict] = {}
    for metric_key in metric_keys:
        metrics = _numeric_metric_names(
            records[0]["new_metrics"][metric_key],
            records[0]["old_metrics"][metric_key],
        )
        out[metric_key] = {
            metric: _mean_std(
                [
                    float(record["new_metrics"][metric_key][metric])
                    - float(record["old_metrics"][metric_key][metric])
                    for record in records
                ]
            )
            for metric in metrics
        }
    return out


def _delta_ranking_records(records: list[dict]) -> dict:
    metrics = records[0]["new_ranking"].keys()
    return {
        metric: _mean_std(
            [
                float(record["new_ranking"][metric]) - float(record["old_ranking"][metric])
                for record in records
            ]
        )
        for metric in metrics
    }


def _fmt_mean_std(summary: dict[str, float]) -> str:
    return f"{summary['mean']:.3f}+/-{summary['std']:.3f}"


def _run_comparison(
    pos,
    cfg,
    best_params,
    seeds: tuple[int, ...] = _DEFAULT_SEEDS,
    *,
    origin=search_protocol.DEFAULT_ORIGIN,
):
    """Optional forward comparison of the finalist on a development year."""
    search_protocol.validate_origin(origin)
    print(f"{pos} development comparison ({origin}), seeds={list(seeds)}")
    frame, cfg = search_protocol.search_frame(pos, cfg, origin)
    [(_, train_df, val_df, test_df)] = rolling_origin_folds(frame, test_seasons=[origin])
    targets = cfg["targets"]

    prepared = _prepare_position_data(pos, cfg, train_df, val_df, test_df)
    feature_cols = list(prepared.feature_columns)

    # --- Old params (from config) ---
    old_params = {
        k.replace("lgbm_", ""): v
        for k, v in cfg.items()
        if k.startswith("lgbm_") and k != "lgbm_objective"
    }
    old_params["objective"] = cfg.get("lgbm_objective", "huber")
    # The loss family is fixed during tuning, so it is absent from trial.params.
    # Preserve it when rebuilding the tuned model for the development comparison.
    # Evaluate only the sampled hyperparameter changes. Both finalists use
    # the same configured production tree selector, even when it differs
    # from the inner search policy.
    new_params = {**old_params, **best_params}

    agg = cfg.get("aggregate_fn")

    def _total(preds):
        return agg(preds) if agg is not None else sum(preds[t] for t in targets)

    # Both models are ranked against the same shared-component truth (ADR-0024).
    report_test = _reporting_frame(
        prepared.test, {**cfg, "aggregate_fn": agg or _total}, prepared.y_test, position=pos
    )

    per_seed = []
    for seed in seeds:
        with _lease_lgbm_cores("tune_lgbm_compare") as leased_n_jobs:
            old_model = LightGBMMultiTarget(
                target_names=targets,
                seed=seed,
                n_jobs=leased_n_jobs,
                **old_params,
            )
            old_model.fit(
                prepared.X_train,
                prepared.y_train,
                prepared.X_val,
                prepared.y_val,
                feature_names=feature_cols,
            )
        old_preds = old_model.predict(prepared.X_test)
        old_metrics = compute_target_metrics(prepared.y_test, old_preds, targets)

        pos_test_old = report_test.copy()
        pos_test_old["pred_lgbm_total"] = _total(old_preds)
        for t in targets:
            pos_test_old[f"pred_lgbm_{t}"] = old_preds[t]
        old_ranking_raw = compute_ranking_metrics(
            _reporting_scored(pos_test_old, pos),
            pred_col="pred_lgbm_total",
            true_col="actual_projected_total",
        )
        old_ranking = {
            "hit_rate": old_ranking_raw["season_avg_hit_rate"],
            "spearman": old_ranking_raw["season_avg_spearman"],
        }

        with _lease_lgbm_cores("tune_lgbm_compare") as leased_n_jobs:
            new_model = LightGBMMultiTarget(
                target_names=targets,
                seed=seed,
                n_jobs=leased_n_jobs,
                **new_params,
            )
            new_model.fit(
                prepared.X_train,
                prepared.y_train,
                prepared.X_val,
                prepared.y_val,
                feature_names=feature_cols,
            )
        new_preds = new_model.predict(prepared.X_test)
        new_metrics = compute_target_metrics(prepared.y_test, new_preds, targets)

        pos_test_new = report_test.copy()
        pos_test_new["pred_lgbm_total"] = _total(new_preds)
        for t in targets:
            pos_test_new[f"pred_lgbm_{t}"] = new_preds[t]
        new_ranking_raw = compute_ranking_metrics(
            _reporting_scored(pos_test_new, pos),
            pred_col="pred_lgbm_total",
            true_col="actual_projected_total",
        )
        new_ranking = {
            "hit_rate": new_ranking_raw["season_avg_hit_rate"],
            "spearman": new_ranking_raw["season_avg_spearman"],
        }

        per_seed.append(
            {
                "seed": seed,
                "old_metrics": {k: v for k, v in old_metrics.items()},
                "new_metrics": {k: v for k, v in new_metrics.items()},
                "old_ranking": old_ranking,
                "new_ranking": new_ranking,
            }
        )

    metric_keys = ["total"] + targets
    aggregate = {
        "old_metrics": _aggregate_metric_records(per_seed, "old_metrics", metric_keys),
        "new_metrics": _aggregate_metric_records(per_seed, "new_metrics", metric_keys),
        "delta_metrics": _delta_metric_records(per_seed, metric_keys),
        "old_ranking": _aggregate_ranking_records(per_seed, "old_ranking"),
        "new_ranking": _aggregate_ranking_records(per_seed, "new_ranking"),
        "delta_ranking": _delta_ranking_records(per_seed),
    }

    # --- Print comparison ---
    print(
        f"\n{'Metric':<25} {'Old mean+/-std':>17} {'Tuned mean+/-std':>19} {'Delta mean+/-std':>19}"
    )
    print("-" * 82)

    for key in ["total"] + targets:
        label = key.replace("_", " ").title()
        print(
            f"  {label + ' RMSE':<23} "
            f"{_fmt_mean_std(aggregate['old_metrics'][key]['rmse']):>17} "
            f"{_fmt_mean_std(aggregate['new_metrics'][key]['rmse']):>19} "
            f"{_fmt_mean_std(aggregate['delta_metrics'][key]['rmse']):>19}"
        )
        print(
            f"  {label + ' MAE':<23} "
            f"{_fmt_mean_std(aggregate['old_metrics'][key]['mae']):>17} "
            f"{_fmt_mean_std(aggregate['new_metrics'][key]['mae']):>19} "
            f"{_fmt_mean_std(aggregate['delta_metrics'][key]['mae']):>19}"
        )

    print(
        f"  {'Total R2':<23} "
        f"{_fmt_mean_std(aggregate['old_metrics']['total']['r2']):>17} "
        f"{_fmt_mean_std(aggregate['new_metrics']['total']['r2']):>19} "
        f"{_fmt_mean_std(aggregate['delta_metrics']['total']['r2']):>19}"
    )
    print(
        f"  {'Top-12 Hit Rate':<23} "
        f"{_fmt_mean_std(aggregate['old_ranking']['hit_rate']):>17} "
        f"{_fmt_mean_std(aggregate['new_ranking']['hit_rate']):>19} "
        f"{_fmt_mean_std(aggregate['delta_ranking']['hit_rate']):>19}"
    )
    print(
        f"  {'Spearman rho':<23} "
        f"{_fmt_mean_std(aggregate['old_ranking']['spearman']):>17} "
        f"{_fmt_mean_std(aggregate['new_ranking']['spearman']):>19} "
        f"{_fmt_mean_std(aggregate['delta_ranking']['spearman']):>19}"
    )

    return {
        "seeds": list(seeds),
        "tree_selection": old_params.get("selection_metric", "per_target"),
        "development_season": origin,
        "per_seed": per_seed,
        "aggregate": aggregate,
        "old_metrics": aggregate["old_metrics"],
        "new_metrics": aggregate["new_metrics"],
        "old_ranking": aggregate["old_ranking"],
        "new_ranking": aggregate["new_ranking"],
    }


# ---------------------------------------------------------------------------
# Config file output
# ---------------------------------------------------------------------------


def _format_config_lines(pos, best_params):
    """Render LightGBM overrides for the position's PositionConfig."""
    param_keys = [
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "max_depth",
        "subsample",
        "colsample_bytree",
        "reg_lambda",
        "reg_alpha",
        "min_child_samples",
        "min_split_gain",
        "objective",
    ]

    lines = [
        f"# Tuned LightGBM params for {pos} — paste into "
        f"POSITION_CONFIG = PositionConfig(...) in src/{pos.lower()}/config.py"
    ]
    for param in param_keys:
        if param in best_params:
            val = best_params[param]
            if isinstance(val, str):
                lines.append(f'lgbm_{param}="{val}",')
            elif isinstance(val, float):
                lines.append(f"lgbm_{param}={val:.6g},")
            else:
                lines.append(f"lgbm_{param}={val},")
    return "\n".join(lines)


def _trial_to_params(trial):
    """Extract clean params dict from a completed Optuna trial."""
    p = trial.params.copy()
    if not p.pop("use_max_depth", True):
        p["max_depth"] = -1
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _default_n_jobs() -> int:
    """Default parallel-trial count: all CPU cores, capped at 16.

    LightGBM tuning is CPU-bound. Parallel local runs start the shared core-pool
    coordinator so each model fit leases a bounded thread count; if that pool is
    disabled/unavailable, ``_guard_lgbm_threads`` keeps each trial
    single-threaded. ``min(os.cpu_count(), 16)`` auto-scales down on small
    hosts and caps runaway on large servers. ``--n-jobs`` still overrides.
    """
    return min(os.cpu_count() or 1, 16)


def _guard_lgbm_threads(n_jobs: int) -> None:
    """Pin each LightGBM trial to a single thread when running >1 parallel trial.

    With the parallel default above, ``n_jobs`` trials each running multi-threaded
    LightGBM would stack into ``n_jobs x LGBM_N_JOBS`` threads (e.g. 16x16=256 on
    a 16-core box — catastrophic). Forcing one thread per trial keeps total
    threads == n_jobs. Uses ``setdefault`` so an ``LGBM_N_JOBS`` the caller set
    on purpose is still respected (matching how the project caps BLAS threads).
    """
    if n_jobs > 1:
        os.environ.setdefault("LGBM_N_JOBS", "1")


def main():
    parser = argparse.ArgumentParser(description="Tune LightGBM hyperparameters per position")
    parser.add_argument("positions", nargs="+", help="Positions to tune (QB, RB, WR, TE, K, DST)")
    parser.add_argument("--n-trials", type=int, default=50, help="Number of Optuna trials")
    parser.add_argument("--timeout", type=int, default=None, help="Timeout in seconds per position")
    parser.add_argument(
        "--seeds",
        type=_parse_seeds,
        default=_DEFAULT_SEEDS,
        help=(
            "Comma-separated LightGBM seeds to evaluate for each trial "
            f"(default: {','.join(str(s) for s in _DEFAULT_SEEDS)}). Use --seeds 42 "
            "for the old quick single-seed smoke shape."
        ),
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=_default_n_jobs(),
        help=(
            "Number of Optuna trials to run in parallel (thread-based; safe with "
            "the SQLite storage used here). Defaults to min(CPU count, 16), "
            "auto-scaled down on small hosts. Parallel local runs self-start a "
            "core pool and lease LightGBM thread counts per fit; if disabled or "
            "unavailable, LGBM_N_JOBS=1 is used as the fallback guard."
        ),
    )
    parser.add_argument(
        "--no-core-pool",
        action="store_true",
        help=(
            "Disable the local core-pool coordinator. With parallel trials this "
            "falls back to LGBM_N_JOBS=1 via the existing thread guard."
        ),
    )
    parser.add_argument(
        "--print-best",
        action="store_true",
        help="Print best params from saved study without running new trials",
    )
    search_protocol.add_origin_argument(parser)
    parser.add_argument(
        "--compare-development",
        action="store_true",
        help="Compare finalists on the development origin after tuning.",
    )
    args = parser.parse_args()
    search_protocol.validate_origin(args.origin)
    seeds = args.seeds

    # Pull splits + raw data from S3 when running in the container. No-op
    # locally if the files already exist.
    if not args.print_best:
        ensure_data_from_s3()

    try:
        dataset = search_protocol.dataset_identity()
    except FileNotFoundError:
        if not args.print_best:
            raise
        for pos in args.positions:
            print(f"No saved study for {pos}: specify FF_DATA_RELEASE or supply local inputs")
        return
    protocol = search_protocol.study_protocol(args.origin, dataset, folds=4, seeds=seeds)
    protocol["inner_stopping_seasons"] = [y - 1 for y in protocol["validation_seasons"]]
    version = search_protocol.study_version(_OBJECTIVE_VERSION, protocol)
    all_results = {}

    core_pool_ctx = (
        contextlib.nullcontext((None, "disabled"))
        if args.print_best
        else _maybe_local_core_pool(args.n_jobs, args.no_core_pool)
    )
    with core_pool_ctx as (trial_activity, core_pool_status):
        for pos in args.positions:
            pos = pos.upper()
            study_name = _study_name(pos, seeds, version)
            db_path = _study_db_path(pos, seeds, version)

            if args.print_best:
                # Load existing study and print
                try:
                    study = optuna.load_study(
                        study_name=study_name,
                        storage=f"sqlite:///{db_path}",
                    )
                    best = _trial_to_params(study.best_trial)
                    print(
                        f"\n{pos} best trial #{study.best_trial.number} "
                        f"(CV PPR RMSE = {study.best_value:.4f}, seeds={list(seeds)}):"
                    )
                    print(_format_config_lines(pos, best))
                except Exception as e:
                    print(f"No saved study for {pos}: {e}")
                continue

            cfg = get_config(pos.upper())
            t0 = time.time()

            # Prepare data once
            folds_data, targets = _prepare_cv_folds(pos, cfg, args.origin)

            # Create or resume study
            study = optuna.create_study(
                study_name=study_name,
                storage=f"sqlite:///{db_path}",
                load_if_exists=True,
                direction="minimize",
                # Optuna 5 enables both by default; preserve the existing study recipe.
                sampler=TPESampler(seed=42, multivariate=False, constant_liar=False),
                pruner=MedianPruner(n_startup_trials=10, n_warmup_steps=1),
            )

            lgbm_objective = cfg.get("lgbm_objective", "huber")
            objective = _make_objective(
                folds_data,
                targets,
                lgbm_objective,
                seeds=seeds,
                trial_activity=trial_activity,
            )

            print(f"\n{'=' * 70}")
            print(
                f"  Tuning {pos} LightGBM — {args.n_trials} trials "
                f"(objective={lgbm_objective}, seeds={list(seeds)})"
            )
            print(f"  Study: {study_name} ({db_path})")
            print(f"  Core pool: {core_pool_status}")
            print(f"{'=' * 70}")

            study.optimize(
                objective,
                n_trials=args.n_trials,
                timeout=args.timeout,
                show_progress_bar=True,
                n_jobs=args.n_jobs,
            )

            elapsed = time.time() - t0
            best = _trial_to_params(study.best_trial)

            print(f"\n{pos} tuning complete in {elapsed:.0f}s")
            print(f"  Best trial #{study.best_trial.number}: CV PPR RMSE = {study.best_value:.4f}")
            print(f"\n{_format_config_lines(pos, best)}")

            comparison = (
                _run_comparison(pos, cfg, best, seeds=seeds, origin=args.origin)
                if args.compare_development
                else None
            )
            all_results[pos] = {
                "search_protocol": protocol,
                "storage_version": version,
                "best_trial": study.best_trial.number,
                "best_cv_rmse": study.best_value,
                "scoring_format": "ppr",
                "selection_metric": "fantasy_rmse_ppr",
                "fitting_objective": lgbm_objective,
                "best_params": best,
                "n_trials": len(study.trials),
                "elapsed_seconds": round(elapsed, 1),
                "seeds": list(seeds),
                "seed_count": len(seeds),
                "objective": _OBJECTIVE_NAME,
                "comparison": comparison,
            }

    # Save results (atomic: tmp file then rename so a crash mid-write can't
    # leave tune_lgbm_results.json partially written).
    if all_results:
        results_path = "tune_lgbm_results.json"
        tmp = f"{results_path}.tmp"
        with open(tmp, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        os.replace(tmp, results_path)
        print(f"\nResults saved to {results_path}")

        # Upload to S3 + echo as a delimited stdout block so the results
        # survive a --rm container. The retune workflow downloads the JSON
        # from S3; operators paste the lowercase ``lgbm_*=...`` lines emitted
        # by ``_format_config_lines`` into the position's
        # ``PositionConfig(...)`` call (no auto-rewrite step exists).
        bucket = os.environ.get("S3_BUCKET")
        if bucket:
            import boto3

            s3 = boto3.client("s3")
            group = os.environ.get("FF_TUNE_RUN_ID")
            prefix = f"tune_lgbm/runs/{group}" if group else f"tune_lgbm/{version}"
            s3_key = f"{prefix}/tune_lgbm_results.json"
            s3.upload_file(results_path, bucket, s3_key)
            print(f"Uploaded results to s3://{bucket}/{s3_key}")

        print("\n==== BEST_PARAMS_JSON_START ====")
        print(json.dumps(all_results, indent=2, default=str))
        print("==== BEST_PARAMS_JSON_END ====")

        hist_path = append_tuning_run(
            "tune_lgbm",
            all_results,
            n_trials=args.n_trials,
            positions=list(all_results),
        )
        print(f"History entry: {hist_path}")


if __name__ == "__main__":
    main()
