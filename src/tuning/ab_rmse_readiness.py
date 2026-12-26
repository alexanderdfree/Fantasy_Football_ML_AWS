"""Compare legacy selectors against unmodified production defaults on matched seeds.

Run from the repository root with a pinned data release under data/. Provide
a new absolute FF_RMSE_READINESS_OUTPUT directory for every invocation.
The CLI defaults to 36 fresh, unstacked cells. For a one-cell smoke run pass
--positions QB --seeds 42 --only baseline. Omit --only for one matched pair.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import statistics
import sys
import tempfile
from contextlib import contextmanager
from functools import wraps
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import MODELS
from src.evaluation.records import record_for_result
from src.prediction.bundle import canonical_json
from src.shared.comparison_scoring import (
    ACTUAL_BASIS,
    comparison_actuals,
    comparison_model_totals,
)
from src.shared.evaluation_cohorts import (
    KEYS,
    RAW_DEPTH_CHART_COLUMN,
    depth_chart_starters,
    reference_path,
    regular_season_rows,
)
from src.training.context import current_context
from src.training.result_store import file_digest
from src.tuning.ab_harness import Variant, ab_main
from src.tuning.development import development_split, require_origin_frames

POSITIONS = ["QB", "RB", "WR", "TE", "K", "DST"]
SEEDS = [42, 123, 7]
SUPPORTS_STACKED = False
BASELINE = "baseline"
DEFAULT = "ppr_rmse"
LEGACY = {
    "nn_selection_metric": "weighted_mae",
    "ridge_selection_metric": "raw_mae",
    "lgbm_selection_metric": "per_target",
}
EXPECTED = {key: "fantasy_rmse_ppr" for key in LEGACY}
FAMILIES = ("ridge", "nn", "attn_nn", "lgbm")
REQUIRED_COHORTS = (
    "all",
    "weekly_depth_starters",
    "elite_top24",
    "weekly_reference_top24",
    "seasonal_actual_top24",
    "weekly_actual_top24",
)
_CAPTURE_EVENTS = []
_ATTENTION_INPUTS = {}


def _array_hash(value):
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256(str((array.shape, str(array.dtype))).encode())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _record_inputs(split, arrays):
    if split in _ATTENTION_INPUTS:
        raise ValueError(f"Duplicate attention inputs for {split}")
    _ATTENTION_INPUTS[split] = [_array_hash(array) for array in arrays]


def _attention_hashes(recipe):
    # The loader and predict_numpy use the same positional array order.
    if recipe.get("attn_history_structure") == "nested":
        names = ["static", "kicks", "outer_mask", "inner_mask"]
        if recipe.get("attn_history_stats"):
            names.append("games")
    else:
        names = ["static", "games", "game_mask"]
        if recipe.get("opp_attn_history_stats"):
            names.extend(("opponent", "opponent_mask"))
    result = {}
    for split in ("train", "val", "test"):
        values = _ATTENTION_INPUTS.get(split, [])
        if len(values) != len(names):
            raise ValueError(f"Incomplete attention inputs for {split}: expected {names}")
        result[split] = dict(zip(names, values, strict=True))
    return result


@contextmanager
def _observe_capture():
    """Observe graph capture and the exact input arrays before CPU/CUDA transfer."""
    from src.shared import pipeline
    from src.shared.neural_net import (
        MultiHeadNet,
        MultiHeadNetWithHistory,
        MultiHeadNetWithNestedHistory,
    )
    from src.shared.training import MultiHeadTrainer
    from src.shared.utils import cuda_graph_full_enabled

    original = MultiHeadTrainer._maybe_graph_full_step
    loaders = pipeline.make_dataloaders
    predictors = {
        cls: cls.predict_numpy for cls in (MultiHeadNetWithHistory, MultiHeadNetWithNestedHistory)
    }

    @wraps(loaders)
    def observe_loaders(X_train, y_train_dict, X_val, y_val_dict, *args, **kwargs):
        # The dense NN receives one matrix. Attention receives an ordered tuple.
        if isinstance(X_train, tuple):
            _record_inputs("train", X_train)
            _record_inputs("val", X_val)
        return loaders(X_train, y_train_dict, X_val, y_val_dict, *args, **kwargs)

    def observe_predict(predict):
        @wraps(predict)
        def wrapped(*args, **kwargs):
            # Flat and nested heads place device before their optional inputs.
            bound = inspect.signature(predict).bind(*args, **kwargs)
            _record_inputs(
                "test",
                [
                    v
                    for k, v in bound.arguments.items()
                    if k not in {"self", "device"} and v is not None
                ],
            )
            return predict(*args, **kwargs)

        return wrapped

    def observed(trainer, loader):
        engaged = original(trainer, loader)
        model = getattr(trainer.model, "_orig_mod", trainer.model)
        _CAPTURE_EVENTS.append(
            {
                "family": "nn" if isinstance(model, MultiHeadNet) else "attn_nn",
                "model": type(model).__name__,
                "device": str(trainer.device),
                "enabled": trainer._allow_cuda_graph and cuda_graph_full_enabled(),
                "captured": bool(engaged and trainer._graphed_step is not None),
                "amp": bool(trainer._use_amp),
            }
        )
        return engaged

    MultiHeadTrainer._maybe_graph_full_step = observed
    try:
        pipeline.make_dataloaders = observe_loaders
        for cls, predict in predictors.items():
            cls.predict_numpy = observe_predict(predict)
        yield
    finally:
        MultiHeadTrainer._maybe_graph_full_step = original
        pipeline.make_dataloaders = loaders
        for cls, predict in predictors.items():
            cls.predict_numpy = predict


def _validate(config):
    _CAPTURE_EVENTS.clear()
    _ATTENTION_INPUTS.clear()
    if os.environ.get("FF_FORCE_DROPOUT_ZERO", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise ValueError("FF_FORCE_DROPOUT_ZERO changes production dropout")
    if os.environ.get("FF_NN_NORM", "").strip().lower() in {"layer", "ln", "layernorm"}:
        raise ValueError("FF_NN_NORM changes production normalization")
    if os.environ.get("FF_CUDA_GRAPH_RESTORE_BN", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise ValueError("FF_CUDA_GRAPH_RESTORE_BN changes production BatchNorm warmup")
    if os.environ.get("FF_AB_STACKED", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise ValueError("RMSE evidence requires nonstacked production fits")
    if int(os.environ.get("FF_NN_FIXED_EPOCHS", "0") or "0") > 0 or config.get("epoch_callback"):
        raise ValueError(
            "RMSE selection comparison requires active early stopping without tuning callbacks"
        )
    if any(config.get(key) != value for key, value in EXPECTED.items()):
        raise ValueError("Production defaults no longer match the expected PPR RMSE policy")


def baseline(config):
    _validate(config)
    return {**config, **LEGACY}


def ppr_rmse(config):
    _validate(config)
    return config


VARIANTS = [
    Variant(BASELINE, cfg_mutator=baseline, label="Legacy selectors"),
    Variant(DEFAULT, cfg_mutator=ppr_rmse, label="Production defaults"),
]


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _prepared_hashes(prepared):
    """Fingerprint actual transformed inputs independently of selector config."""
    hashes = {}
    for split in ("train", "val", "test"):
        frame = getattr(prepared, split)
        payload = pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
        schema = repr([(str(c), str(t)) for c, t in zip(frame.columns, frame.dtypes, strict=True)])
        hashes[f"{split}_frame"] = _sha256(schema.encode() + payload)
        hashes[f"X_{split}"] = _array_hash(getattr(prepared, f"X_{split}"))
        for target, values in (getattr(prepared, f"y_{split}") or {}).items():
            hashes[f"y_{split}/{target}"] = _array_hash(values)
    return hashes


def _identity_frame(frame):
    if any(key not in frame for key in KEYS) or frame[KEYS].isna().any().any():
        raise ValueError("Readiness rows require non-null player_id/season/week")
    frame = frame.copy()
    frame["player_id"] = frame.player_id.astype(str)
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate readiness player-week identities")
    return frame


def _rows(result, position):
    """Restore raw heads and read pre-imputation depth ranks for the eligible slate."""
    frame = result["test_df"].copy()
    targets = result.recipe["targets"]
    for family in FAMILIES:
        predictions = result["per_target_preds"][family]
        for target in targets:
            frame[f"pred_{family}_{target}"] = np.asarray(predictions[target])
    frame = _identity_frame(regular_season_rows(frame)).sort_values(KEYS).reset_index(drop=True)
    actual = comparison_actuals(frame, position)
    if "actual_projected_total" in frame:
        actual = actual.where(np.isfinite(frame["actual_projected_total"]))
    totals = comparison_model_totals(frame, position, rescore=True)
    cols = [*KEYS, *targets, *[f"pred_{f}_{t}" for f in FAMILIES for t in targets]]
    rows = frame[cols].copy()
    rows.attrs.clear()
    rows["comparison_actual"] = actual
    rows["comparison_available"] = np.isfinite(actual)
    for family in FAMILIES:
        rows[f"comparison_{family}"] = totals[f"pred_{family}_total"]
    if not np.isfinite(rows.filter(regex="^pred_").to_numpy(dtype=float)).all():
        raise ValueError("Readiness requires finite raw predictions")
    depth, _ = depth_chart_starters(frame, position)
    rows["weekly_depth_starters"] = depth & rows.comparison_available
    for column in [
        "is_returning_from_absence",
        "game_status",
        "inherited_opportunity",
        RAW_DEPTH_CHART_COLUMN,
    ]:
        if column in frame:
            rows[column] = frame[column]
    return rows


def _row_metrics(rows):
    metrics = {}
    for family, label in zip(FAMILIES, MODELS, strict=True):
        prediction = rows[f"comparison_{family}"]
        valid = rows.comparison_available & np.isfinite(prediction)
        error = prediction[valid].to_numpy() - rows.loc[valid, "comparison_actual"].to_numpy()
        if not len(error):
            raise ValueError(f"No comparable {family} observations")
        metrics[label] = {
            "n": len(error),
            "unavailable": int((~valid).sum()),
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt(np.square(error).mean())),
            "bias": float(error.mean()),
        }
    return metrics


def _finite(values):
    try:
        return bool(np.isfinite(np.asarray(values, dtype=float)).all())
    except (ValueError, TypeError):
        return False


def _cohort_evidence(cohorts):
    for name in REQUIRED_COHORTS:
        block = cohorts.get(name, {})
        # Some development years lack an archived reference, and depth
        # charts can have unknown ranks. Keep explicit coverage in both arms.
        if (
            name == "weekly_reference_top24"
            and block.get("status") == "unavailable"
            and block.get("reason")
        ):
            continue
        if block.get("status") not in {"available", "partial"} or not (block.get("n") or 0) > 0:
            raise ValueError(f"Required cohort has no available observations: {name}")
        for family in MODELS:
            metrics = block.get("models", {}).get(family, {})
            count_key = "n_weeks" if name == "weekly_actual_top24" else "n"
            value_keys = (
                ("hit_rate", "points_captured", "lineup_regret")
                if name == "weekly_actual_top24"
                else ("mae", "rmse", "bias")
            )
            if count_key == "n" and metrics.get("n") != block["n"]:
                raise ValueError(f"Unequal evaluation sample: {name}/{family}")
            if not (metrics.get(count_key) or 0) > 0 or not _finite(
                [metrics.get(key) for key in value_keys]
            ):
                raise ValueError(f"Required cohort lacks populated metrics: {name}/{family}")
    return cohorts


def _selection_evidence(result, arm):
    aligned = arm == DEFAULT
    recipe = result.recipe
    expected = EXPECTED if aligned else LEGACY
    if any(recipe.get(key) != value for key, value in expected.items()):
        raise ValueError("Resolved recipe does not contain the intended selection policies")
    evidence = {}
    for family, history_key in (("nn", "history"), ("attn_nn", "attn_history")):
        report = (result.get(history_key) or {}).get("checkpoint_selection") or {}
        curve = report.get("validation_curve") or []
        epoch = report.get("epoch")
        if (
            report.get("metric") != expected["nn_selection_metric"]
            or report.get("fixed_epochs")
            or not isinstance(epoch, int)
            or not 1 <= epoch <= len(curve)
            or not _finite(curve)
            or not _finite([report.get("score")])
            or report["score"] != curve[epoch - 1]
            or report["score"] != min(curve)
            or not _finite([report.get("validation_metrics", {}).get("val_fantasy_rmse_ppr")])
        ):
            raise ValueError(f"Missing or inconsistent selected-checkpoint evidence: {family}")
        if aligned and (
            report.get("scoring_format") != "ppr"
            or report["score"] != report["validation_metrics"]["val_fantasy_rmse_ppr"]
        ):
            raise ValueError(f"Checkpoint did not select PPR RMSE: {family}")
        evidence[family] = report
    ridge = result.models["ridge"]
    lgbm = result.models["lgbm"]

    special = set(recipe.get("two_stage_targets", {})) | set(
        recipe.get("classification_targets", {})
    )
    tuned = set(recipe["targets"]) - special
    alphas = ridge.selected_alphas()
    if set(alphas) != tuned or not _finite(list(alphas.values())):
        raise ValueError("Fitted Ridge has nonfinite selected alphas")
    if lgbm.selection_metric != expected["lgbm_selection_metric"]:
        raise ValueError("Fitted LightGBM did not use the intended selector")
    evidence["fitted_ridge_alphas"] = alphas
    evidence["fitted_lgbm_iterations"] = lgbm.tree_budget()
    if set(evidence["fitted_lgbm_iterations"]) != set(recipe["targets"]) or any(
        value <= 0 for value in evidence["fitted_lgbm_iterations"].values()
    ):
        raise ValueError("Fitted LightGBM lacks selected validation prefixes")
    for family, metric, count_key in (
        ("ridge", "mean_cv_fantasy_rmse_ppr", "n_folds"),
        ("lgbm", "fantasy_rmse_ppr", "n_validation_rows"),
    ):
        report = result.get(f"{family}_selection")
        if not aligned:
            if report:
                raise ValueError(f"Legacy {family} unexpectedly reports PPR selection")
            evidence[family] = None
            continue
        report = report or {}
        curve = report.get("score_history") or []
        if (
            report.get("metric") != metric
            or report.get("scoring_format") != "ppr"
            or not (report.get(count_key) or 0) > 0
            or not curve
            or not _finite(curve)
            or not _finite([report.get("score")])
        ):
            raise ValueError(f"Missing or inconsistent PPR selection evidence: {family}")
        if family == "ridge":
            if set(report.get("alphas", {})) != tuned or any(
                report["alphas"][t] != alphas[t] for t in tuned
            ):
                raise ValueError("Ridge selected alphas do not match fitted models")
        elif report.get("iterations") != evidence["fitted_lgbm_iterations"]:
            raise ValueError("LightGBM selected prefixes do not match fitted models")
        evidence[family] = report
    return evidence


def _output():
    root = Path(os.environ["FF_RMSE_READINESS_OUTPUT"])
    if not root.is_absolute():
        raise ValueError("FF_RMSE_READINESS_OUTPUT must be absolute")
    return root


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def metric_fn(result, position):
    context = current_context()
    if not context or result.get("reuse", {}).get("fresh_training") is not True:
        raise ValueError("Readiness requires a fresh harness cell")
    recipe = result.recipe
    arm = BASELINE if recipe["nn_selection_metric"] == LEGACY["nn_selection_metric"] else DEFAULT
    selection = _selection_evidence(result, arm)
    if len(_CAPTURE_EVENTS) != 2 or {event["family"] for event in _CAPTURE_EVENTS} != {
        "nn",
        "attn_nn",
    }:
        raise ValueError("Missing NN execution evidence. Run the standalone readiness CLI")
    if any(event["enabled"] and not event["captured"] for event in _CAPTURE_EVENTS):
        raise ValueError(f"Required CUDA full-step capture did not engage: {_CAPTURE_EVENTS}")

    prepared = result.prepared
    require_origin_frames((prepared.train, prepared.val, prepared.test), development_split())
    rows = _rows(result, position)
    cohorts = result["cohorts"]
    metrics = _row_metrics(rows)
    record = record_for_result(
        position,
        {
            **result,
            "test_df": rows,
            "actual_basis": ACTUAL_BASIS,
            "scoring": "ppr",
            "sample_basis": "regular_season",
            "run_id": result.run_id,
        },
        cohorts=cohorts,
        source_ids=MODELS,
        actual_columns=recipe["targets"],
        metric_definition="rmse_readiness",
        use_environment=True,
    )
    cell = _output() / f"{position}-{arm}-{context.seed}"
    payload = rows.to_parquet(index=False)
    _write(cell / "native.parquet", payload)
    truth = rows.drop(
        columns=[
            col
            for col in rows
            if col.startswith(("pred_", "comparison_"))
            and col not in {"comparison_actual", "comparison_available"}
        ]
    )
    reference = reference_path(cache_dir=context.raw_root)
    manifest = {
        "position": position,
        "evaluation_split": development_split(),
        "variant": arm,
        "seed": context.seed,
        "execution": result["execution"],
        "reuse": result["reuse"],
        "image_sha": os.environ.get("FF_TRAIN_GIT_SHA"),
        "data_release": os.environ.get("FF_DATA_RELEASE"),
        "prepared_data_id": result.prepared.data_id,
        "prepared_inputs_sha256": _prepared_hashes(result.prepared),
        "attention_inputs_sha256": _attention_hashes(recipe),
        "feature_columns": result.prepared.feature_columns,
        "input_sha256": {
            "development": file_digest(context.splits_dir / "train.parquet"),
            "archived_reference": file_digest(reference) if reference.is_file() else None,
        },
        "truth_sha256": _sha256(
            pd.util.hash_pandas_object(truth, index=False).to_numpy().tobytes()
        ),
        "rows_sha256": _sha256(payload),
        "n_rows": len(rows),
        "recipe": {key: value for key, value in recipe.items() if not callable(value)},
        "selection": selection,
        "capture": list(_CAPTURE_EVENTS),
        "metrics": metrics,
        "cohorts": cohorts,
        "evaluation_record": record.to_dict(),
    }
    _write(cell / "manifest.json", canonical_json(manifest).encode())
    print(f"[rmse-readiness] evidence {cell}", flush=True)
    _cohort_evidence(cohorts)
    return metrics


def _compare(base, current):
    """Refuse a delta until code, inputs, execution, truth and cohort identities match."""
    if (base["variant"], current["variant"]) != (BASELINE, DEFAULT):
        raise ValueError("Expected legacy and production selectors")
    for key in (
        "position",
        "seed",
        "evaluation_split",
        "image_sha",
        "data_release",
        "input_sha256",
        "feature_columns",
        "prepared_inputs_sha256",
        "attention_inputs_sha256",
        "truth_sha256",
        "capture",
    ):
        if base[key] != current[key]:
            raise ValueError(f"Unmatched readiness inputs: {key}")
    for key, excluded in (("recipe", LEGACY), ("execution", {"run_id"})):
        left, right = (
            {k: v for k, v in row[key].items() if k not in excluded} for row in (base, current)
        )
        if left != right:
            raise ValueError(f"Unmatched readiness inputs: {key}")
    if base["evaluation_record"]["cohorts"] != current["evaluation_record"]["cohorts"]:
        raise ValueError("Unmatched readiness cohorts")
    deltas = {}
    for name, block in base["cohorts"].items():
        if block["status"] == "unavailable" or not block.get("n"):
            continue
        other = current["cohorts"][name]
        for family in MODELS:
            before = block["models"].get(family, {})
            after = other["models"].get(family, {})
            if before.get("n") != after.get("n") or before.get("n_weeks") != after.get("n_weeks"):
                raise ValueError(f"Unmatched cohort sample: {name}/{family}")
            for metric in ("rmse", "mae", "bias", "hit_rate", "lineup_regret", "points_captured"):
                if before.get(metric) is not None and after.get(metric) is not None:
                    deltas[f"{name}/{family}/{metric}"] = after[metric] - before[metric]
    return deltas


def summary_fn(spec, results, sentinel):
    """Only publish aggregate paired changes for a complete, matched grid."""
    root = _output()
    summary = {}
    for position in spec.positions:
        rows = [r for r in results if r["position"] == position]
        if any(not r.get("ok") for r in rows) or len(rows) != len(spec.variants) * len(spec.seeds):
            summary[position] = {
                "status": "failed",
                "errors": [r.get("error") for r in rows if not r.get("ok")],
            }
            continue
        if DEFAULT not in spec.variants:
            summary[position] = {"status": "smoke_only"}
            continue
        pairs = {}
        coverage = {}
        for seed in spec.seeds:
            cells = []
            for arm in (BASELINE, DEFAULT):
                cell = root / f"{position}-{arm}-{seed}"
                data = json.loads((cell / "manifest.json").read_text())
                if (data["position"], data["variant"], data["seed"]) != (position, arm, seed):
                    raise ValueError(f"Unexpected cell identity: {cell}")
                if data["rows_sha256"] != file_digest(cell / "native.parquet"):
                    raise ValueError(f"Changed observations: {cell}")
                cells.append(data)
            pairs[seed] = _compare(*cells)
            coverage[seed] = {
                name: {
                    k: v
                    for k, v in block.items()
                    if k in ("status", "reason", "n", "n_weeks", "unknown_membership")
                }
                for name, block in cells[0]["cohorts"].items()
            }
        metrics = set.intersection(*(set(pair) for pair in pairs.values()))
        deltas = {}
        for metric in sorted(metrics):
            values = [pair[metric] for pair in pairs.values()]
            deltas[metric] = {
                "mean": statistics.fmean(values),
                "std": statistics.stdev(values) if len(values) > 1 else None,
            }
        summary[position] = {
            "status": "ok",
            "paired_seeds": spec.seeds,
            "coverage": coverage,
            "per_seed": pairs,
            "production_minus_legacy": deltas,
        }
    _write(
        root / "summary.json",
        canonical_json({"evaluation_split": development_split(), "positions": summary}).encode(),
    )
    return {
        pos: {"status": report["status"], "evidence": str(root / "summary.json")}
        for pos, report in summary.items()
    }


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    spec = "src.tuning.ab_rmse_readiness"
    options = ["--fresh", "--no-stacked-seeds", "--no-history", "--sequential", *args]
    if any(key in args for key in ("--list", "-h", "--help")):
        return ab_main(spec, options)
    root = _output()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Readiness evidence requires a new or empty directory")
    # --fresh prevents reads. Keep writes isolated from shared result stores.
    with tempfile.TemporaryDirectory(prefix="rmse-readiness-") as cache, _observe_capture():
        overrides = {"FF_RESULT_CACHE_DIR": cache, "FF_RESULT_CACHE_BUCKET": ""}
        previous = {k: os.environ.get(k) for k in overrides}
        os.environ.update(overrides)
        try:
            return ab_main(spec, options)
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


if __name__ == "__main__":
    # The harness imports the spec by name. Observe that same module's trainers.
    from src.tuning.ab_rmse_readiness import main as _main

    raise SystemExit(_main())
