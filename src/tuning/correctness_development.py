"""Paired numerical correctness checks using the existing historical Batch harness.

All fits use production settings, immutable inputs, and restored-weight scoring.
Metric regressions are reported; correctness and compatibility are merge gates.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import os
from functools import partial, wraps

import numpy as np
import pandas as pd

from src.artifacts.source import image_source_sha
from src.orchestration.datasets import DATA_RELEASE_FORMAT, require_id
from src.prediction.bundle import canonical_json
from src.shared.comparison_scoring import comparison_actuals, comparison_model_totals
from src.shared.evaluation_cohorts import regular_season_rows
from src.training.context import current_context

KEYS = ["player_id", "season", "week"]
FAMILIES = ("ridge", "nn", "attn_nn", "lgbm")
BASELINE_SHA = "0d3f8688beabae12c73145bd86bb913ba8c21085"
CANDIDATE_HEADS = {
    "1613": "f730b5c0fab30b45fdb3afa2abc52ed76f3b825e",
    "1608": "7f695e9a21220c9c0369dc2680b9dee209260fd4",
}
CANDIDATE_PRS = [1608, 1613]
ARMS = ("baseline", "precision", "mean", "combined")
STATE = {}


def release_identity(context):
    """Bind evidence to the split seal and raw marker installed by download_release."""
    from src.data.release import SEAL_NAME

    source = image_source_sha()
    if source != os.environ.get("FF_TRAIN_GIT_SHA"):
        raise ValueError("Observed training image differs from requested source")
    seal = (context.splits_dir / SEAL_NAME).read_bytes()
    release = hashlib.sha256(seal).hexdigest()
    raw = json.loads((context.raw_root / ".release.json").read_text())
    if (
        raw.get("release_id") != release
        or os.environ.get("FF_DATA_RELEASE") != release
        or os.environ.get("FF_DATASET_ID") != release
        or os.environ.get("FF_DATA_FORMAT") != DATA_RELEASE_FORMAT
    ):
        raise ValueError("Hydrated raw and split release must match the pinned dataset")
    producer = require_id(json.loads(seal).get("data_producer_sha256"), "producer fingerprint")
    return {"source_sha": source, "data_release": release, "data_producer_sha256": producer}


def install_native_origin(position):
    """Preserve native K/DST construction and K kick-history bindings.

    Defer native context imputation until the existing fold preparation boundary;
    slicing already-imputed production data would leak later seasons.
    """
    from src.shared import position_data

    native = position_data.provide_native_dataset
    original = getattr(native, "_audit_original", native)

    @wraps(original)
    def provider(pos, cfg, *, cross_validation=False):
        if cross_validation:
            raise ValueError("Development cells run one chronological fold, not nested CV")
        if pos != position:
            raise ValueError("Native provider differs from the assigned position")
        # The CV provider binds the fold-local fill and K history before slicing.
        dataset, bound_cfg = original(pos, cfg, cross_validation=True)
        frames = split_origin(dataset, STATE["origin"], position=position)
        STATE["frames"] = frames
        return frames, bound_cfg

    provider._audit_original = original
    position_data.provide_native_dataset = provider


def select_changes(arm):
    """Run the frozen main likelihood or the exact PR implementation per arm."""
    from src.shared import training
    from src.tuning import correctness_legacy_count

    for name in ("negbin2_log_prob", "ztnb2_log_prob", "ztp_log_prob"):
        current = getattr(training, name)
        candidate = getattr(current, "_correctness_candidate", current)
        original = getattr(correctness_legacy_count, name)
        original._correctness_candidate = candidate
        setattr(training, name, candidate if arm in {"precision", "combined"} else original)


def configured_position(config):
    """WR and TE share targets. Use the bound offense position or native filter."""
    from src.shared.position_data import filter_to_position

    fn = config.get("filter_fn")
    if isinstance(fn, partial) and fn.func is filter_to_position:
        pos = fn.keywords.get("pos_code")
        if pos in ("QB", "RB", "WR", "TE"):
            return pos
    for pos in ("K", "DST"):
        if fn is importlib.import_module(f"src.{pos.lower()}.data").filter_to_position:
            return pos
    raise ValueError(f"Unknown production position filter identity: {fn!r}")


def model_family(model):
    """The same MultiHeadTrainer now owns dense, flat and nested attention fits."""
    from src.shared.neural_net import (
        MultiHeadNet,
        MultiHeadNetWithHistory,
        MultiHeadNetWithNestedHistory,
    )

    if isinstance(model, (MultiHeadNetWithHistory, MultiHeadNetWithNestedHistory)):
        return "attn_nn"
    if isinstance(model, MultiHeadNet):
        return "nn"
    raise ValueError(f"Unrecognized production model: {type(model).__name__}")


def install_observer():
    """Observe restored native checkpoints without changing training trajectories."""
    from src.shared.training import MultiHeadTrainer

    original = getattr(MultiHeadTrainer.train, "_audit_original", MultiHeadTrainer.train)

    @wraps(original)
    def train(trainer, train_loader, val_loader, n_epochs):
        import torch

        from src.analysis.correctness_count_diagnostics import (
            error_summary,
            observed_likelihood_check,
        )

        history = original(trainer, train_loader, val_loader, n_epochs)
        predictions, truth = _validation_predictions(trainer, val_loader)
        selection = history["checkpoint_selection"]
        rescored = _checkpoint_metrics(predictions, truth, STATE["position"])
        selected_epoch = selection["epoch"]
        for metric in ("mae", "rmse"):
            expected = history[f"val_fantasy_{metric}_ppr"][selected_epoch - 1]
            if not np.isclose(rescored[metric], expected, rtol=2e-5, atol=2e-6):
                raise ValueError(f"Restored checkpoint does not independently reproduce {metric}")
        report = {
            "family": model_family(trainer.model),
            "device": str(trainer.device),
            "amp": bool(trainer._use_amp),
            "graph": trainer._graphed_step is not None,
            "checkpoint_selection": selection,
            "epochs_executed": len(history["val_selection_metric"]),
            "stop_reason": "budget"
            if len(history["val_selection_metric"]) == n_epochs
            else "patience",
            "restored_scores": rescored,
            "validation_errors": error_summary(predictions, truth),
        }
        if "receptions_value_mu" in predictions:
            mu = torch.tensor(predictions["receptions_value_mu"], dtype=torch.float64)
            alpha = (
                torch.tensor(predictions["receptions_value_log_alpha"], dtype=torch.float64)
                .exp()
                .clamp_min(1e-6)
            )
            conditional_mean = mu / -torch.expm1(-torch.log1p(alpha * mu) / alpha)
            predictions["receptions_corrected_conditional_mean"] = conditional_mean.numpy()
            predictions["receptions_gate_probability"] = torch.sigmoid(
                torch.tensor(predictions["receptions_gate_logit"], dtype=torch.float64)
            ).numpy()
            report["count_numerics"] = observed_likelihood_check(
                truth["receptions"],
                predictions["receptions_value_mu"],
                predictions["receptions_value_log_alpha"],
            )
            if (
                STATE["arm"] in {"precision", "combined"}
                and report["count_numerics"]["active_numerical_defect"]
            ):
                receipt = evidence("failed-count-check.json", canonical_json(report).encode())
                raise ValueError(f"Corrected count likelihood fails observed reference: {receipt}")
            check_reception_outputs(predictions, STATE["arm"])
        payload = io.BytesIO()
        np.savez_compressed(
            payload,
            **{f"prediction__{k}": v for k, v in predictions.items()},
            **{f"truth__{k}": v for k, v in truth.items()},
        )
        family = report["family"]
        report["validation_raw"] = evidence(f"{family}-validation.npz", payload.getvalue())
        checkpoint = io.BytesIO()
        restored = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
        STATE["restored"][family] = restored
        torch.save(restored, checkpoint)
        report["checkpoint"] = evidence(f"{family}-selected.pt", checkpoint.getvalue())
        STATE["trainers"].append(report)
        return history

    train._audit_original = original
    MultiHeadTrainer.train = train


def check_reception_outputs(predictions, arm):
    """Check the effective law on every validation row, independently of marker values."""
    corrected = arm in {"mean", "combined"}
    key = "receptions_value_conditional_mean"
    if (key in predictions) != corrected:
        raise ValueError("Unexpected reception conditional diagnostic for this arm")
    mean = predictions["receptions_value_mu"]
    if corrected:
        mean = predictions["receptions_corrected_conditional_mean"]
        np.testing.assert_allclose(predictions[key], mean, rtol=3e-5, atol=1e-6, equal_nan=False)
    expected = predictions["receptions_gate_probability"] * mean
    if not np.isfinite(expected).all():
        raise ValueError("Nonfinite independent reception expectation")
    np.testing.assert_allclose(
        predictions["receptions"], expected, rtol=3e-5, atol=1e-6, equal_nan=False
    )


def configure(config, *, arm):
    from src.training.context import RunContext
    from src.training.reuse import fresh_requested

    if not os.environ.get("AWS_BATCH_JOB_ID"):
        raise RuntimeError("All model fitting, including smoke cells, must run on AWS Batch")
    if os.environ.get("FF_AB_STACKED", "").lower() in {"1", "true", "yes"} or int(
        os.environ.get("FF_NN_FIXED_EPOCHS", "0") or 0
    ):
        raise ValueError("Development requires nonstacked production stopping")
    if os.environ.get("FF_AMP_DTYPE", "fp32") != "fp32":
        raise ValueError("Development requires production FP32 execution")
    if arm not in ARMS:
        raise ValueError(f"Unknown isolated arm: {arm}")
    origin = int(os.environ.get("FF_CORRECTNESS_ORIGIN", "2022"))
    if origin not in (2022, 2023):
        raise ValueError(
            "Freeze a qualifying candidate before any confirmation; this spec refuses 2024/25"
        )
    position = configured_position(config)
    if not fresh_requested() or os.environ.get("FF_FEATURE_CACHE_DISABLE") != "1":
        raise ValueError("Correctness comparisons require --fresh with the feature cache disabled")
    identity = release_identity(RunContext.defaults())
    STATE.clear()
    STATE.update(
        arm=arm, origin=origin, position=position, trainers=[], restored={}, identity=identity
    )
    select_changes(arm)
    config = dict(config, nn_correct_ztnb_mean=arm in {"mean", "combined"})
    install_observer()
    if position in {"K", "DST"}:
        install_native_origin(position)
    return config


def variants(*, native=False, controls=False):
    from src.tuning.ab_harness import Variant

    return [
        Variant(
            arm,
            cfg_mutator=partial(configure, arm=arm),
            frame_injector=None if native else origin_frames,
            expect_ridge_identical=None if arm == "baseline" else True,
        )
        for arm in (("baseline", "combined") if controls else ARMS)
    ]


def split_origin(frames, origin, *, position):
    from src.data.split import rolling_origin_folds

    if origin not in (2022, 2023):
        raise ValueError("Origin is outside the frozen repair protocol")
    full = pd.concat([f for f in frames if f is not None], ignore_index=True)
    if position == "DST":
        # The native provider selects REG schedules before constructing rows;
        # its team-level schema does not carry generic-player season_type.
        train = full[full.season.between(2013, origin - 2)].copy()
        val = full[full.season.eq(origin - 1)].copy()
        test = full[full.season.eq(origin)].copy()
    else:
        folds = rolling_origin_folds(
            full, test_seasons=[origin], min_train_season=2015 if position == "K" else 2013
        )
        _, train, val, test = folds[0]
    if any(f.empty for f in (train, val, test)):
        raise ValueError(f"Empty historical split for {position}/{origin}")
    return train, val, test


def origin_frames(train, val, test):
    frames = split_origin((train, val, test), STATE["origin"], position="skill")
    STATE["frames"] = frames
    return frames


def evidence(name, payload):
    """Content-addressed evidence cannot overwrite production artifacts."""
    import boto3
    from botocore.exceptions import ClientError

    context = current_context()
    if context is None or not os.environ.get("AWS_BATCH_JOB_ID"):
        raise RuntimeError("Repair evidence must come from an AWS Batch cell")
    prefix = os.environ.get("FF_AB_S3_PREFIX", "").strip("/")
    run = os.environ.get("FF_AB_RUN_ID", "")
    if not prefix.startswith("ab_runs/") or any(p in {"", ".", ".."} for p in prefix.split("/")):
        raise ValueError("Repair evidence requires an isolated ab_runs subdirectory")
    if not run or "/" in run or run in {".", ".."}:
        raise ValueError("Invalid repair run ID")
    digest = hashlib.sha256(payload).hexdigest()
    cell = f"{STATE['position']}-{STATE['arm']}-{context.seed}"
    key = f"{prefix}/{run}/evidence/{cell}/{digest}-{name}"
    bucket = os.environ["S3_BUCKET"]
    s3 = boto3.client("s3")
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=payload, IfNoneMatch="*")
    except ClientError as error:
        if error.response["Error"]["Code"] != "PreconditionFailed":
            raise
        existing = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        if hashlib.sha256(existing).hexdigest() != digest:
            raise ValueError("Existing content-addressed evidence is corrupt") from error
    return {"uri": f"s3://{bucket}/{key}", "sha256": digest, "bytes": len(payload)}


def _validation_predictions(trainer, loader):
    import torch

    predictions, truth = {}, {}
    # Iterating an ordinary DataLoader may consume its base RNG seed. Preserve
    # all RNG state so a diagnostic cannot change the next model's fit.
    devices = [torch.cuda.current_device()] if trainer.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        trainer.model.eval()
        for batch in loader:
            predicted, actual = trainer._forward_batch(batch)
            for name, values in predicted.items():
                predictions.setdefault(name, []).append(values.detach().float().cpu().numpy())
            for name, values in actual.items():
                truth.setdefault(name, []).append(values.detach().float().cpu().numpy())
    return (
        {k: np.concatenate(v) for k, v in predictions.items()},
        {k: np.concatenate(v) for k, v in truth.items()},
    )


def _checkpoint_metrics(predictions, truth, position):
    from src.shared.aggregate_targets import predictions_to_fantasy_points

    pred = np.asarray(predictions_to_fantasy_points(position, predictions, "ppr"), dtype=float)
    actual = np.asarray(predictions_to_fantasy_points(position, truth, "ppr"), dtype=float)
    error = pred - actual
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt(np.square(error).mean()))}


def prepared_hashes(prepared):
    hashes = {}
    for split in ("train", "val", "test"):
        frame = getattr(prepared, split)
        frame = frame[[c for c in frame if not c.startswith("pred_")]]
        schema = repr(list(zip(frame.columns, map(str, frame.dtypes), strict=True))).encode()
        hashes[split] = hashlib.sha256(
            schema + pd.util.hash_pandas_object(frame, index=True).values.tobytes()
        ).hexdigest()
        values = np.ascontiguousarray(getattr(prepared, f"X_{split}"))
        hashes[f"X_{split}"] = hashlib.sha256(
            str((values.shape, values.dtype)).encode() + values.tobytes()
        ).hexdigest()
        for target, values in getattr(prepared, f"y_{split}").items():
            values = np.ascontiguousarray(values)
            hashes[f"y_{split}/{target}"] = hashlib.sha256(
                str((values.shape, values.dtype)).encode() + values.tobytes()
            ).hexdigest()
    return hashes


def precise_cohorts(result, frame, position):
    """Recompute full precision on the canonical cohort memberships, verifying hashes."""
    from copy import deepcopy

    from src.shared.evaluation_cohorts import (
        _identity,
        build_cohorts,
        depth_chart_starters,
        elite_selection,
        load_reference,
        prior_season_importance,
        reference_selection,
    )

    context = current_context()
    prior_frames = (result.prepared.train, result.prepared.val)
    blocks = build_cohorts(
        position, frame, prior_frames=prior_frames, reference_dir=context.raw_root
    )
    blocks = deepcopy(blocks)
    df = comparison_model_totals(regular_season_rows(frame), position)
    df["player_id"] = df.player_id.astype(str)
    df["fantasy_points"] = comparison_actuals(df, position)
    df = df[df.fantasy_points.notna()].copy()
    df["prior_points"] = prior_season_importance(df, prior_frames, position)
    elite, _ = elite_selection(df, 24, "prior_points")
    # The NN input replaces unknown depth ranks with the training mean. Use
    # only observed pre-imputation ranks when determining starter status.
    if position not in {"K", "DST"}:
        original = result.recipe["filter_fn"](STATE["frames"][2])
        if "depth_chart_rank" in original:
            ranks = original.assign(player_id=original.player_id.astype(str)).set_index(KEYS)
            df["depth_chart_rank"] = (
                ranks["depth_chart_rank"].reindex(pd.MultiIndex.from_frame(df[KEYS])).to_numpy()
            )
        else:
            df = df.drop(columns="depth_chart_rank", errors="ignore")
    starters, depth = depth_chart_starters(df, position)
    blocks["weekly_depth_starters"] = {
        **depth,
        "models": {},
        "n": int(starters.sum()) if depth["status"] == "available" else None,
        "cohort_hash": _identity(df[starters]),
        "actual_basis": blocks["elite_top24"]["actual_basis"],
        "scoring_components": blocks["elite_top24"]["scoring_components"],
    }
    masks = {"elite_top24": elite, "weekly_depth_starters": starters}
    masks["weekly_reference_top24"], _ = reference_selection(
        position, df, load_reference(cache_dir=context.raw_root), 24
    )
    for name, mask in masks.items():
        block = blocks[name]
        if block["status"] != "available":
            continue
        subset = df[mask]
        if len(subset) != block["n"] or _identity(subset) != block["cohort_hash"]:
            raise ValueError(f"Full-precision evaluation changed canonical {name} membership")
        for family in FAMILIES:
            error = subset[f"pred_{family}_total"] - subset.fantasy_points
            error = error[np.isfinite(error)].to_numpy(dtype=float)
            if not len(error):
                raise ValueError(f"No finite protected-cohort errors for {family}")
            block["models"][family] = {
                "n": len(error),
                "mae": float(np.abs(error).mean()),
                "rmse": float(np.sqrt(np.square(error).mean())),
                "bias": float(error.mean()),
            }
    return blocks


def saved_versions(position, result, model_dir):
    """Require exact equality of every restored and serialized neural state tensor."""
    import torch

    from src.shared.artifact_integrity import unwrap_state_dict
    from src.shared.registry import get_inference_spec

    versions = {}
    spec = get_inference_spec(position)
    for family in ("nn", "attn_nn"):
        path = model_dir / spec[f"{family}_file"]
        saved, _ = unwrap_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        selected = STATE["restored"][family]
        if saved.keys() != selected.keys() or any(
            saved[key].dtype != value.dtype or not torch.equal(saved[key], value)
            for key, value in selected.items()
        ):
            raise ValueError(f"Saved {family} does not equal the selected checkpoint")
        if family == "attn_nn":
            versions = {k: v.item() for k, v in saved.items() if k.endswith("_ztnb_mean_version")}
    corrected = STATE["arm"] in {"mean", "combined"}
    cfg = result.recipe
    expected = {
        f"heads.{target}._ztnb_mean_version": int(
            corrected and cfg["head_losses"].get(target) == "hurdle_negbin"
        )
        for target in cfg.get("gated_targets", [])
    }
    if versions != expected:
        raise ValueError(f"Saved expectation versions differ for {position}/{STATE['arm']}")
    return versions


def inference_parity(result, position):
    from src.analysis.artifact_eval import build_test_df_from_artifacts

    context = current_context()
    frames = STATE["frames"]
    if position in {"K", "DST"}:
        module = importlib.import_module(f"src.{position.lower()}.data")
        # The native historical provider deliberately deferred these fills.
        # Replay the same fold-local values, never the production 2023 median.
        frames = tuple(
            module.impute_context_from_train(f, fit_on=result.prepared.train) for f in frames
        )
    replay = build_test_df_from_artifacts(
        position, *frames, model_dir=str(context.output_dir(position) / "models"), fresh=True
    )
    if replay.attrs.get("prediction_errors"):
        raise ValueError(f"Saved inference errors: {replay.attrs['prediction_errors']}")
    bundles = result.get("model_bundle_ids", {})
    if set(bundles) != set(FAMILIES) or bundles != replay.attrs.get("model_bundle_ids"):
        raise ValueError("Saved inference did not reconstruct this fit's model bundles")
    actual = result["test_df"].copy()
    for family, predictions in result["per_target_preds"].items():
        if predictions is not None:
            for target, values in predictions.items():
                actual[f"pred_{family}_{target}"] = values
    actual = actual.sort_values(KEYS).reset_index(drop=True)
    replay = replay.sort_values(KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual[KEYS], replay[KEYS], check_dtype=False)
    errors = {}
    for family in FAMILIES:
        for target in (*result.recipe["targets"], "total"):
            column = f"pred_{family}_{target}"
            a, b = actual[column].to_numpy(), replay[column].to_numpy()
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5, err_msg=column)
            errors[column] = float(np.max(np.abs(a - b)))
    return errors


def metric_fn(result, position):
    import torch

    from src.shared import training
    from src.tuning.ab_harness import default_metric_fn

    context = current_context()
    if context is None or position != STATE["position"]:
        raise ValueError("Repair result does not match its execution context")
    if STATE["identity"] != release_identity(context):
        raise ValueError("Source or release changed during the comparison")
    reuse = result.get("reuse", {})
    if (
        reuse.get("cache_hit") is not False
        or reuse.get("fresh_training") is not True
        or reuse.get("reason") != "fresh"
    ):
        raise ValueError("Cached model results cannot establish training behavior")
    trainers = STATE["trainers"]
    if len(trainers) != 2 or {t["family"] for t in trainers} != {"nn", "attn_nn"}:
        raise ValueError("Both production neural trainers must be observed")
    if any(
        t["amp"]
        or not t["device"].startswith("cuda")
        or t["graph"] != (not (position == "K" and t["family"] == "attn_nn"))
        for t in trainers
    ):
        raise ValueError("Repair evidence did not execute production FP32 CUDA graph policies")
    versions = saved_versions(position, result, context.output_dir(position) / "models")
    frame = regular_season_rows(result["test_df"]).copy()
    if set(frame.season.unique()) != {STATE["origin"]} or frame.duplicated(KEYS).any():
        raise ValueError("Wrong origin or duplicate player-weeks")
    for family, predictions in result["per_target_preds"].items():
        if predictions is not None:
            for target, values in predictions.items():
                frame[f"pred_{family}_{target}"] = values
    frame = comparison_model_totals(frame, position)
    frame["comparison_actual"] = comparison_actuals(frame, position)
    scored = frame[frame.comparison_actual.notna()].copy()
    scored["fantasy_points"] = scored["comparison_actual"]
    metrics = default_metric_fn({"test_df": scored}, position)
    for family in FAMILIES:
        if not np.isfinite(frame[f"pred_{family}_total"]).all():
            raise ValueError(
                f"Nonfinite {family} predictions cannot be excluded to improve metrics"
            )
        error = frame[f"pred_{family}_total"] - frame.comparison_actual
        valid = np.isfinite(error)
        if not valid.any():
            raise ValueError("No shared-component observations")
        metrics[f"all:{family}"] = {
            "mae": float(error[valid].abs().mean()),
            "rmse": float(np.sqrt(np.square(error[valid]).mean())),
            "n": int(valid.sum()),
        }
    cohorts = precise_cohorts(result, result["test_df"], position)
    if cohorts["elite_top24"]["status"] != "available":
        raise ValueError("Prior-season important-player cohort is unavailable")
    for name in (
        "elite_top24",
        "weekly_depth_starters",
        "weekly_reference_top24",
        "week1",
        "inheritor",
    ):
        block = cohorts.get(name, {})
        for family, values in block.get("models", {}).items():
            metrics[f"{name}:{family}"] = values
    rows = frame.sort_values(KEYS).reset_index(drop=True)
    metadata = {
        "schema": "count-correctness-integration/v1",
        "baseline_sha": BASELINE_SHA,
        "candidate_prs": CANDIDATE_PRS,
        "candidate_heads": CANDIDATE_HEADS,
        "ztnb_mean_versions": versions,
        "reuse": reuse,
        "saved_state_matches_restored": True,
        "saved_inference_fresh": True,
        "gate": "correctness_and_compatibility; metric_changes_reported",
        "probability_mean": "corrected" if STATE["arm"] in {"mean", "combined"} else "legacy",
        "position": position,
        "origin": STATE["origin"],
        "variant": STATE["arm"],
        "mode": "paired_historical_correctness",
        "count_likelihood_implementation": f"{training.ztnb2_log_prob.__module__}.{training.ztnb2_log_prob.__name__}",
        "seed": context.seed,
        **STATE["identity"],
        "batch_job_id": os.environ["AWS_BATCH_JOB_ID"],
        "gpu": torch.cuda.get_device_name(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "prepared_hashes": prepared_hashes(result.prepared),
        "execution": result.get("execution"),
        "cohorts": cohorts,
        "metrics": metrics,
        "trainers": STATE["trainers"],
        "rows": evidence("predictions.parquet", rows.to_parquet(index=False)),
        "inference_parity_passed": True,
        "inference_parity_max_absolute_error": inference_parity(result, position),
    }
    metadata["row_hash"] = hashlib.sha256(
        pd.util.hash_pandas_object(rows[KEYS], index=False).values.tobytes()
    ).hexdigest()
    metadata["truth_hash"] = hashlib.sha256(
        pd.util.hash_pandas_object(rows[[*KEYS, "comparison_actual"]], index=False).values.tobytes()
    ).hexdigest()
    receipt = evidence("manifest.json", canonical_json(metadata).encode())
    print(f"[repair-evidence] manifest_sha256={receipt['sha256']}", flush=True)
    metrics["repair"] = {
        # The harness aggregates numeric metrics. Bind a Spot retry's completed
        # cell to exactly one manifest using eight lossless 32-bit words.
        **{f"manifest_sha256_{i}": int(receipt["sha256"][i * 8 : i * 8 + 8], 16) for i in range(8)},
        "origin": STATE["origin"],
        "trainer_count": len(STATE["trainers"]),
        "weekly_reference_available": int(
            cohorts["weekly_reference_top24"]["status"] == "available"
        ),
    }
    return metrics
