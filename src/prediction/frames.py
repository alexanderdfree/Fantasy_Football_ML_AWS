"""Position frame preparation and prediction, independent of HTTP state."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import MIN_GAMES_PER_SEASON
from src.contracts.api import MODEL_SOURCES, SCORING_FORMATS
from src.contracts.serialization import _actual_col
from src.prediction.bundle import ModelBundle, bundled_families, canonical_json
from src.prediction.forward import check_forecast_scope
from src.prediction.predictor import Predictor
from src.shared.aggregate_targets import DST_TARGETS, K_TARGETS, TARGET_UNITS, aggregate_fn_for
from src.shared.comparison_truth import SOURCE_AVAILABLE
from src.shared.feature_build import build_position_features


@dataclass(frozen=True)
class PositionPredictions:
    frame: pd.DataFrame
    raw: dict[str, dict[str, np.ndarray]]
    totals: dict[str, dict[str, np.ndarray]]
    errors: dict[str, str]
    details: dict
    bundles: dict[str, ModelBundle]

    @property
    def bundle_ids(self):
        return {family: bundle.bundle_id for family, bundle in self.bundles.items()}


def reduced_special_teams(position, targets):
    """A component-only recipe cannot supply a full fantasy forecast."""
    canonical = {"K": K_TARGETS, "DST": DST_TARGETS}.get(position)
    return canonical is not None and not set(canonical).issubset(targets)


def score_formats(position, predictions, targets, *, legacy_signs=None):
    """Use the same fantasy scoring on fresh and cached raw predictions."""
    if legacy_signs is not None:
        value = sum(predictions[t] * legacy_signs.get(t, 1.0) for t in targets)
        return dict.fromkeys(SCORING_FORMATS, value)
    return {
        fmt: aggregate_fn_for(position, fmt, targets=targets)(predictions)
        for fmt in SCORING_FORMATS
    }


def prepare_position_frame(position, train, val, test, spec, *, fitted_state=None):
    train = spec["filter_fn"](train)
    val = spec["filter_fn"](val)
    test = spec["filter_fn"](test)
    if position not in {"K", "DST"}:
        train = spec["compute_targets_fn"](train)
        val = spec["compute_targets_fn"](val)
        test = spec["compute_targets_fn"](test)
    elif fitted_state is None or "native_context_fills" not in fitted_state:
        # Old bundles and bare weights predate persisted native context.
        # Reproduce the legacy historical-loader fill before training eligibility
        # and schedule merges. K's upcoming skeleton previously reached the
        # ordinary feature-mean fallback directly.
        if position == "K":
            from src.k.data import context_fills
        else:
            from src.dst.data import context_fills

        values = context_fills(train)
        train, val = train.fillna(values), val.fillna(values)
        if position == "K" and "_is_upcoming" in test:
            past = ~test["_is_upcoming"].eq(True)
            test.loc[past, list(values)] = test.loc[past, list(values)].fillna(values)
        else:
            test = test.fillna(values)
    full_train = train
    minimum = spec.get("min_games_per_season")
    if minimum is None:
        minimum = MIN_GAMES_PER_SEASON
    count = train.groupby(["player_id", "season"])["week"].transform("count")
    train = train[count >= minimum].copy()
    if "_practice_status_missing" in test:
        missing = test["_practice_status_missing"].eq(True)
        if missing.any():
            mean = (
                fitted_state.get("practice_status_mean")
                if fitted_state is not None
                else train["practice_status"].mean()
            )
            if pd.isna(mean):
                raise ValueError("Training data has no practice status for live imputation")
            test.loc[missing, "practice_status"] = mean
    columns = list(spec["get_feature_columns_fn"]())
    replay = {"fitted_state": fitted_state} if fitted_state is not None else {}
    train, val, test = build_position_features(
        train, val, test, spec, columns, full_train=full_train, **replay
    )
    return train, val, test, columns


def _model_errors(actual, predictions, key):
    """Score raw predictions before the snapshot rounds individual values."""
    actual = np.asarray(actual, dtype=float)
    scores = {}
    for family, values in predictions.items():
        if key not in values:
            continue
        residual = np.asarray(values[key], dtype=float) - actual
        residual = residual[np.isfinite(residual)]
        if residual.size:
            scores[f"{family}_rmse"] = round(float(np.sqrt(np.mean(residual**2))), 3)
            scores[f"{family}_mae"] = round(float(np.mean(np.abs(residual))), 3)
    return scores


def _details(frame, raw, totals, feature_count, targets, *, position=None, legacy_signs=None):
    reduced = reduced_special_teams(position, targets)
    if reduced and SOURCE_AVAILABLE in frame:
        # Never grade a training fill as an observed component.
        frame = frame.loc[:, frame.columns.intersection(targets)].where(
            frame[SOURCE_AVAILABLE].eq(True)
        )
    target_metrics = {}
    for target in targets:
        if target in frame:
            target_metrics[target] = {
                **_model_errors(frame[target], raw, target),
                "unit": TARGET_UNITS.get(target, ""),
            }
    total_metrics = {}
    if reduced:
        # Full fantasy points include omitted heads. Aggregate only the heads
        # shared by these predictions and their observed components.
        if targets and set(targets).issubset(frame.columns):
            observed = {t: frame[t].to_numpy(dtype=float, na_value=np.nan) for t in targets}
            valid = np.logical_and.reduce([np.isfinite(v) for v in observed.values()])
            actuals = score_formats(position, observed, targets, legacy_signs=legacy_signs)
            for scoring, actual in actuals.items():
                total_metrics[scoring] = _model_errors(
                    np.where(valid, actual, np.nan), totals, scoring
                )
    else:
        for scoring in SCORING_FORMATS:
            column = _actual_col(scoring)
            if column not in frame and "receptions" not in targets:
                # Only positions without a reception term are format invariant.
                column = "fantasy_points"
            if column in frame:
                total_metrics[scoring] = _model_errors(frame[column], totals, scoring)
    target_metrics["total"] = total_metrics.get("ppr", {})
    target_metrics["total_by_format"] = total_metrics
    return {
        "n_features": feature_count,
        "n_samples_test": len(frame),
        "target_metrics": target_metrics,
    }


def predict_position(
    position, train, val, test, spec, *, kicks=None, opponent_weekly=None, device=None
):
    """Apply all supported families, preserving explicit per-family failures."""
    loaded = {}
    errors = {}
    inventory = bundled_families(spec["model_dir"])
    for family in inventory if inventory is not None else MODEL_SOURCES:
        if (
            family == "attn_nn"
            and not (spec.get("train_attention_nn") and spec.get("attn_nn_file"))
            and inventory is None
        ):
            continue
        if family == "lgbm" and not spec.get("train_lightgbm") and inventory is None:
            continue
        try:
            loaded[family] = Predictor.from_bundle(
                spec["model_dir"], family, position=position, legacy_spec=spec, device=device
            )
        except Exception as exc:
            errors[f"{position}_{family}"] = repr(exc)
    # Bundled models share fitted preprocessing; reject an accidental mixture.
    bundles = {
        family: predictor.bundle
        for family, predictor in loaded.items()
        if predictor.bundle is not None
    }
    check_forecast_scope(spec, bundles, test)
    fitted_state = None
    preparation = dict(spec)
    if bundles:
        reference = next(iter(bundles.values())).to_dict()
        fitted_state = reference["preprocessing"]
        prep = reference["preparation"]
        preparation.update({k: v for k, v in prep.items() if k != "features"})
        preparation["targets"] = list(reference["inputs"]["targets"])
        preparation["get_feature_columns_fn"] = lambda: list(prep["features"])
        for family, bundle in bundles.items():
            document = bundle.to_dict()
            provenance_matches = all(
                document["provenance"].get(key) == reference["provenance"].get(key)
                for key in ("data_id", "dataset_id", "image_sha", "code_id")
            )
            if (
                not provenance_matches
                or document["inputs"]["targets"] != reference["inputs"]["targets"]
                or canonical_json(document["preprocessing"]) != canonical_json(fitted_state)
                or canonical_json(document["preparation"]) != canonical_json(prep)
            ):
                errors[f"{position}_{family}"] = (
                    "Model families have incompatible fitted preprocessing"
                )
                loaded.pop(family)
    elif inventory is None and position == "QB":
        # Pre-bundle QB weights were trained with the position-specific
        # columns alone in the imputer. Missing prior QBR then fell through
        # to zero. Never refit a different rating policy for those weights.
        from src.qb.features import fill_nans as qb_fill_nans
        from src.shared.feature_build import fill_nans_with_train_means

        if preparation.get("fill_nans_fn") is qb_fill_nans:
            preparation["fill_nans_fn"] = fill_nans_with_train_means
    _, _, prepared, features = prepare_position_frame(
        position, train, val, test, preparation, fitted_state=fitted_state
    )
    if opponent_weekly is None and spec.get("opp_attn_kind", "defense") == "defense":
        opponent_weekly = pd.concat([train, val, test], ignore_index=True)
    raw = {}
    totals = {}
    used_bundles = {}
    for family, predictor in loaded.items():
        try:
            inputs = predictor.inputs_from_frame(
                prepared, kicks=kicks, opponent_weekly=opponent_weekly
            )
            predictions = predictor.predict_raw(inputs)
            signs = spec.get("target_signs") if predictor.bundle is None else None
            scored = score_formats(
                position, predictions, predictor.schema.targets, legacy_signs=signs
            )
            raw[family] = predictions
            totals[family] = scored
            if predictor.bundle is not None:
                used_bundles[family] = predictor.bundle
        except Exception as exc:
            errors[f"{position}_{family}"] = repr(exc)
    return PositionPredictions(
        prepared,
        raw,
        totals,
        errors,
        _details(
            prepared,
            raw,
            totals,
            len(features),
            preparation["targets"],
            position=position,
            legacy_signs=None if bundles else spec.get("target_signs"),
        ),
        used_bundles,
    )
