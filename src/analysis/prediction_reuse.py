"""Cache raw predictions for a pinned model directory, never model selection."""

from __future__ import annotations

import logging
import pickle
import time
from dataclasses import replace
from pathlib import Path

from src.training.context import RunContext, current_context
from src.training.result_store import ResultStore, file_digest
from src.training.reuse import fresh_requested
from src.training.reuse_identity import (
    data_identity,
    digest,
    execution_identity,
    source_identity,
    stable,
)

LOG = logging.getLogger(__name__)


def predict_reusing(
    position, train, val, test, spec, *, kicks=None, opponent_weekly=None, device=None, fresh=False
):
    from src.prediction.frames import _details, predict_position, score_formats

    context = current_context() or RunContext.defaults()
    directory = Path(spec["model_dir"]).resolve()

    def identity():
        return {
            "schema": 2,
            "kind": "prediction",
            "position": position,
            # Check the weights themselves before reusing predictions. Two
            # equal-sized checkpoints can share inode and file timestamps.
            "models": {
                str(path.relative_to(directory)): file_digest(path)
                for path in sorted(directory.rglob("*"))
                if path.is_file()
            },
            "code": source_identity(position),
            "data": data_identity(context),
            "spec": stable({key: value for key, value in spec.items() if key != "model_dir"}),
            "frames": stable((train, val, test, kicks, opponent_weekly)),
            "execution": execution_identity(device),
        }

    before = None
    start = time.monotonic()
    try:
        before = identity()
        key = digest(before)
        store = ResultStore.configured()
        hit = None if fresh or fresh_requested() else store.lookup(key)
        if hit is not None:
            path, manifest = hit
            with (path / "prediction.pkl").open("rb") as stream:
                prediction = pickle.load(stream)
            if prediction.errors or identity() != before:
                raise ValueError("Incomplete or changed prediction generation")
            # Totals/metrics belong to this evaluation, never to a cached report.
            # predict_position requires identical ordered heads across bundles.
            # A saved experiment can differ from today's production registry.
            targets = (
                next(iter(prediction.bundles.values())).inputs.targets
                if prediction.bundles
                else spec["targets"]
            )
            signs = None if prediction.bundles else spec.get("target_signs")
            totals = {
                family: score_formats(position, raw, targets, legacy_signs=signs)
                for family, raw in prediction.raw.items()
            }
            details = _details(
                prediction.frame,
                prediction.raw,
                totals,
                prediction.details["n_features"],
                targets,
                position=position,
                legacy_signs=signs,
            )
            prediction = replace(prediction, totals=totals, details=details)
            prediction.frame.attrs["reuse"] = {
                "cache_hit": True,
                "reused_from": manifest["source_run_id"],
                "key": key,
                "lookup_seconds": time.monotonic() - start,
                "fresh_training": False,
            }
            return prediction
    except Exception as exc:
        LOG.warning("Prediction reuse unavailable for %s: %s", position, exc)
        before = None

    prediction = predict_position(
        position,
        train,
        val,
        test,
        spec,
        kicks=kicks,
        opponent_weekly=opponent_weekly,
        device=device,
    )
    prediction.frame.attrs["reuse"] = {
        "cache_hit": False,
        "fresh_training": False,
        "reason": "fresh" if fresh or fresh_requested() else ("miss" if before else "unavailable"),
    }
    if before is not None and not prediction.errors:
        try:
            if identity() != before:
                raise ValueError("Inputs or artifacts changed during inference")

            def writer(path):
                with (path / "prediction.pkl").open("wb") as stream:
                    pickle.dump(prediction, stream, protocol=5)

            store.publish(key, writer, source_run_id=digest(before["models"]), identity=before)
        except Exception as exc:
            LOG.warning("Prediction cache write skipped for %s: %s", position, exc)
    return prediction
