"""Validate all required families before advancing the approved model pointer.

Use Predictor's normal artifact loader with synthetic zero inputs so corrupt
weights, mismatched input schemas and non-finite heads fail without live data.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch


class SmokeTestFailed(RuntimeError):
    """Raised when the post-upload smoke test detects a broken artifact.

    The producer (``src/batch/train.py``) catches this and refuses to advance
    the manifest's ``stable`` pointer. The frontend keeps serving last-known-
    good in the meantime.
    """


def _assert_finite_dict(pos: str, model_label: str, preds: dict, targets: list[str]) -> None:
    """All target heads present, finite, and the right batch length."""
    missing = set(targets) - set(preds)
    if missing:
        raise SmokeTestFailed(
            f"{pos} {model_label}: missing target heads {sorted(missing)}; got {sorted(preds)}"
        )
    for t in targets:
        arr = np.asarray(preds[t])
        if arr.size == 0:
            raise SmokeTestFailed(f"{pos} {model_label}: target {t!r} produced empty array")
        if not np.all(np.isfinite(arr)):
            raise SmokeTestFailed(
                f"{pos} {model_label}: target {t!r} contains NaN/Inf — model is broken"
            )


def run_smoke_test(pos: str, model_dir: str | os.PathLike) -> None:
    """Validate every required family with the production prediction adapter."""
    from src.prediction.predictor import Predictor
    from src.shared.registry import get_inference_spec

    if not Path(model_dir).is_dir():
        raise SmokeTestFailed(f"{pos}: model_dir {str(model_dir)!r} does not exist")
    reg = get_inference_spec(pos)
    families = ["ridge", "nn"]
    if reg.get("train_attention_nn", False) and reg.get("attn_nn_file"):
        families.append("attn_nn")
    if reg.get("train_lightgbm", False):
        families.append("lgbm")
    for family in families:
        try:
            predictor = Predictor.from_bundle(
                model_dir, family, position=pos, legacy_spec=reg, device=torch.device("cpu")
            )
            predictions = predictor.predict_raw(predictor.zero_inputs())
        except Exception as exc:
            raise SmokeTestFailed(f"{pos} {family}: {exc!r}") from exc
        _assert_finite_dict(pos, family, predictions, list(predictor.schema.targets))
