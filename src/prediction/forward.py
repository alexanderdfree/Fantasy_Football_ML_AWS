"""Opt-in offline upcoming forecasts from a separately built forward run."""

from __future__ import annotations

import json
import os
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from src.contracts.api import POSITIONS, SERVED_MODEL
from src.prediction.bundle import digest

_pinned = ContextVar("forward_manifest")


def pin_forward_manifest(builder):
    """Bind all six model lookups and the rebuild signature to one generation."""

    @wraps(builder)
    def build(*args, **kwargs):
        token = _pinned.set(_manifest())
        try:
            return builder(*args, **kwargs)
        finally:
            _pinned.reset(token)

    return build


def _manifest():
    try:
        return _pinned.get()
    except LookupError:
        pass
    name = os.getenv("FF_FORWARD_MANIFEST")
    if not name:
        return None
    path = Path(name).resolve()
    doc = json.loads(path.read_text())
    if (
        doc.get("phase") != "forward"
        or not doc.get("frozen_id")
        or doc.get("complete") is not True
        or len(doc["artifacts"]) != len(POSITIONS)
        or {a["position"] for a in doc["artifacts"]} != set(POSITIONS)
        or doc["policy"]["served_models"] != SERVED_MODEL
    ):
        raise ValueError("Expected a complete forward campaign with the current served models")
    return path.parent, doc


def forward_identity():
    manifest = _manifest()
    return digest(manifest[1]) if manifest else None


def live_spec(position, spec):
    """Resolve only operator-supplied offline artifacts, never an HTTP parameter."""
    manifest = _manifest()
    if manifest is None:
        return spec
    base, doc = manifest
    record = next(item for item in doc["artifacts"] if item["position"] == position)
    refit = record["refit"]
    directory = (Path(refit["output_dir"]) / "models").resolve()
    if (
        refit["role"] != "forward"
        or not directory.is_relative_to(base / "forward")
        or not record["bundles"].get(SERVED_MODEL[position])
    ):
        raise ValueError(f"Invalid forward artifacts for {position}")
    return {**spec, "model_dir": str(directory), "forward_bundles": record["bundles"]}


def check_forecast_scope(spec, bundles, test):
    """History rows can accompany the new slate but never be scored as forward results."""
    expected = spec.get("forward_bundles")
    if expected is not None and {k: b.bundle_id for k, b in bundles.items()} != expected:
        raise ValueError("Incomplete or changed forward model generation")
    for bundle in bundles.values():
        provenance = bundle.to_dict()["provenance"]
        forward = provenance.get("training_role") == "forward"
        if forward != (expected is not None):
            raise ValueError("Forward and historical model generations cannot be interchanged")
        if forward:
            if "_is_upcoming" not in test:
                raise ValueError("Forward models require a future slate")
            slate = test.loc[test["_is_upcoming"].eq(True), "season"]
            if (
                slate.empty
                or not slate.gt(max(provenance["fit_through"], provenance["validation_through"]))
                .fillna(False)
                .all()
            ):
                raise ValueError("Forecast season must follow model fitting and validation")
