from types import SimpleNamespace

import pandas as pd
import pytest

from src.contracts.api import POSITIONS, SERVED_MODEL
from src.prediction.bundle import atomic_json
from src.prediction.forward import (
    check_forecast_scope,
    forward_identity,
    live_spec,
    pin_forward_manifest,
)

pytestmark = pytest.mark.unit


def test_forward_manifest_is_opt_in_and_preserves_historical_spec(tmp_path, monkeypatch):
    spec = {"model_dir": "historical"}
    monkeypatch.delenv("FF_FORWARD_MANIFEST", raising=False)
    assert live_spec("QB", spec) is spec and not forward_identity()
    manifest = tmp_path / "forward.json"
    artifacts = [
        {
            "position": pos,
            "refit": {"output_dir": str(tmp_path / "forward" / pos), "role": "forward"},
            "bundles": {SERVED_MODEL[pos]: pos},
        }
        for pos in POSITIONS
    ]
    doc = {
        "complete": True,
        "phase": "forward",
        "frozen_id": "locked",
        "artifacts": artifacts,
        "policy": {"served_models": SERVED_MODEL},
    }
    atomic_json(manifest, doc)
    monkeypatch.setenv("FF_FORWARD_MANIFEST", str(manifest))
    initial = forward_identity()
    selected = live_spec("QB", spec)
    assert selected["model_dir"] == str(tmp_path / "forward/QB/models")
    assert selected["forward_bundles"] == {"attn_nn": "QB"}
    assert spec == {"model_dir": "historical"}

    @pin_forward_manifest
    def swap():
        artifacts[0]["bundles"]["attn_nn"] = "new"
        atomic_json(manifest, doc)
        assert forward_identity() == initial
        assert live_spec("QB", spec) == selected

    swap()
    assert forward_identity() != initial
    artifacts.pop()
    atomic_json(manifest, doc)
    with pytest.raises(ValueError, match="complete"):
        live_spec("QB", spec)


def test_forward_models_reject_regression_replay_and_changed_generation():
    bundle = SimpleNamespace(
        bundle_id="abc",
        to_dict=lambda: {
            "provenance": {
                "training_role": "forward",
                "fit_through": 2025,
                "validation_through": 2025,
            }
        },
    )
    bundles = {"attn_nn": bundle}
    expected = {"forward_bundles": {"attn_nn": "abc"}}
    frame = pd.DataFrame({"season": [2025, 2026], "_is_upcoming": [False, True]})
    check_forecast_scope(expected, bundles, frame)
    with pytest.raises(ValueError, match="interchanged"):
        check_forecast_scope({}, bundles, frame)
    with pytest.raises(ValueError, match="generation"):
        check_forecast_scope(expected, {}, frame)
    with pytest.raises(ValueError, match="season"):
        check_forecast_scope(expected, bundles, frame.assign(_is_upcoming=True))
