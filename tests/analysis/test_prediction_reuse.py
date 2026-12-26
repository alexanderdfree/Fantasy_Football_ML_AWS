import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.analysis.prediction_reuse import predict_reusing
from src.prediction.frames import PositionPredictions
from src.shared.aggregate_targets import predictions_to_fantasy_points
from src.shared.registry import get_inference_spec

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("entrypoint", "first_step", "args"),
    [
        ("artifact_eval._main", "artifact_eval._run", []),
        ("attn_weekly_accuracy.main", "attn_weekly_accuracy.collect", []),
        ("cohort_analysis.main", "cohort_analysis._report", ["--with-model-error"]),
        ("tier_expert_comparison.main", "tier_expert_comparison._run", []),
    ],
)
def test_fresh_cli_override_restores_environment_on_error(
    monkeypatch, entrypoint, first_step, args
):
    from importlib import import_module

    module, name = entrypoint.split(".")
    main = getattr(import_module(f"src.analysis.{module}"), name)
    monkeypatch.setenv("FF_FRESH", "0")
    monkeypatch.setattr(sys, "argv", [module, "--fresh", *args])

    def fail(*args, **kwargs):
        assert os.environ["FF_FRESH"] == "1"
        raise RuntimeError("analysis failed")

    monkeypatch.setattr(f"src.analysis.{first_step}", fail)
    with pytest.raises(RuntimeError, match="analysis failed"):
        main()
    assert os.environ["FF_FRESH"] == "0"


def test_fresh_cli_does_not_disable_reuse_for_following_invocations(monkeypatch):
    from src.analysis import artifact_eval
    from src.training.reuse import fresh_requested

    monkeypatch.delenv("FF_FRESH", raising=False)
    observed = []

    def run(args):
        observed.append(fresh_requested())

    monkeypatch.setattr(artifact_eval, "_run", run)
    artifact_eval._main(["--fresh", "--positions"])
    artifact_eval._main(["--positions"])
    assert observed == [True, False]
    assert "FF_FRESH" not in os.environ


@pytest.fixture
def local_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("FF_RESULT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("FF_RESULT_CACHE_BUCKET", "")
    monkeypatch.delenv("FF_FRESH", raising=False)
    monkeypatch.setattr(
        "src.analysis.prediction_reuse.execution_identity", lambda device=None: {"device": "cpu"}
    )
    monkeypatch.setattr(
        "src.analysis.prediction_reuse.data_identity", lambda context: "immutable-data"
    )
    # The spy mutates its call counter; numerical code identity is covered
    # separately, so this storage/re-scoring fixture has a stable implementation.
    monkeypatch.setattr(
        "src.analysis.prediction_reuse.source_identity", lambda position: "prediction-code"
    )
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    return model_dir


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_prediction_hit_rescores_raw_values_without_inference(position, local_cache, monkeypatch):
    model_dir = local_cache
    model_file = model_dir / "weights"
    model_file.write_text("generation-one")
    # An in-place checkpoint rewrite can share a filesystem clock tick.
    # Preserve that collision on platforms with finer timestamp precision.
    frozen = model_file.stat()
    cls = type(model_file)
    original = cls.stat

    def same_tick(path, *args, **kwargs):
        if path == model_file:
            return frozen
        return original(path, *args, **kwargs)

    monkeypatch.setattr(cls, "stat", same_tick)
    spec = {**get_inference_spec(position), "model_dir": str(model_dir)}
    raw = {target: np.array([1.0, 2.0, 3.0]) for target in spec["targets"]}
    frame = pd.DataFrame(raw)
    frame["fantasy_points"] = predictions_to_fantasy_points(position, raw)
    calls = []

    def predict(*args, **kwargs):
        calls.append(1)
        return PositionPredictions(
            frame.copy(),
            {"ridge": raw},
            {"ridge": {"ppr": np.zeros(3)}},
            {},
            {"n_features": 1},
            {
                "ridge": SimpleNamespace(
                    bundle_id="bundle", inputs=SimpleNamespace(targets=tuple(raw))
                )
            },
        )

    monkeypatch.setattr("src.prediction.frames.predict_position", predict)
    first = predict_reusing(position, frame, frame, frame, spec)
    assert not first.frame.attrs["reuse"]["cache_hit"]
    second = predict_reusing(position, frame, frame, frame, spec)
    assert calls == [1]
    assert second.bundle_ids == first.bundle_ids == {"ridge": "bundle"}
    assert second.frame.attrs["reuse"]["cache_hit"]
    assert second.details["target_metrics"]["total"]["ridge_rmse"] == 0
    for scoring in ("ppr", "half_ppr", "standard"):
        np.testing.assert_array_equal(
            second.totals["ridge"][scoring], predictions_to_fantasy_points(position, raw, scoring)
        )
    model_file.write_text("generation-two")
    updated = predict_reusing(position, frame, frame, frame, spec)
    assert not updated.frame.attrs["reuse"]["cache_hit"]
    predict_reusing(position, frame, frame, frame, spec, fresh=True)
    assert calls == [1, 1, 1]


@pytest.mark.parametrize("position,target,sign", [("K", "fg_misses", -1), ("DST", "def_sacks", 1)])
def test_reduced_bundle_uses_saved_heads_for_fresh_and_cached_inference(
    position, target, sign, local_cache, monkeypatch
):
    from unittest.mock import Mock

    from src.prediction import frames
    from src.prediction.bundle import InputSchema, ModelBundle, canonical_json, digest
    from src.prediction.predictor import Predictor
    from src.shared.comparison_truth import SOURCE_AVAILABLE

    spec = dict(get_inference_spec(position), model_dir=str(local_cache))
    schema = InputSchema(features=("signal",), targets=(target,))
    document = {
        "schema_version": 1,
        "scoring_version": 1,
        "family": "ridge",
        "position": position,
        "inputs": schema.to_dict(),
        "preparation": {"features": ["signal"]},
        "preprocessing": {},
        "provenance": {},
    }
    document["bundle_id"] = digest(document)
    bundle = ModelBundle(canonical_json(document))
    model = Mock()
    raw = {target: np.array([2.0, 3.0])}
    model.predict.return_value = raw
    predictor = Predictor(position, "ridge", schema, model, device="cpu", bundle=bundle)
    frame = pd.DataFrame(
        {
            "signal": [1.0, 2.0],
            target: [1.0, 100.0],
            "fantasy_points": [999.0, 999.0],
            SOURCE_AVAILABLE: [True, False],
        }
    )
    monkeypatch.setattr(frames, "bundled_families", lambda _: ("ridge",))
    monkeypatch.setattr(Predictor, "from_bundle", Mock(return_value=predictor))
    monkeypatch.setattr(
        frames, "prepare_position_frame", lambda *a, **k: (frame, frame, frame.copy(), ["signal"])
    )
    first = predict_reusing(position, frame, frame, frame, spec)
    second = predict_reusing(position, frame, frame, frame, spec)
    model.predict.assert_called_once()
    assert not first.errors and not first.frame.attrs["reuse"]["cache_hit"]
    assert second.frame.attrs["reuse"]["cache_hit"]
    assert first.details == second.details
    assert first.details["target_metrics"][target]["ridge_rmse"] == 1.0
    for scoring in frames.SCORING_FORMATS:
        expected = sign * raw[target]
        np.testing.assert_array_equal(predictor.score(raw, scoring), expected)
        for prediction in (first, second):
            np.testing.assert_array_equal(prediction.totals["ridge"][scoring], expected)
            metrics = prediction.details["target_metrics"]["total_by_format"][scoring]
            assert metrics == {"ridge_mae": 1.0, "ridge_rmse": 1.0}
    missing = frames._details(
        frame.drop(columns=target), first.raw, first.totals, 1, schema.targets, position=position
    )
    assert missing["target_metrics"]["total"] == {}


@pytest.mark.parametrize("position", ["RB", "K", "DST"])
def test_legacy_hit_matches_fresh_scoring_with_obsolete_adjustment(
    position, local_cache, monkeypatch
):
    from unittest.mock import Mock

    from src.prediction import frames
    from src.prediction.bundle import InputSchema
    from src.prediction.predictor import Predictor

    # A historical spec can still contain this retired field. Fresh inference
    # ignores it, so a cache hit must never apply it or sum the raw heads.
    def old_adjustment(frame):
        return frame["signal"] + 100

    spec = dict(
        get_inference_spec(position),
        model_dir=str(local_cache),
        compute_adjustment_fn=old_adjustment,
    )
    raw = {target: np.array([1.0, 2.0]) for target in spec["targets"]}
    frame = pd.DataFrame({"signal": [1.0, 2.0], "fantasy_points": [2.0, 4.0]})
    model = Mock()
    model.predict.return_value = raw
    schema = InputSchema.from_config(spec, ["signal"])
    predictor = Predictor(position, "ridge", schema, model, device="cpu")
    monkeypatch.setattr(frames, "MODEL_SOURCES", ("ridge",))
    monkeypatch.setattr(Predictor, "from_bundle", Mock(return_value=predictor))
    monkeypatch.setattr(
        frames, "prepare_position_frame", lambda *a, **k: (frame, frame, frame.copy(), ["signal"])
    )

    first = predict_reusing(position, frame, frame, frame, spec)
    second = predict_reusing(position, frame, frame, frame, spec)
    model.predict.assert_called_once()
    assert not first.errors and not first.frame.attrs["reuse"]["cache_hit"]
    assert second.frame.attrs["reuse"]["cache_hit"]
    for scoring in frames.SCORING_FORMATS:
        expected = predictions_to_fantasy_points(position, raw, scoring)
        np.testing.assert_array_equal(first.totals["ridge"][scoring], expected)
        np.testing.assert_array_equal(second.totals["ridge"][scoring], expected)
    assert first.details == second.details


def test_partial_predictions_are_never_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("FF_RESULT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("FF_RESULT_CACHE_BUCKET", "")
    monkeypatch.setattr(
        "src.analysis.prediction_reuse.execution_identity", lambda device=None: {"device": "cpu"}
    )
    monkeypatch.setattr("src.analysis.prediction_reuse.data_identity", lambda context: "data")
    calls = []
    frame = pd.DataFrame({"x": [1.0]})

    def predict(*args, **kwargs):
        calls.append(1)
        return PositionPredictions(frame.copy(), {}, {}, {"ridge": "missing"}, {}, {})

    monkeypatch.setattr("src.prediction.frames.predict_position", predict)
    spec = {"model_dir": str(tmp_path), "targets": ["x"]}
    for _ in range(2):
        result = predict_reusing("RB", frame, frame, frame, spec)
        assert result.errors
    assert calls == [1, 1]
