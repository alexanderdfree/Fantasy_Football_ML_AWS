"""No-fit contracts for the eager expectation comparison observer."""

import json

import pandas as pd
import pytest
import torch

from src.shared.comparison_scoring import scoring_components
from src.shared.evaluation_cohorts import REFERENCE_VERSION
from src.training.context import RunContext, use_context
from src.tuning import ab_inheritance_reception as spec

pytestmark = pytest.mark.unit


def _certified_frame(total):
    frame = pd.DataFrame({target: [0.0] for target in scoring_components("WR")})
    frame["season"] = 2022
    frame["week"] = 1
    frame["actual_projected_total"] = total
    frame.attrs["actual_projected_total_metadata"] = {
        "basis": "configured_target_aggregation_v1",
        "targets": list(scoring_components("WR")),
        "scoring_format": "ppr",
    }
    return frame


def test_missing_certified_actuals_fail_before_scoring_zero_filled_targets(monkeypatch):
    monkeypatch.setattr(spec, "default_metric_fn", lambda *_: pytest.fail("scored missing truth"))
    with pytest.raises(ValueError, match="Shared actual components unavailable"):
        spec.metric_fn({"test_df": _certified_frame(float("nan"))}, "WR")


def test_certified_actuals_reach_metrics_instead_of_zero_filled_targets(monkeypatch):
    class Observed(Exception):
        pass

    def capture(result, position):
        assert position == "WR"
        assert result["test_df"].fantasy_points.tolist() == [12.5]
        raise Observed

    monkeypatch.setattr(spec, "default_metric_fn", capture)
    with pytest.raises(Observed):
        spec.metric_fn({"test_df": _certified_frame(12.5)}, "WR")


def test_cached_fit_preserves_cell_identity_and_reloads_saved_models(tmp_path, monkeypatch):
    # A cache hit skips seed_everything. The process seed could be the previous
    # cell's, and a cached prediction cannot prove the copied models reload.
    context = RunContext(tmp_path / "outputs", tmp_path / "data", seed=123)
    monkeypatch.setattr(torch, "initial_seed", lambda: 42)
    monkeypatch.setenv("FF_FIX_AB_OUTPUT", str(tmp_path / "evidence"))
    monkeypatch.setattr(spec, "_ARM", "legacy")
    frame = _certified_frame(12.5).assign(player_id="wr1", inherited_opportunity=1.0)
    for family in ("ridge", "nn", "attn_nn", "lgbm"):
        frame[f"pred_{family}_total"] = 11.0
    reference = frame.assign(position="WR", reference_rank=1, reference_version=REFERENCE_VERSION)
    monkeypatch.setattr(spec, "load_reference", lambda **kwargs: reference)
    split = pd.concat([frame.assign(season_type="REG"), frame.assign(season_type="POST")])
    monkeypatch.setattr(pd, "read_parquet", lambda path: split)
    model_dir = context.output_dir("WR") / "models"
    model_dir.mkdir(parents=True)
    # Only inspect the already encoded column to avoid fitting a fixture.
    monkeypatch.setattr(
        spec,
        "INFERENCE_REGISTRY",
        {
            "WR": {
                "get_feature_columns_fn": lambda: ["inherited_opportunity"],
                "attn_static_features": ["inherited_opportunity"],
                "attn_nn_file": "wr_attention_nn.pt",
            }
        },
    )
    monkeypatch.setattr(spec.joblib, "load", lambda _: None)
    monkeypatch.setattr(spec, "scale_and_clip", lambda _, array: array)
    markers = {
        f"heads.{target}._ztnb_mean_version": torch.tensor(0)
        for target in spec.get_config("WR")["gated_targets"]
    }
    torch.save(markers, model_dir / spec.INFERENCE_REGISTRY["WR"]["attn_nn_file"])
    reload_options = []

    def reconstruct(position, *splits, **kwargs):
        assert position == "WR" and len(splits) == 3
        assert all(part.season_type.tolist() == ["REG"] for part in splits)
        reload_options.append(kwargs)
        return frame.copy()

    monkeypatch.setattr(spec, "build_test_df_from_artifacts", reconstruct)
    reuse = {"cache_hit": True, "reused_from": "original-fit", "fresh_training": False}
    with use_context(context):
        spec.metric_fn({"test_df": frame, "reuse": reuse}, "WR")
    assert reload_options == [{"model_dir": str(model_dir), "fresh": True}]
    files = tmp_path / "evidence"
    assert (files / "WR_legacy_123.parquet").is_file()
    report = json.loads((files / "WR_legacy_123.json").read_text())
    assert report["seed"] == 123
    assert report["reuse"] == reuse


def test_cuda_auto_mode_keeps_artifact_observer_eager(monkeypatch, tmp_path):
    from src.tuning import ab_harness

    monkeypatch.setattr("src.shared.utils.cuda_enabled", lambda: True)
    calls = []

    def capture_units(resolved, units, data_dir, stacked_epochs):
        calls.extend(units)
        return []

    monkeypatch.setattr(ab_harness, "run_sequential", capture_units)
    ab_harness.run_ab(spec, positions=["WR"], seeds=[42], data_dir=str(tmp_path), jobs=1)
    assert calls == [ab_harness.Cell("WR", variant.name, 42) for variant in spec.VARIANTS]
    with pytest.raises(ValueError, match="does not support stacked"):
        ab_harness.run_ab(
            spec,
            positions=["WR"],
            seeds=[42],
            data_dir=str(tmp_path),
            jobs=1,
            stacked_seeds=True,
        )
