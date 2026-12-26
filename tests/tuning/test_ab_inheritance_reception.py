"""No-fit contracts for the eager expectation comparison observer."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from src.shared.comparison_scoring import scoring_components
from src.shared.evaluation_cohorts import REFERENCE_VERSION
from src.training.context import RunContext, use_context
from src.tuning import ab_inheritance_reception as spec

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def development_origin(monkeypatch):
    monkeypatch.setenv("FF_DEVELOPMENT_SEASON", "2022")


def test_batch_launcher_can_resolve_spec_without_training_dependencies():
    code = """
import sys
for name in ('torch', 'sklearn', 'pyarrow', 'lightgbm', 'optuna', 'scipy', 'nflreadpy', 'polars'):
    sys.modules[name] = None
from src.tuning.launch_ab import resolve_spec
resolved = resolve_spec('src.tuning.ab_inheritance_reception')
assert resolved.positions == ['RB', 'WR', 'TE']
assert list(resolved.variants) == ['legacy', 'expectation_only']
"""
    subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], check=True
    )


@pytest.mark.parametrize("position", ["QB", "K", "DST"])
def test_incompatible_positions_rejected_before_submission_or_fit(position):
    from src.tuning.launch_ab import resolve_spec

    with pytest.raises(ValueError, match="Unsupported positions"):
        resolve_spec(spec.__name__, positions=["WR", position])
    with pytest.raises(ValueError, match="requires a gated"):
        spec.legacy(dict(spec.get_config(position)))
    # Other experiments can still override their default grid.
    assert resolve_spec("src.tuning.ab_example", positions=[position]).positions == [position]


def test_saved_version_check_respects_poisson_target_override():
    config = dict(spec.get_config("RB"), poisson_targets=["receptions"])
    markers = {
        f"heads.{target}._ztnb_mean_version": torch.tensor(0) for target in config["gated_targets"]
    }
    spec._check_mean_versions(markers, config, "expectation_only")
    markers["heads.receptions._ztnb_mean_version"] = torch.tensor(1)
    with pytest.raises(AssertionError, match="expectation versions"):
        spec._check_mean_versions(markers, config, "expectation_only")


@pytest.mark.parametrize("options,jobs", [([], 1), (["-j", "2"], 2)])
def test_list_and_execution_agree_on_concurrency(tmp_path, monkeypatch, capsys, options, jobs):
    from src.tuning import ab_harness

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    monkeypatch.setenv("FF_AB_JOBS", "1")
    monkeypatch.delenv("FF_FIX_AB_OUTPUT", raising=False)
    monkeypatch.setattr("src.shared.utils.cuda_enabled", lambda: False)
    workers = []
    monkeypatch.setattr(ab_harness, "run_sequential", lambda *args: workers.append(1) or [])
    monkeypatch.setattr(
        ab_harness, "run_parallel", lambda spec, units, n, *args: workers.append(n) or []
    )
    args = ["--positions", "WR", "--seeds", "42", *options]
    assert spec.main([*args, "--list"]) == 0
    assert f"2 cells, -j {jobs}" in capsys.readouterr().out
    assert spec.main(args) == 0
    assert workers == [jobs]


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


@pytest.mark.parametrize(
    "device,slate_size,status",
    [("cpu", 0, "unavailable"), ("mps", 1, "partial"), ("cuda:0", 24, "available")],
)
def test_cached_fit_preserves_cell_identity_and_reloads_saved_models(
    tmp_path, monkeypatch, device, slate_size, status
):
    # A cache hit skips seed_everything. The process seed could be the previous
    # cell's, and a cached prediction cannot prove the copied models reload.
    context = RunContext(tmp_path / "outputs", tmp_path / "data", seed=123)
    monkeypatch.setattr(torch, "initial_seed", lambda: 42)
    monkeypatch.setenv("FF_DEVICE", device.split(":")[0])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: device != "mps")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: device == "mps")
    monkeypatch.setenv("FF_FIX_AB_OUTPUT", str(tmp_path / "evidence"))
    monkeypatch.setattr(spec, "_ARM", "legacy")
    frame = _certified_frame(12.5).assign(player_id="wr1", inherited_opportunity=1.0)
    for family in ("ridge", "nn", "attn_nn", "lgbm"):
        frame[f"pred_{family}_total"] = 11.0
    reference = pd.DataFrame(
        {
            "player_id": [f"wr{rank}" for rank in range(1, slate_size + 1)],
            "reference_rank": range(1, slate_size + 1),
            "reference_version": REFERENCE_VERSION,
            "season": 2022,
            "week": 1,
            "position": "WR",
        }
    )
    monkeypatch.setattr(spec, "load_reference", lambda **kwargs: reference)
    split = pd.concat(
        [frame.assign(season=year, season_type="REG") for year in range(2020, 2024)]
        + [frame.assign(season_type="POST")],
        ignore_index=True,
    )

    def read_training_only(path):
        assert path == context.splits_dir / "train.parquet"
        return split

    monkeypatch.setattr(pd, "read_parquet", read_training_only)
    model_dir = context.output_dir("WR") / "models"
    model_dir.mkdir(parents=True)
    markers = {
        f"heads.{target}._ztnb_mean_version": torch.tensor(0)
        for target in spec.get_config("WR")["gated_targets"]
    }
    torch.save(markers, model_dir / spec.get_inference_spec("WR")["attn_nn_file"])
    reload_options = []

    def reconstruct(position, train, val, test, **kwargs):
        # A reconstruction must see the same regular-season history as training.
        assert position == "WR"
        assert all(part.season_type.tolist() == ["REG"] for part in (train, val, test))
        assert [part.season.item() for part in (train, val, test)] == [2020, 2021, 2022]
        reload_options.append(kwargs)
        return frame.copy()

    monkeypatch.setattr("src.analysis.artifact_eval.build_test_df_from_artifacts", reconstruct)
    reuse = {"cache_hit": True, "reused_from": "original-fit", "fresh_training": False}
    cohorts = {"elite_top24": {"status": "unavailable", "reason": "prior_season_scores_missing"}}
    with use_context(context):
        result = {"test_df": frame, "reuse": reuse, "cohorts": cohorts}
        if device == "cuda:0":
            result["execution"] = {"device": device}
        metrics = spec.metric_fn(result, "WR")
    assert metrics["weekly_reference_top24"][status] == 1
    assert ("attn_nn_pregame24" in metrics) == (status == "available")
    assert reload_options == [
        {"model_dir": str(model_dir), "fresh": True, "device": torch.device(device)}
    ]
    files = tmp_path / "evidence"
    assert (files / "WR_legacy_123_2022.parquet").is_file()
    report = json.loads((files / "WR_legacy_123_2022.json").read_text())
    assert report["evaluation_split"] == {"role": "development", "season": 2022}
    assert report["reference"]["status"] == status
    assert report["seed"] == 123
    assert report["reuse"] == reuse
    assert report["cohorts"] == cohorts


def test_cuda_auto_mode_keeps_artifact_observer_eager(monkeypatch, tmp_path):
    from src.tuning import ab_harness

    monkeypatch.setattr("src.shared.utils.cuda_enabled", lambda: True)
    calls = []

    def record_units(resolved, units, data_dir, stacked_epochs):
        calls.extend(units)
        return []

    monkeypatch.setattr(ab_harness, "run_sequential", record_units)
    ab_harness.run_ab(spec, positions=["WR"], seeds=[42], data_dir=str(tmp_path), jobs=1)
    expected = ab_harness.resolve_spec(spec, positions=["WR"], seeds=[42])
    assert calls == ab_harness.build_cells(expected)
    with pytest.raises(ValueError, match="does not support stacked"):
        ab_harness.run_ab(
            spec,
            positions=["WR"],
            seeds=[42],
            data_dir=str(tmp_path),
            jobs=1,
            stacked_seeds=True,
        )
