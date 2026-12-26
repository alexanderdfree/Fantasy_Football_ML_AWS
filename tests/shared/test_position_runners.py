"""Exercise all six CLI adapters at the real holdout and CV dispatch boundary."""

import importlib
import os
import runpy
import sys
from unittest.mock import Mock

import pandas as pd
import pytest

from src.config import TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.shared import pipeline
from src.shared.registry import ALL_POSITIONS

pytestmark = pytest.mark.unit


@pytest.fixture
def native_sources(monkeypatch):
    from src.dst import data as dst
    from src.k import data as kicker

    # Materialize the canonical configs before patching the provider functions.
    # Otherwise a first import here would retain a stub in the cached config.
    for code in ("k", "dst"):
        importlib.import_module(f"src.{code}.run_pipeline")
        monkeypatch.setattr(f"src.{code}.targets.compute_targets", lambda frame: frame)
        monkeypatch.setattr(f"src.{code}.features.compute_features", lambda frame: None)
    frame = pd.DataFrame(
        {
            "season": [TRAIN_SEASONS[-1], VAL_SEASONS[0], TEST_SEASONS[0]],
            "player_id": "P",
            "week": 1,
        }
    )
    load = Mock(return_value=frame)
    kicks = pd.DataFrame({"kick_distance": [33.0]})
    monkeypatch.setattr(dst, "build_data", load)
    monkeypatch.setattr(kicker, "load_data", load)
    monkeypatch.setattr(kicker, "load_kicks", Mock(return_value=kicks))
    return load, kicks


@pytest.mark.parametrize("position", ALL_POSITIONS)
@pytest.mark.parametrize("options", [[], ["--tiny"], ["--cv"]])
def test_cli_dispatch(monkeypatch, native_sources, position, options):
    runner = Mock()
    cv = "--cv" in options
    monkeypatch.setattr(pipeline, "run_cv_pipeline" if cv else "run_pipeline", runner)
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", *options])
    module = importlib.import_module(f"src.{position.lower()}.run_pipeline")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runpy.run_path(module.__file__, run_name="__main__")
    runner.assert_called_once()
    pos, cfg, *frames, seed = runner.call_args.args
    assert pos == position and seed == 42
    assert cfg["targets"] == module.CONFIG["targets"]
    if "--tiny" in options:
        assert cfg["nn_epochs"] == 1
        assert not cfg["train_attention_nn"] and not cfg["train_lightgbm"]
    else:
        assert cfg["nn_epochs"] == module.CONFIG["nn_epochs"]
    if position in ("K", "DST"):
        load, kicks = native_sources
        load.assert_called_once_with(impute_context=False)
        # Even the one-game kicker season belongs to inner validation.
        assert frames[0].season.tolist() == [TRAIN_SEASONS[-1], *(VAL_SEASONS if cv else [])]
        if not cv:
            assert frames[1].season.tolist() == VAL_SEASONS
        assert frames[-1].season.tolist() == TEST_SEASONS
        if position == "K":
            assert cfg["attn_history_builder_fn"].keywords["kicks_df"] is kicks
            assert "attn_history_builder_fn" not in module.CONFIG
    else:
        assert frames == [None] * (2 if cv else 3)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps", "auto", None])
def test_device_override(monkeypatch, device):
    from src.qb import run_pipeline

    monkeypatch.setattr(pipeline, "run_pipeline", Mock())
    monkeypatch.setenv("FF_DEVICE", "inherited")
    monkeypatch.setattr(sys, "argv", ["run_pipeline.py", *(["--device", device] if device else [])])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runpy.run_path(run_pipeline.__file__, run_name="__main__")
    assert os.environ["FF_DEVICE"] == (device or "inherited")


@pytest.mark.parametrize("position", ALL_POSITIONS)
@pytest.mark.parametrize("cv", [True, False])
def test_runner_overrides_do_not_mutate_config(monkeypatch, native_sources, position, cv):
    module = importlib.import_module(f"src.{position.lower()}.run_pipeline")
    run = module.run_cv if cv else module.run
    runner = Mock(return_value="ok")
    monkeypatch.setattr(pipeline, "run_cv_pipeline" if cv else "run_pipeline", runner)
    custom = {"attn_max_games": 5, "fill_nans_fn": module.CONFIG["fill_nans_fn"]}
    original = dict(custom)
    native = position in ("K", "DST")
    inputs = () if native else (("full", "test") if cv else ("train", "val", "test"))
    assert run(*inputs, seed=7, config=custom) == "ok"
    pos, cfg, *frames, seed = runner.call_args.args
    assert pos == position and seed == 7 and custom == original
    assert cfg["attn_max_games"] == 5
    if native:
        assert cfg["fill_nans_fn"].keywords["fill_nans_fn"] is original["fill_nans_fn"]
    if position == "K":
        assert cfg["attn_history_builder_fn"].keywords["max_games"] == 5
    elif not native:
        assert cfg is custom and tuple(frames) == inputs
