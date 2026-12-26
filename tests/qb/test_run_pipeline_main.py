"""Coverage smoke test for ``src/qb/run_pipeline.py``'s ``__main__`` block.

Runs the script via ``runpy`` with mocked ``src.shared.pipeline.run_pipeline`` /
``run_cv_pipeline`` so we exercise the argparse + dispatch logic without
paying for a real training round-trip. Every other QB test either imports
``CONFIG`` directly or drives its own tiny pipeline — none touch the
``if __name__ == "__main__"`` body, leaving that branch permanently at 0%
coverage in the QB flag.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[2] / "src" / "qb" / "run_pipeline.py"


def _patch_shared_pipeline(monkeypatch):
    """Replace src.shared.pipeline run_* with no-op stubs that log invocations.

    Returns a list that gets populated with (position, cfg, kwargs) per
    call, so tests can assert which dispatch branch fired.
    """
    import src.shared.pipeline as sp

    calls: list[dict] = []

    def _fake(position, cfg, *args, **kwargs):
        calls.append({"position": position, "cfg": cfg, "args": args, "kwargs": kwargs})
        return {"ridge_metrics": {}, "nn_metrics": {}, "test_df": None, "per_target_preds": {}}

    monkeypatch.setattr(sp, "run_pipeline", _fake)
    monkeypatch.setattr(sp, "run_cv_pipeline", _fake)
    return calls


@pytest.mark.unit
def test_main_default_invokes_run_pipeline(monkeypatch):
    """Bare ``python run.py`` routes through ``run_pipeline``."""
    calls = _patch_shared_pipeline(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run.py"])
    runpy.run_path(str(_MODULE_PATH), run_name="__main__")
    assert len(calls) == 1
    assert calls[0]["position"] == "QB"
    assert "targets" in calls[0]["cfg"]
    # ``seed`` travels as the trailing positional arg (matches the sibling
    # ``test_run_qb_pipeline_function_passes_through`` contract). The
    # CLI passes no seed, so ``run()`` uses its default of 42.
    assert calls[0]["args"][-1] == 42


@pytest.mark.unit
def test_main_tiny_wires_shrunk_config(monkeypatch):
    """``--tiny`` builds config via ``src.shared.run_pipeline_factory.build_tiny_config``."""
    calls = _patch_shared_pipeline(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run.py", "--tiny"])
    runpy.run_path(str(_MODULE_PATH), run_name="__main__")
    assert len(calls) == 1
    cfg = calls[0]["cfg"]
    assert cfg.get("nn_epochs") == 1
    assert cfg.get("train_attention_nn") is False
    assert cfg.get("train_lightgbm") is False


@pytest.mark.unit
@pytest.mark.parametrize("device", ["cpu", "cuda", "auto"])
def test_main_device_flag_exports_ff_device(monkeypatch, device):
    """``--device X`` publishes ``FF_DEVICE=X`` before dispatch so the deep device
    selectors (_nn_device / _gpu_resident_device via cuda_enabled) observe it.

    The stubbed pipeline never builds a model, so ``--device cuda`` here just
    sets the env var — it does not touch ``torch.cuda`` and is safe on CI.
    """
    _patch_shared_pipeline(monkeypatch)
    # Pre-seed via monkeypatch so its teardown restores FF_DEVICE regardless of
    # the direct os.environ write cli_main performs.
    monkeypatch.setenv("FF_DEVICE", "sentinel")
    monkeypatch.setattr(sys, "argv", ["run.py", "--device", device])
    runpy.run_path(str(_MODULE_PATH), run_name="__main__")
    assert os.environ["FF_DEVICE"] == device


@pytest.mark.unit
def test_main_without_device_flag_leaves_ff_device_untouched(monkeypatch):
    """Omitting --device must not clobber an inherited FF_DEVICE — the flag
    overrides the environment only when actually passed (default=None)."""
    _patch_shared_pipeline(monkeypatch)
    monkeypatch.setenv("FF_DEVICE", "cpu")
    monkeypatch.setattr(sys, "argv", ["run.py"])
    runpy.run_path(str(_MODULE_PATH), run_name="__main__")
    assert os.environ["FF_DEVICE"] == "cpu"


@pytest.mark.unit
def test_main_cv_routes_to_run_cv_pipeline(monkeypatch):
    """``--cv`` dispatches to ``run_cv_pipeline`` (same stub, same call log)."""
    calls = _patch_shared_pipeline(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["run.py", "--cv"])
    runpy.run_path(str(_MODULE_PATH), run_name="__main__")
    assert len(calls) == 1
    assert calls[0]["position"] == "QB"


@pytest.mark.unit
def test_run_qb_pipeline_function_passes_through(monkeypatch):
    """The module-level wrapper is a thin pass-through — cover it explicitly.

    ``run_pipeline.py`` did ``from src.shared.pipeline import run_pipeline``
    at import time, so by now the name ``run_pipeline`` inside that module
    is bound to the original function. Patch the module attribute directly
    rather than ``src.shared.pipeline.run_pipeline``.
    """
    import src.qb.run_pipeline as qb_pipe

    seen: dict = {}

    def _fake(position, cfg, *args, **kwargs):
        seen.update({"position": position, "cfg": cfg, "args": args, "kwargs": kwargs})
        return {"ok": True}

    monkeypatch.setattr(qb_pipe, "run_pipeline", _fake)
    monkeypatch.setattr(qb_pipe, "run_cv_pipeline", _fake)

    result = qb_pipe.run("train", "val", "test", seed=7)
    assert result == {"ok": True}
    assert seen["position"] == "QB"
    assert seen["args"][-1] == 7  # seed is positional to run_pipeline
    assert seen["cfg"] is qb_pipe.CONFIG

    # Override the cfg kwarg to confirm the fallback branch (config or CONFIG)
    custom = {"custom": True, "targets": ["x"]}
    qb_pipe.run(None, None, None, config=custom)
    assert seen["cfg"] == custom

    # Same for cv wrapper
    qb_pipe.run_cv("full", "test", seed=11)
    assert seen["args"][-1] == 11
