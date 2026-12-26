"""End-to-end smoke for the RB pipeline.

Exercises `src.shared.pipeline.run_pipeline` on a tiny synthetic RB dataset with
a shrunk neural net (2-layer x 8-unit backbone, 1 epoch) and asserts:

* No exceptions.
* Predictions are finite and the expected shapes.
* **Bit-identical** outputs across two runs with the same seed
  (`np.testing.assert_array_equal` for Ridge, `torch.testing.assert_close`
  atol=0 for the NN).

Budget: < 20s on CPU.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.rb.config import POSITION_CONFIG
from src.shared.run_pipeline_factory import build_tiny_config
from tests._pipeline_e2e_utils import run_pipeline_in_tmp


def _run(splits, tmp_path_factory):
    cfg = build_tiny_config("RB")
    cfg["cv_split_column"] = "week"  # Only two synthetic seasons are available.
    return run_pipeline_in_tmp("RB", cfg, splits, tmp_path_factory.mktemp("rb"), seed=42)


@pytest.fixture(scope="module")
def pipeline_run(synthetic_splits, tmp_path_factory):
    return _run(synthetic_splits, tmp_path_factory)


@pytest.fixture(scope="module")
def pipeline_run_repeat(synthetic_splits, pipeline_run, tmp_path_factory):
    return _run(synthetic_splits, tmp_path_factory)


@pytest.mark.e2e
def test_pipeline_runs_to_completion(pipeline_run):
    """Smoke test: the pipeline must finish with finite predictions."""
    result = pipeline_run

    assert "ridge_metrics" in result
    assert "nn_metrics" in result
    assert "per_target_preds" in result

    preds = result["per_target_preds"]
    for model_name in ("ridge", "nn"):
        assert model_name in preds, f"{model_name} missing from per_target_preds"
        for target in POSITION_CONFIG.targets:
            vec = preds[model_name][target]
            assert vec.ndim == 1
            assert np.isfinite(vec).all(), f"{model_name}/{target} has non-finite predictions"

    n_test = preds["ridge"][POSITION_CONFIG.targets[0]].shape[0]
    assert n_test > 0


@pytest.mark.e2e
@pytest.mark.timeout(180)
def test_pipeline_bit_identical_same_seed(pipeline_run, pipeline_run_repeat):
    """Two runs with seed=42 must produce bit-identical Ridge + NN outputs.

    Timeout bumped to 180s: runs the full pipeline twice end-to-end (Ridge +
    NN training + plot save ×2), and raw-stat target scale means NN training
    uses more epochs than the legacy fantasy-point scale.
    """
    preds_a = pipeline_run["per_target_preds"]
    preds_b = pipeline_run_repeat["per_target_preds"]

    for target in POSITION_CONFIG.targets:
        np.testing.assert_array_equal(
            preds_a["ridge"][target],
            preds_b["ridge"][target],
            err_msg=f"Ridge predictions drifted for {target}",
        )

    for target in POSITION_CONFIG.targets:
        a = torch.from_numpy(preds_a["nn"][target])
        b = torch.from_numpy(preds_b["nn"][target])
        torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
