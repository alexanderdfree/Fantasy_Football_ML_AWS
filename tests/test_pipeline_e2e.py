"""End-to-end pipeline smoke tests across all 6 positions.

Exercises ``src.shared.pipeline.run_pipeline`` for each position with a shrunk
config (1 epoch, 2-layer x 8-unit NN, no attention, no LightGBM). Asserts the
orchestration completes, predictions are finite and correctly shaped, and
model artifacts land on disk. Budget: < 20s per position on CPU.

Companion file: ``tests/test_reproducibility.py`` covers bit-identical
predictions across seeded re-runs; this file focuses on completion + shape.

The four per-position tests reuse one module-scoped fit. Separate QB split
runs cover attention and LightGBM, including saved-bundle validation scores.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.shared.run_pipeline_factory import build_tiny_config
from tests._pipeline_e2e_utils import (
    ALL_POSITIONS,
    load_tiny_splits,
    run_pipeline_in_tmp,
)
from tests._skip_helpers import require_splits

# Markers (unit / integration / e2e / regression) are registered in
# ``tests/conftest.py`` so no local pytest_configure is needed here.


# ---------------------------------------------------------------------------
# Fixtures — one module-scoped pipeline run per position, shared across tests.
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline_run(request, tmp_path_factory):
    """Run the pipeline once per position for the shared smoke checks.

    Indirect parametrization supplies the position via ``request.param``.
    Returns a dict with:
      - ``result``: the ``run_pipeline`` output
      - ``workdir``: the tmp dir the pipeline wrote artifacts into (used by
        the artifact-check test that inspects ``{POS}/outputs/models``)
      - ``cfg``: the tiny config used, so per-test assertions can iterate
        over its target list without rebuilding it.
    """
    position = request.param
    splits_root = Path(__file__).resolve().parents[1] / "data" / "splits"
    require_splits(splits_root)

    splits = load_tiny_splits(position)
    cfg = build_tiny_config(position)
    workdir = tmp_path_factory.mktemp(f"e2e_{position}")
    result = run_pipeline_in_tmp(position, cfg, splits, workdir, seed=42)
    return {"result": result, "workdir": workdir, "cfg": cfg}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _check_saved_validation_score(result, models_dir, position, family, selection):
    """Recompute the reported PPR score through the saved inference bundle."""
    from src.prediction.predictor import PredictionInputs, Predictor

    neural = family in {"nn", "attn_nn"}
    device = next(result.models[family].parameters()).device if neural else None
    loaded = Predictor.from_bundle(models_dir, family, position=position, device=device)
    assert loaded.bundle is not None
    # Use the exact validation rows and batch boundaries of the selected run.
    if family == "attn_nn":
        # Reconstruct the complete QB validation history before slicing. A
        # per-batch rebuild would erase games in earlier batches for the player.
        validation = loaded.inputs_from_frame(result.prepared.val)
        x = validation.values
        batch = result.recipe["attn_batch_size"]
    else:
        x = result.prepared.X_val
        batch = result.recipe["nn_batch_size"] if family == "nn" else len(x)
    predicted = []
    for start in range(0, len(x), batch):
        part = slice(start, start + batch)
        history = (
            (validation.history[part], validation.history_mask[part]) if family == "attn_nn" else ()
        )
        inputs = PredictionInputs(loaded.schema, x[part], *history)
        predicted.append(loaded.score(loaded.predict_raw(inputs), "ppr"))
    errors = np.concatenate(predicted) - loaded.score(result.prepared.y_val, "ppr")
    assert selection["metric"] == "fantasy_rmse_ppr"
    assert selection["scoring_format"] == "ppr"
    assert selection["score"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    if neural:
        for name, state in result.models[family].state_dict().items():
            assert state.equal(loaded.model.state_dict()[name]), name
        assert selection["validation_metrics"]["val_fantasy_mae_ppr"] == pytest.approx(
            np.mean(np.abs(errors))
        )


@pytest.mark.e2e
@pytest.mark.parametrize(
    "pipeline_run,position",
    [(pos, pos) for pos in ALL_POSITIONS],
    indirect=["pipeline_run"],
)
def test_pipeline_runs_without_exception(pipeline_run, position):
    """run_pipeline completes end-to-end; result dict contains expected keys."""
    result = pipeline_run["result"]
    assert "cohorts" in result
    assert "elite_top24" in result["cohorts"]
    assert "weekly_reference_top24" in result["cohorts"]
    assert "ridge_metrics" in result
    assert "nn_metrics" in result
    assert "test_df" in result
    assert "per_target_preds" in result


@pytest.mark.e2e
@pytest.mark.parametrize(
    "pipeline_run,position",
    [(pos, pos) for pos in ALL_POSITIONS],
    indirect=["pipeline_run"],
)
def test_pipeline_predictions_finite_and_shaped(pipeline_run, position):
    """Ridge and NN predictions are finite and match the test-set row count."""
    result = pipeline_run["result"]
    cfg = pipeline_run["cfg"]

    n_test = len(result["test_df"])
    assert n_test > 0, f"{position}: test split is empty — tiny dataset is broken"

    targets = list(cfg["targets"])
    for model_name in ("ridge", "nn"):
        preds = result["per_target_preds"][model_name]
        # Predictions shape: per-target arrays of shape (n_test,)
        for key in targets:
            arr = np.asarray(preds[key])
            assert arr.shape == (n_test,), (
                f"{position} {model_name}.{key}: shape {arr.shape} != ({n_test},)"
            )
            assert np.all(np.isfinite(arr)), f"{position} {model_name}.{key}: contains NaN/Inf"


@pytest.mark.e2e
@pytest.mark.parametrize(
    "pipeline_run,position",
    [(pos, pos) for pos in ALL_POSITIONS],
    indirect=["pipeline_run"],
)
def test_pipeline_writes_model_artifacts(pipeline_run, position):
    """Pipeline saves Ridge model + NN state_dict + scaler to the outputs dir."""
    workdir = pipeline_run["workdir"]
    cfg = pipeline_run["cfg"]

    pos_lower = position.lower()
    models_dir = workdir / pos_lower / "outputs" / "models"
    assert models_dir.is_dir(), f"{position}: models dir not created"

    nn_path = models_dir / f"{pos_lower}_multihead_nn.pt"
    assert nn_path.exists(), f"{position}: NN state_dict not saved at {nn_path}"

    scaler_path = models_dir / "nn_scaler.pkl"
    assert scaler_path.exists(), f"{position}: NN scaler not saved at {scaler_path}"

    result = pipeline_run["result"]
    _check_saved_validation_score(
        result, models_dir, position, "nn", result["history"]["checkpoint_selection"]
    )

    # Ridge models are saved as per-target subdirectories. Every target must
    # have its own dir containing at least one .pkl artefact — the specific
    # files differ between the plain Ridge, two-stage classifier, and ordinal
    # variants, but RidgeMultiTarget.save() iterates over all targets, so a
    # missing dir means something failed to persist.
    targets = list(cfg["targets"])
    for t in targets:
        tdir = models_dir / t
        assert tdir.is_dir(), (
            f"{position}: per-target ridge dir for {t!r} missing at {tdir}; "
            f"present entries: {[p.name for p in models_dir.iterdir()]}"
        )
        pkls = list(tdir.glob("*.pkl"))
        assert pkls, f"{position}: no .pkl artifacts saved for target {t} at {tdir}"


@pytest.mark.e2e
@pytest.mark.parametrize(
    "pipeline_run,position",
    [(pos, pos) for pos in ALL_POSITIONS],
    indirect=["pipeline_run"],
)
def test_pipeline_predictions_dataframe_size(pipeline_run, position):
    """The per_target_preds dict carries predictions whose row count matches test_df."""
    result = pipeline_run["result"]
    cfg = pipeline_run["cfg"]

    n_test_rows = len(result["test_df"])
    n_targets = len(cfg["targets"])

    # Assemble a (n_test_rows x n_targets) predictions matrix from the NN output
    # to validate the shape contract described in the unit spec.
    nn_preds = result["per_target_preds"]["nn"]
    preds_matrix = np.column_stack([nn_preds[t] for t in cfg["targets"]])
    assert preds_matrix.shape == (n_test_rows, n_targets), (
        f"{position}: preds matrix shape {preds_matrix.shape} != ({n_test_rows}, {n_targets})"
    )
    assert np.all(np.isfinite(preds_matrix)), f"{position}: preds matrix contains NaN/Inf"


@pytest.mark.e2e
@pytest.mark.parametrize("branch", ["cpu", "nn"])
def test_pipeline_split_branch_carries_rankings(tmp_path_factory, branch):
    """Split Batch branch runs (``cfg["_artifact_branch"]``) short-circuit
    before the full evaluation block but must still report ``{model}_ranking``
    for the families they trained. From the 2026-06-11 BATCH_SPLIT_ACTIVE flip
    (ADR-0019) until the short-circuit's ranking attach, branch results carried
    no rankings at all, so every merged benchmark_history row silently recorded
    ``{model}_top12 = 0`` while MAE/R² stayed real.
    """
    splits_root = Path(__file__).resolve().parents[1] / "data" / "splits"
    require_splits(splits_root)

    cfg = build_tiny_config("QB")
    cfg["_artifact_branch"] = branch
    if branch == "cpu":
        # Exercise both CPU model families through the short-circuit result
        # and saved artifacts.
        cfg["train_base_nn"] = False
        cfg["train_attention_nn"] = False
        cfg["train_ridge"] = True
        cfg["train_lightgbm"] = True
        cfg["lgbm_n_estimators"] = 4
        cfg["lgbm_num_leaves"] = 4
    else:
        cfg["train_base_nn"] = True
        cfg["train_attention_nn"] = True
        cfg["attn_batch_size"] = cfg["nn_batch_size"]
        cfg["nn_epochs"] = 3
        cfg["train_ridge"] = False
        cfg["train_lightgbm"] = False

    splits = load_tiny_splits("QB")
    workdir = tmp_path_factory.mktemp(f"e2e_QB_split_{branch}")
    result = run_pipeline_in_tmp("QB", cfg, splits, workdir, seed=42)

    # Partial runs expose their evaluation frame too. Check the selected
    # branch and fitted families directly instead of using frame absence.
    families = {"ridge", "lgbm"} if branch == "cpu" else {"nn", "attn_nn"}
    assert result.recipe["_artifact_branch"] == branch
    assert set(result["per_target_preds"]) == families
    assert {name for name, model in result.models.items() if model is not None} == families
    for family in families:
        assert f"pred_{family}_total" in result["test_df"]
    from src.batch.train import _extract_metrics

    extracted = _extract_metrics("QB", result)
    if branch == "nn":
        for family, key in (("nn", "history"), ("attn_nn", "attn_history")):
            history = result[key]
            selection = history["checkpoint_selection"]
            assert selection["epoch"] >= 1
            assert np.isfinite(selection["score"])
            assert selection["score"] == history["val_fantasy_rmse_ppr"][selection["epoch"] - 1]
            assert extracted[f"{family}_selection"] == selection
            _check_saved_validation_score(
                result, workdir / "qb" / "outputs" / "models", "QB", family, selection
            )
    else:
        assert result["ridge_selection"]["metric"] == "mean_cv_fantasy_rmse_ppr"
        assert result["ridge_selection"]["n_folds"] > 0
        assert result["lgbm_selection"]["iterations"] == result.models["lgbm"].selected_iterations
        for family in families:
            key = f"{family}_selection"
            assert extracted[key] == result[key] == result.models[family].selection_info
        _check_saved_validation_score(
            result, workdir / "qb" / "outputs" / "models", "QB", "lgbm", result["lgbm_selection"]
        )

    present, absent = (
        ("ridge_ranking", "nn_ranking") if branch == "cpu" else ("nn_ranking", "ridge_ranking")
    )
    assert present in result, f"{branch} branch result lost its ranking block"
    assert absent not in result, f"{branch} branch must not fake a ranking for an untrained model"

    ranking = result[present]
    assert 0.0 <= ranking["season_avg_hit_rate"] <= 1.0
    # The tiny QB slice keeps ~50 players, so weeks reach the top-12 cutoff and
    # the weekly loop actually scores — the hit rate above is a computed value,
    # not the empty-weeks 0.0 fallback.
    assert ranking["weekly"], "no week reached top_k rows; tiny fixture too small to pin ranking"
