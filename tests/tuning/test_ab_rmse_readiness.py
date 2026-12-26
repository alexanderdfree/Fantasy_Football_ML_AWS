"""Evidence and regime contracts for the complete RMSE selector comparison."""

import copy
import json
from types import SimpleNamespace
from unittest.mock import create_autospec

import numpy as np
import pandas as pd
import pytest

from src.shared.registry import get_config
from src.tuning import ab_rmse_readiness as spec

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("position", spec.POSITIONS)
def test_combined_arms_only_change_three_selection_policies(position, monkeypatch):
    monkeypatch.delenv("FF_NN_FIXED_EPOCHS", raising=False)
    monkeypatch.delenv("FF_AB_STACKED", raising=False)
    config = get_config(position)
    keys = ("nn_selection_metric", "ridge_selection_metric", "lgbm_selection_metric")
    for variant, expected in zip(
        spec.VARIANTS,
        (["weighted_mae", "raw_mae", "per_target"], ["fantasy_rmse_ppr"] * 3),
        strict=True,
    ):
        candidate = copy.deepcopy(config)
        before = {k: v for k, v in candidate.items() if k not in keys}
        candidate = variant.cfg_mutator(candidate)
        assert [candidate[k] for k in keys] == expected
        assert {k: v for k, v in candidate.items() if k not in keys} == before


@pytest.mark.parametrize("key,value", [("FF_AB_STACKED", "1"), ("FF_NN_FIXED_EPOCHS", "30")])
def test_rejects_modes_that_bypass_checkpoint_selection(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        spec.baseline({})


@pytest.mark.parametrize(
    "key,value",
    [
        ("FF_FORCE_DROPOUT_ZERO", "1"),
        ("FF_FORCE_DROPOUT_ZERO", " Yes "),
        ("FF_NN_NORM", "layer"),
        ("FF_NN_NORM", " LN "),
        ("FF_NN_NORM", "LayerNorm"),
        ("FF_CUDA_GRAPH_RESTORE_BN", "1"),
        ("FF_CUDA_GRAPH_RESTORE_BN", " On "),
    ],
)
def test_production_readiness_rejects_model_overrides(monkeypatch, key, value):
    monkeypatch.setenv(key, value)
    for variant in spec.VARIANTS:
        with pytest.raises(ValueError, match=key):
            variant.cfg_mutator(dict(spec.EXPECTED))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "position,names",
    [
        ("QB", ["static", "games", "game_mask"]),
        ("DST", ["static", "games", "game_mask", "opponent", "opponent_mask"]),
        ("K", ["static", "kicks", "outer_mask", "inner_mask", "games"]),
    ],
)
def test_observe_all_attention_inputs_without_fitting(monkeypatch, device, position, names):
    from src.shared import pipeline
    from src.shared.neural_net import MultiHeadNetWithHistory, MultiHeadNetWithNestedHistory

    cls = MultiHeadNetWithNestedHistory if position == "K" else MultiHeadNetWithHistory
    predictor = create_autospec(cls.predict_numpy)
    loaders = create_autospec(pipeline.make_dataloaders)
    monkeypatch.setattr(cls, "predict_numpy", predictor)
    monkeypatch.setattr(pipeline, "make_dataloaders", loaders)
    monkeypatch.setattr(spec, "_ATTENTION_INPUTS", {})
    config = get_config(position)
    arrays = {
        split: tuple(
            np.array([False, True]) if "mask" in name else np.array([i, j], dtype=np.float32)
            for j, name in enumerate(names)
        )
        for i, split in enumerate(("train", "val", "test"))
    }

    def capture():
        spec._validate(config)
        with spec._observe_capture():
            pipeline.make_dataloaders(arrays["train"], {}, arrays["val"], {}, device=device)
            test = arrays["test"]
            offset = 4 if position == "K" else 3
            cls.predict_numpy(None, *test[:offset], device, *test[offset:])
        assert pipeline.make_dataloaders is loaders and cls.predict_numpy is predictor
        return spec._attention_hashes(config)

    hashes = capture()
    assert hashes == {
        split: dict(zip(names, map(spec._array_hash, values), strict=True))
        for split, values in arrays.items()
    }
    for split, values in arrays.items():
        for name, array in zip(names, values, strict=True):
            array[0] = not array[0]
            assert capture()[split][name] != hashes[split][name]
    spec._ATTENTION_INPUTS["test"].pop()
    with pytest.raises(ValueError, match="Incomplete attention inputs"):
        spec._attention_hashes(config)


def test_cli_always_uses_fresh_unstacked_cells(monkeypatch, tmp_path):
    monkeypatch.setenv("FF_RMSE_READINESS_OUTPUT", str(tmp_path))
    seen = []
    monkeypatch.setattr(spec, "ab_main", lambda module, args: seen.extend(args) or 0)
    assert spec.main(["--positions", "QB", "--only", "baseline", "--seeds", "42"]) == 0
    assert {"--fresh", "--no-stacked-seeds", "--sequential", "--no-history"} <= set(seen)
    assert not spec.SUPPORTS_STACKED
    assert len(spec.POSITIONS) * len(spec.SEEDS) * len(spec.VARIANTS) == 36


def test_production_arm_does_not_force_the_requested_policy():
    with pytest.raises(ValueError, match="Production defaults"):
        spec.ppr_rmse(spec.LEGACY.copy())


def test_row_metrics_keep_zero_and_exclude_missing():
    rows = pd.DataFrame(
        {"comparison_actual": [0.0, 2.0, np.nan], "comparison_available": [True, True, False]}
    )
    for family in spec.FAMILIES:
        rows[f"comparison_{family}"] = [0.0, 0.0, 0.0]
    for metric in spec._row_metrics(rows).values():
        assert metric == {"n": 2, "unavailable": 1, "mae": 1.0, "rmse": np.sqrt(2), "bias": -1.0}


def test_prepared_hashes_detect_real_inputs_and_ignore_selector_metadata():
    frame = pd.DataFrame({"player_id": ["a", "b"], "x": [1.0, 2.0]})
    prepared = SimpleNamespace(**{k: frame.copy() for k in ("train", "val", "test")})
    for split in ("train", "val", "test"):
        setattr(prepared, f"X_{split}", np.array([[1.0], [2.0]]))
        setattr(prepared, f"y_{split}", {"target": np.array([0.0, 1.0])})
    original = spec._prepared_hashes(prepared)
    prepared.train.attrs["prepared_data_id"] = "selector-dependent"
    assert spec._prepared_hashes(prepared) == original
    prepared.X_train[0, 0] += 1.0
    changed = spec._prepared_hashes(prepared)
    assert changed["X_train"] != original["X_train"]
    assert changed["X_val"] == original["X_val"]


def _populated_cohorts():
    return {
        name: {
            "status": "available",
            "n": 2,
            "models": {
                family: (
                    {"n_weeks": 2, "hit_rate": 0.5, "points_captured": 1.0, "lineup_regret": 1.0}
                    if name == "weekly_actual_top24"
                    else {"n": 2, "mae": 1.0, "rmse": 1.0, "bias": 0.0}
                )
                for family in ("Ridge", "NN", "Attention NN", "LightGBM")
            },
        }
        for name in spec.REQUIRED_COHORTS
    }


def _selector_fixture(aligned=False):
    config = copy.deepcopy(get_config("RB"))
    targets = config["targets"]
    metric = "fantasy_rmse_ppr" if aligned else "weighted_mae"
    config.update(
        nn_selection_metric=metric,
        ridge_selection_metric="fantasy_rmse_ppr" if aligned else "raw_mae",
        lgbm_selection_metric="fantasy_rmse_ppr" if aligned else "per_target",
    )
    report = {
        "metric": metric,
        "scoring_format": "ppr" if aligned else None,
        "fixed_epochs": False,
        "epoch": 2,
        "score": 1.0,
        "validation_curve": [2.0, 1.0, 1.5],
        "validation_metrics": {"val_fantasy_rmse_ppr": 1.0},
    }
    values = {
        "history": {"checkpoint_selection": copy.deepcopy(report)},
        "attn_history": {"checkpoint_selection": copy.deepcopy(report)},
    }
    special = set(config.get("two_stage_targets", {})) | set(
        config.get("classification_targets", {})
    )
    if aligned:
        values["ridge_selection"] = {
            "metric": "mean_cv_fantasy_rmse_ppr",
            "scoring_format": "ppr",
            "score": 1.0,
            "alphas": {t: 1.0 for t in targets if t not in special},
            "n_folds": 4,
            "score_history": [2.0, 1.0],
        }
        values["lgbm_selection"] = {
            "metric": "fantasy_rmse_ppr",
            "scoring_format": "ppr",
            "score": 1.0,
            "iterations": {t: 2 for t in targets},
            "n_validation_rows": 2,
            "score_history": [2.0, 1.0],
        }
    models = {
        "ridge": SimpleNamespace(
            selected_alphas=lambda: {t: 1.0 for t in targets if t not in special}
        ),
        "lgbm": SimpleNamespace(
            selection_metric=config["lgbm_selection_metric"],
            tree_budget=lambda: {t: 2 for t in targets},
        ),
    }
    return config, values, models


def _result(aligned, season):
    from src.training.contracts import PreparedDataset, TrainingResult, resolve_recipe

    config, selection, models = _selector_fixture(aligned)
    targets = config["targets"]
    frame = pd.DataFrame({t: [0.0, 1.0] for t in targets})
    frame["player_id"] = ["a", "b"]
    frame["season"] = season
    frame["week"] = [1, 2]
    frame["season_type"] = "REG"
    frame["position"] = "RB"
    frame["fantasy_points"] = 999.0
    frame["depth_chart_rank"] = 1
    frame["depth_chart_rank_raw"] = [1, -1]
    predictions = {family: {t: np.zeros(2) for t in targets} for family in spec.FAMILIES}
    for family in spec.FAMILIES:
        frame[f"pred_{family}_total"] = 0.0
    truth = {t: frame[t].to_numpy() for t in targets}
    prepared = PreparedDataset(
        *(np.ones((2, 1)) for _ in range(3)),
        truth,
        truth,
        truth,
        frame.assign(season=season - 2),
        frame.assign(season=season - 1),
        frame,
        ("x",),
        "fake-prepared-id",
    )
    cohorts = _populated_cohorts()
    cohorts["weekly_depth_starters"]["status"] = "partial"
    cohorts["weekly_reference_top24"] = {
        "status": "unavailable",
        "reason": "no_reference_for_evaluation_seasons",
        "models": {},
    }
    return TrainingResult(
        {
            "test_df": frame,
            "per_target_preds": predictions,
            "execution": {"device": "cpu", "run_id": str(aligned)},
            "data_id": prepared.data_id,
            "cohorts": cohorts,
            "reuse": {"fresh_training": True},
            **selection,
        },
        resolve_recipe("RB", config),
        prepared,
        models,
        "test-run",
    )


def test_paired_readiness_writes_current_shape_without_opening_confirmation(tmp_path, monkeypatch):
    from src.training.context import RunContext, use_context
    from src.tuning.ab_harness import resolve_spec

    data = tmp_path / "data"
    (data / "splits").mkdir(parents=True)
    (data / "splits" / "train.parquet").write_bytes(b"development")
    out = tmp_path / "evidence"
    monkeypatch.setenv("FF_RMSE_READINESS_OUTPUT", str(out))
    monkeypatch.setattr(spec, "_ATTENTION_INPUTS", {})
    for split in ("train", "val", "test"):
        spec._record_inputs(
            split, (np.ones((2, 1)), np.ones((2, 1, 1)), np.ones((2, 1), dtype=bool))
        )
    monkeypatch.setattr(
        spec,
        "_CAPTURE_EVENTS",
        [{"family": family, "enabled": False, "captured": False} for family in ("nn", "attn_nn")],
    )
    resolved = resolve_spec(spec, positions=["RB"], seeds=[42])
    manifests = []
    for aligned, arm in [(False, spec.BASELINE), (True, spec.DEFAULT)]:
        result = _result(aligned, spec.development_split()["season"])
        with use_context(RunContext(tmp_path / "output", data, seed=42)):
            scores = spec.metric_fn(result, "RB")
        assert scores["NN"]["n"] == 2 and scores["NN"]["rmse"] < 999
        directory = out / f"RB-{arm}-42"
        manifests.append(json.loads((directory / "manifest.json").read_text()))
        rows = pd.read_parquet(directory / "native.parquet")
        assert all(
            f"pred_{family}_{t}" in rows
            for family in spec.FAMILIES
            for t in result.recipe["targets"]
        )
        assert rows["comparison_available"].all()
        assert rows.weekly_depth_starters.iloc[0] and pd.isna(rows.weekly_depth_starters.iloc[1])

    summary = spec.summary_fn(resolved, [{"position": "RB", "ok": True}] * 2, [])
    assert summary["RB"]["status"] == "ok"
    report = json.loads((out / "summary.json").read_text())["positions"]["RB"]
    assert report["production_minus_legacy"]["all/NN/rmse"] == {"mean": 0, "std": None}
    assert report["coverage"]["42"]["weekly_reference_top24"]["status"] == "unavailable"
    for key in (
        "truth_sha256",
        "prepared_inputs_sha256",
        "attention_inputs_sha256",
        "seed",
        "capture",
    ):
        with pytest.raises(ValueError, match="Unmatched"):
            spec._compare(manifests[0], {**manifests[1], key: "drift"})
    manifests[1]["evaluation_record"]["cohorts"]["elite_top24"]["cohort_hash"] = "changed"
    with pytest.raises(ValueError, match="Unmatched readiness cohorts"):
        spec._compare(*manifests)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "wrong_metric",
        "bad_epoch",
        "empty_curve",
        "nonfinite_curve",
        "wrong_alpha",
        "wrong_prefix",
    ],
)
def test_aligned_selection_rejects_incomplete_or_ignored_policies(mutation):
    from src.training.contracts import TrainingResult

    config, values, models = _selector_fixture(aligned=True)
    if mutation == "missing":
        del values["ridge_selection"]
    elif mutation == "wrong_metric":
        values["history"]["checkpoint_selection"]["metric"] = "weighted_mae"
    elif mutation == "bad_epoch":
        values["history"]["checkpoint_selection"]["epoch"] = 8
    elif mutation == "empty_curve":
        values["lgbm_selection"]["score_history"] = []
    elif mutation == "nonfinite_curve":
        values["attn_history"]["checkpoint_selection"]["validation_curve"] = [float("nan")]
    elif mutation == "wrong_alpha":
        values["ridge_selection"]["alphas"][next(iter(values["ridge_selection"]["alphas"]))] = 2.0
    elif mutation == "wrong_prefix":
        values["lgbm_selection"]["iterations"][
            next(iter(values["lgbm_selection"]["iterations"]))
        ] = 3
    result = TrainingResult(values, config, None, models, "test")
    with pytest.raises(ValueError):
        spec._selection_evidence(result, spec.DEFAULT)


@pytest.mark.parametrize("aligned", [False, True])
def test_selection_accepts_complete_matched_fitted_evidence(aligned):
    from src.training.contracts import TrainingResult

    config, values, models = _selector_fixture(aligned=aligned)
    assert (
        spec._selection_evidence(
            TrainingResult(values, config, None, models, "test"),
            spec.DEFAULT if aligned else spec.BASELINE,
        )["nn"]["epoch"]
        == 2
    )


@pytest.mark.parametrize("mutation", ["empty", "missing_model", "zero_model", "nonfinite"])
def test_required_cohort_rejects_unpopulated_evidence(mutation):
    cohorts = _populated_cohorts()
    block = cohorts["weekly_reference_top24"]
    if mutation == "empty":
        block["n"] = 0
    elif mutation == "missing_model":
        del block["models"]["LightGBM"]
    elif mutation == "zero_model":
        block["models"]["NN"]["n"] = 0
    elif mutation == "nonfinite":
        block["models"]["Attention NN"]["rmse"] = None
    with pytest.raises(ValueError):
        spec._cohort_evidence(cohorts)


def test_ranking_cohort_requires_real_ranked_weeks():
    cohorts = _populated_cohorts()
    assert spec._cohort_evidence(cohorts)
    cohorts["weekly_actual_top24"]["models"]["NN"]["n_weeks"] = 0
    with pytest.raises(ValueError, match="weekly_actual_top24/NN"):
        spec._cohort_evidence(cohorts)
