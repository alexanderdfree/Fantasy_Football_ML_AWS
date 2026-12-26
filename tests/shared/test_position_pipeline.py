"""Recipe assembly and early validation for every position."""

from dataclasses import replace

import numpy as np
import pytest

from src.shared.position_config import PositionConfig
from src.shared.position_pipeline import (
    REQUIRED_PIPELINE_CFG_KEYS,
    PipelineConfigError,
    build_pipeline_config,
    validate_pipeline_config,
)
from src.shared.registry import ALL_POSITIONS, get_config, inference_nn_kwargs, position_config
from src.training.contracts import resolve_recipe

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("position", ALL_POSITIONS)
def test_production_settings_and_overrides(position):
    pc = position_config(position)
    cfg = build_pipeline_config(position, pc)
    assert cfg.keys() >= REQUIRED_PIPELINE_CFG_KEYS
    assert pc.nn_bounded_flag_range is cfg["nn_bounded_flag_range"] is None
    assert ("poisson_targets" in cfg) is (position == "DST")

    # Test both the shipped values and an enabled flag. Otherwise silently
    # dropping a default-off setting can pass train/inference parity tests.
    changed = replace(pc, attn_project_kv=True, attn_gated_fusion=True)
    overridden = build_pipeline_config(position, changed, nn_epochs=1)
    for name in ("attn_project_kv", "attn_gated_fusion"):
        assert cfg[name] == getattr(pc, name)
        assert overridden[name] is True
    assert overridden["nn_epochs"] == 1 and cfg["nn_epochs"] != 1


@pytest.mark.parametrize("position", ["RB", "WR", "TE"])
@pytest.mark.parametrize("override", [False, True])
def test_reception_output_law_matches_effective_loss(position, override):
    from src.shared.neural_net import build_multihead_net_with_history
    from src.shared.training import MultiTargetLoss

    poisson_targets = ["receptions"] if override else []
    cfg = dict(get_config(position), poisson_targets=poisson_targets)
    criterion = MultiTargetLoss(
        cfg["targets"],
        cfg["loss_weights"],
        head_losses=cfg["head_losses"],
        gated_targets=cfg["gated_targets"],
        poisson_targets=poisson_targets,
    )
    model = build_multihead_net_with_history(cfg, static_dim=2, game_dim=2, targets=cfg["targets"])
    pc = replace(position_config(position), poisson_targets=poisson_targets)
    assert build_pipeline_config(position, pc).get("poisson_targets", []) == poisson_targets
    _, served = inference_nn_kwargs(pc)
    expected = "poisson_nll" if override else "hurdle_negbin"
    assert criterion.head_losses["receptions"] == served["head_losses"]["receptions"] == expected
    assert model.heads["receptions"].correct_ztnb_mean is (not override)
    assert not model.heads["receiving_tds"].correct_ztnb_mean
    assert cfg["head_losses"]["receptions"] == "hurdle_negbin"


def test_required_keys_and_full_missing_list():
    assert {
        "targets",
        "loss_weights",
        "huber_deltas",
        "nn_lr",
        "specific_features",
        "add_features_fn",
        "fill_nans_fn",
    } <= REQUIRED_PIPELINE_CFG_KEYS
    validate_pipeline_config(dict.fromkeys(REQUIRED_PIPELINE_CFG_KEYS, object()))
    supplied = {"targets": ["x"], "loss_weights": {}}
    with pytest.raises(PipelineConfigError, match="for QB") as error:
        validate_pipeline_config(supplied, context="QB")
    missing = sorted(REQUIRED_PIPELINE_CFG_KEYS - supplied.keys())
    assert f"missing required keys: {missing}" in str(error.value)


def test_minimal_recipe_and_optional_attention_scheduler():
    pc = PositionConfig(
        name="QB",
        targets=["passing_yards"],
        specific_features=[],
        ridge_alpha_grids={"passing_yards": [1.0]},
        nn_backbone_layers=[8],
        loss_weights={"passing_yards": 1.0},
        head_losses={"passing_yards": "huber"},
        huber_deltas={"passing_yards": 1.0},
    )
    defaults = build_pipeline_config("QB", pc)
    assert resolve_recipe("QB", defaults)["targets"] == ["passing_yards"]
    assert defaults.keys() >= REQUIRED_PIPELINE_CFG_KEYS
    assert defaults["ridge_selection_metric"] == "raw_rmse"
    assert defaults["nn_selection_metric"] == "weighted_rmse"
    assert defaults["lgbm_selection_metric"] == "raw_rmse"
    options = {
        "attn_scheduler_type": "onecycle",
        "attn_cosine_t0": 30,
        "attn_cosine_t_mult": 2,
        "attn_onecycle_pct_start": 0.25,
    }
    # Absent scheduler keys let attention inherit the shared settings.
    assert defaults.keys().isdisjoint(options)
    configured = build_pipeline_config("QB", replace(pc, **options))
    assert {key: configured[key] for key in options} == options


@pytest.mark.parametrize("position", ALL_POSITIONS)
def test_reduced_targets_resolve_after_overrides_and_reject_explicit_ppr(position):
    from src.shared.pipeline import _build_lgbm

    pc = position_config(position)
    targets = pc.targets[:1]
    for reduced in (
        build_pipeline_config(position, replace(pc, targets=targets)),
        build_pipeline_config(position, pc, targets=targets),
    ):
        recipe = resolve_recipe(position, reduced, require_runtime=False)
        assert list(recipe["targets"]) == targets
        for key in ("nn_non_negative_targets", "head_losses", "gated_targets", "loss_weights"):
            assert set(recipe.get(key) or ()) <= set(targets)
        assert reduced["ridge_selection_metric"] == "raw_rmse"
        assert reduced["nn_selection_metric"] == "weighted_rmse"
        assert reduced["lgbm_selection_metric"] == "raw_rmse"
        model = _build_lgbm(targets, reduced, seed=42, n_jobs=1)
        assert model.selection_metric == "raw_rmse"
        assert model._params["metric"] == "rmse"
    for family in ("ridge", "nn", "lgbm"):
        key = f"{family}_selection_metric"
        with pytest.raises(PipelineConfigError, match=key):
            build_pipeline_config(position, pc, targets=targets, **{key: "fantasy_rmse_ppr"})
    invalid = build_pipeline_config(
        position, pc, targets=targets, nn_non_negative_targets={pc.targets[-1]}
    )
    with pytest.raises(PipelineConfigError, match="unknown targets"):
        resolve_recipe(position, invalid, require_runtime=False)
    assert (
        build_pipeline_config(position, pc, targets=targets, ridge_selection_metric="raw_mae")[
            "ridge_selection_metric"
        ]
        == "raw_mae"
    )


def test_rb_receiving_subset_is_not_a_complete_rb_even_though_it_matches_wr():
    from src.shared.pipeline import _build_lgbm

    targets = position_config("WR").targets
    reduced = build_pipeline_config(
        "RB", position_config("RB"), targets=targets, lgbm_objective="huber"
    )
    assert reduced["ridge_selection_metric"] == "raw_rmse"
    assert reduced["nn_selection_metric"] == "weighted_rmse"
    assert reduced["lgbm_selection_metric"] == "raw_rmse"
    model = _build_lgbm(targets, reduced, seed=42, n_jobs=1)
    assert model._params["metric"] == "rmse"
    assert model._params["objective"] == "huber"
    for family in ("ridge", "nn", "lgbm"):
        key = f"{family}_selection_metric"
        with pytest.raises(PipelineConfigError, match=key):
            resolve_recipe("RB", {**reduced, key: "fantasy_rmse_ppr"})


@pytest.mark.parametrize(
    "position,inputs,total",
    [
        ("K", {"pat_points": 4, "fg_misses": 2, "xp_misses": 1}, 1),
        ("DST", {"def_sacks": 3, "def_ints": 1}, 5),
        ("DST", {"yards_allowed": 200}, 2),
        ("DST", {"points_allowed": 0}, 10),
    ],
)
def test_reduced_special_teams_score_only_requested_heads(position, inputs, total):
    cfg = build_pipeline_config(position, position_config(position), targets=list(inputs))
    recipe = resolve_recipe(position, cfg, require_runtime=False)
    values = {name: np.array([val]) for name, val in inputs.items()}
    np.testing.assert_array_equal(recipe["aggregate_fn"](values), [total])
    values.pop(next(iter(values)))
    with pytest.raises(KeyError):
        recipe["aggregate_fn"](values)
