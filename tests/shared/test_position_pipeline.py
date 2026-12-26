"""Recipe assembly and early validation for every position."""

from dataclasses import replace

import pytest

from src.shared.position_config import PositionConfig
from src.shared.position_pipeline import (
    REQUIRED_PIPELINE_CFG_KEYS,
    PipelineConfigError,
    build_pipeline_config,
    validate_pipeline_config,
)
from src.shared.registry import ALL_POSITIONS, position_config

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("position", ALL_POSITIONS)
def test_production_settings_and_overrides(position):
    pc = position_config(position)
    cfg = build_pipeline_config(position, pc)
    assert cfg.keys() >= REQUIRED_PIPELINE_CFG_KEYS
    assert pc.nn_bounded_flag_range is cfg["nn_bounded_flag_range"] is None

    # Test both the shipped values and an enabled flag. Otherwise silently
    # dropping a default-off setting can pass train/inference parity tests.
    changed = replace(pc, attn_project_kv=True, attn_gated_fusion=True)
    overridden = build_pipeline_config(position, changed, nn_epochs=1)
    for name in ("attn_project_kv", "attn_gated_fusion"):
        assert cfg[name] == getattr(pc, name)
        assert overridden[name] is True
    assert overridden["nn_epochs"] == 1 and cfg["nn_epochs"] != 1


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
    assert defaults.keys() >= REQUIRED_PIPELINE_CFG_KEYS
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
