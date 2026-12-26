"""Check all six runners and strict loading of pre-bundle NN checkpoints."""

import importlib
from dataclasses import replace

import pytest

from src.shared.neural_net import (
    MultiHeadNet,
    MultiHeadNetWithHistory,
    MultiHeadNetWithNestedHistory,
    build_multihead_net,
    build_multihead_net_with_history,
    build_multihead_net_with_nested_history,
)
from src.shared.position_pipeline import build_pipeline_config
from src.shared.registry import (
    ALL_POSITIONS,
    CPU_ONLY_POSITIONS,
    accepts_dataframes,
    get_config,
    get_inference_spec,
    get_runner,
    is_cpu_only,
    position_config,
)

pytestmark = pytest.mark.unit


def test_registry_membership():
    assert ALL_POSITIONS == ["QB", "RB", "WR", "TE", "K", "DST"]
    assert {"K", "DST"} == CPU_ONLY_POSITIONS
    for lookup in (get_config, get_runner, get_inference_spec, is_cpu_only):
        with pytest.raises(ValueError, match="Unknown position"):
            lookup("FOO")


@pytest.mark.parametrize("pos", ALL_POSITIONS)
def test_position_dispatch(pos):
    module = importlib.import_module(f"src.{pos.lower()}.run_pipeline")
    assert get_runner(pos) is module.run
    assert get_config(pos) is module.CONFIG
    assert is_cpu_only(pos) == (pos in CPU_ONLY_POSITIONS)
    assert accepts_dataframes(pos) == (pos not in {"K", "DST"})
    spec = get_inference_spec(pos)
    for key in (
        "filter_fn",
        "compute_targets_fn",
        "add_features_fn",
        "fill_nans_fn",
        "get_feature_columns_fn",
    ):
        assert callable(spec[key])
    assert spec["targets"] == module.CONFIG["targets"]
    assert spec["specific_features"] == module.CONFIG["specific_features"]
    if pos == "K":
        assert spec["target_signs"] == {
            "fg_yard_points": 1.0,
            "pat_points": 1.0,
            "fg_misses": -1.0,
            "xp_misses": -1.0,
        }
    elif pos == "DST":
        assert spec["opp_attn_kind"] == "offense"


@pytest.mark.parametrize("pos", ALL_POSITIONS)
@pytest.mark.parametrize("override", [False, True])
def test_checkpoint_reconstruction(pos, override, monkeypatch):
    """Exercise both legacy read paths with real constructors and strict state loading.

    Change the first head's width and allow signed values to expose a missing
    override or a clamp that accidentally defaults to all targets.
    """
    pc = position_config(pos)
    if override:
        pc = replace(
            pc,
            nn_head_hidden_overrides={pc.targets[0]: pc.nn_head_hidden + 3},
            nn_non_negative_targets=set(pc.targets[1:]),
        )
        monkeypatch.setattr(f"src.{pos.lower()}.config.POSITION_CONFIG", pc)
    cfg = build_pipeline_config(pos, pc)
    spec = get_inference_spec(pos)
    dense = build_multihead_net(cfg, input_dim=4, targets=pc.targets)
    loaded = MultiHeadNet(input_dim=4, target_names=spec["targets"], **spec["nn_kwargs"])
    loaded.load_state_dict(dense.state_dict(), strict=True)
    assert loaded.non_negative_targets == pc.nn_non_negative_targets
    kwargs = spec["attn_nn_kwargs_static"]
    assert kwargs["backbone_layers"] == pc.nn_backbone_layers
    assert kwargs["condition_queries_on_static"] == pc.attn_condition_queries_on_static
    assert kwargs["non_negative_targets"] == pc.nn_non_negative_targets
    assert (kwargs.get("head_hidden_overrides") or {}) == pc.nn_head_hidden_overrides
    assert kwargs["use_positional_encoding"] == pc.attn_positional_encoding
    assert kwargs["n_attn_heads"] == pc.attn_n_heads
    assert kwargs["encoder_hidden_dim"] == pc.attn_encoder_hidden_dim
    dims = dict(static_dim=len(spec["attn_static_features"]))
    if pos == "K":
        dims["kick_dim"] = len(spec["attn_kick_stats"])
        trained = build_multihead_net_with_nested_history(
            cfg,
            **dims,
            max_games=pc.attn_max_games,
            targets=pc.targets,
            game_dim=len(pc.attn_history_stats),
        )
        constructor = MultiHeadNetWithNestedHistory
    else:
        assert kwargs["use_gated_fusion"] == pc.attn_gated_fusion
        assert (kwargs["gated_targets"] or []) == pc.gated_targets
        dims.update(
            game_dim=len(spec["attn_history_stats"]),
            opp_game_dim=len(spec["opp_attn_history_stats"]) or None,
        )
        trained = build_multihead_net_with_history(cfg, **dims, targets=pc.targets)
        constructor = MultiHeadNetWithHistory
    restored = constructor(**dims, target_names=spec["targets"], **kwargs)
    restored.load_state_dict(trained.state_dict(), strict=True)
    if override:
        stale = constructor(
            **dims, target_names=pc.targets, **{**kwargs, "head_hidden_overrides": {}}
        )
        with pytest.raises(RuntimeError, match="size mismatch"):
            stale.load_state_dict(trained.state_dict(), strict=True)
