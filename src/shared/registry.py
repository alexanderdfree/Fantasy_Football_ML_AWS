"""Position dispatch and pre-bundle checkpoint reconstruction."""

import importlib

from src.shared.position import Position
from src.shared.position_config import PositionConfig, attention_kwargs, nn_kwargs

ALL_POSITIONS = Position.values()


def _position_module(pos, module):
    if pos not in ALL_POSITIONS:
        raise ValueError(f"Unknown position: {pos}")
    return importlib.import_module(f"src.{pos.lower()}.{module}")


def position_config(pos: str) -> PositionConfig:
    return _position_module(pos, "config").POSITION_CONFIG


def get_runner(pos: str):
    return _position_module(pos, "run_pipeline").run


def get_config(pos: str) -> dict:
    """Return the position runner's CONFIG dict (the one passed into
    ``src.shared.pipeline.run_pipeline``). Use ``POSITION_CONFIG`` directly if
    you want the dataclass form instead.
    """
    return _position_module(pos, "run_pipeline").CONFIG


def accepts_dataframes(pos: str) -> bool:
    return position_config(pos).accepts_dataframes


def is_cpu_only(pos: str) -> bool:
    return position_config(pos).cpu_only


CPU_ONLY_POSITIONS = {p for p in ALL_POSITIONS if position_config(p).cpu_only}


def inference_nn_kwargs(pc: PositionConfig) -> tuple[dict, dict]:
    """Rebuild unbundled checkpoints from the same settings as training."""
    cfg = dict(
        vars(pc),
        gated_targets=list(pc.gated_targets) or None,
        attn_max_seq_len=pc.attn_max_seq_len if pc.attn_max_seq_len is not None else 17,
    )
    dense = nn_kwargs(cfg)
    nested = pc.name == Position.K
    attention = attention_kwargs(cfg, nested=nested)
    if nested:
        attention.update(max_games=pc.attn_max_games, game_dim=len(pc.attn_history_stats))
    if not pc.nn_head_hidden_overrides:
        # Preserve the legacy manifest's absent-key convention.
        dense.pop("head_hidden_overrides")
        attention.pop("head_hidden_overrides")
    return dense, attention


def get_inference_spec(pos: str) -> dict:
    """Resolve live position callbacks and defaults anew for every request."""
    from src.shared.position_pipeline import build_position_callables

    pc = position_config(pos)
    dense, attention = inference_nn_kwargs(pc)
    pos_lower = pos.lower()
    spec = {
        "targets": pc.targets,
        "specific_features": pc.all_features if pos == Position.K else pc.specific_features,
        "min_games_per_season": pc.min_games_per_season,
        **build_position_callables(pos),
        "model_dir": f"src/{pos_lower}/outputs/models",
        "nn_file": f"{pos_lower}_multihead_nn.pt",
        "nn_kwargs": dense,
        "train_attention_nn": pc.train_attention_nn,
        "attn_nn_file": f"{pos_lower}_attention_nn.pt",
        "attn_static_features": list(pc.attn_static_features),
        "attn_history_stats": list(pc.attn_history_stats),
        "attn_nn_kwargs_static": attention,
        "train_lightgbm": pc.train_lightgbm,
    }
    if pos == Position.K:
        spec.update(
            target_signs=dict(pc.target_signs) if pc.target_signs else None,
            attn_history_structure="nested",
            attn_static_from_df=True,
            attn_kick_stats=list(pc.attn_kick_stats),
            attn_max_games=pc.attn_max_games,
            attn_max_kicks_per_game=pc.attn_max_kicks_per_game,
        )
    else:
        spec.update(
            attn_max_seq_len=attention["max_seq_len"],
            opp_attn_history_stats=list(pc.opp_attn_history_stats),
            opp_attn_max_seq_len=pc.opp_attn_max_seq_len or 17,
            opp_attn_kind=pc.opp_attn_kind,
        )
    return spec
