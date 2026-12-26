"""Native K/DST frames must reach the shared offline-diagnostic loaders."""

import pandas as pd
import pytest

from src.config import TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.shared import position_data

pytestmark = pytest.mark.unit


def _frames(position, value=1.0):
    return tuple(
        pd.DataFrame(
            {
                "player_id": [position],
                "position": [position],
                "season": [season],
                "week": [1],
                "fantasy_points": [value],
                "native_value": [value],
            }
        )
        for season in (TRAIN_SEASONS[-1], VAL_SEASONS[0], TEST_SEASONS[0])
    )


@pytest.mark.parametrize("position", ["K", "DST"])
def test_native_loader_derives_real_targets_before_splitting(monkeypatch, position):
    import importlib

    data = importlib.import_module(f"src.{position.lower()}.data")
    features = importlib.import_module(f"src.{position.lower()}.features")
    raw = pd.concat(_frames(position), ignore_index=True)
    games = 1  # fewer than the fit threshold, still needed by inner validation
    raw = pd.concat([raw.assign(week=week) for week in range(1, games + 1)], ignore_index=True)
    if position == "K":
        raw = raw.assign(fg_yards_made=70.0, pat_made=2.0, fg_missed=1.0, pat_missed=0.0)
        monkeypatch.setattr(data, "load_kicks", lambda frame: pytest.fail("unused history"))
        expected_points = 8.0
    else:
        raw = raw.assign(
            points_allowed=21.0,
            yards_allowed=350.0,
            def_sacks=2.0,
            def_ints=1.0,
            def_fumble_rec=0.0,
            def_fumbles_forced=0.0,
            def_safeties=0.0,
            def_tds=0.0,
            def_blocked_kicks=0.0,
            special_teams_tds=0.0,
        )
        expected_points = 3.0

    def load(*, impute_context):
        assert impute_context is False
        return raw

    monkeypatch.setattr(data, "load_data" if position == "K" else "build_data", load)

    def compute_features(frame):
        assert len(frame) == 3 * games  # features see full history before splitting
        assert frame["fantasy_points"].eq(expected_points).all()
        frame["feature_ready"] = True

    monkeypatch.setattr(features, "compute_features", compute_features)
    frames = position_data.load_position_frames(position, impute_context=False)
    for frame, season in zip(
        frames, (TRAIN_SEASONS[-1], VAL_SEASONS[0], TEST_SEASONS[0]), strict=True
    ):
        assert frame["season"].tolist() == [season] * games
        assert frame["feature_ready"].all()
        assert frame["fantasy_points"].eq(expected_points).all()


def test_native_ablation_preserves_full_kick_history_and_config(monkeypatch):
    from src.k import data, features, targets
    from src.k import run_pipeline as runner
    from src.shared import registry

    full = pd.concat(_frames("K"), ignore_index=True)
    kicks = pd.DataFrame({"kick_distance": [30.0, 40.0]})
    cfg = {
        "attn_kick_stats": ["kick_distance"],
        "attn_max_games": 2,
        "attn_max_kicks_per_game": 3,
        "fill_nans_fn": runner.CONFIG["fill_nans_fn"],
    }
    monkeypatch.setattr(data, "load_data", lambda *, impute_context: full)
    monkeypatch.setattr(targets, "compute_targets", lambda frame: frame)
    monkeypatch.setattr(features, "compute_features", lambda frame: None)
    monkeypatch.setattr(registry, "get_config", lambda pos: cfg)

    def load_kicks(frame):
        assert frame is full  # before the K training-row filter, not concatenated splits
        return kicks

    monkeypatch.setattr(data, "load_kicks", load_kicks)
    actual_splits, actual_cfg = position_data.prepare_native_ablation("K")
    builder = actual_cfg["attn_history_builder_fn"]
    assert [f["season"].item() for f in actual_splits] == [2023, 2024, 2025]
    assert actual_cfg["fill_nans_fn"].keywords["fill_nans_fn"] is cfg["fill_nans_fn"]
    assert builder.keywords["kicks_df"] is kicks
    assert builder.keywords["max_games"] == 2
    assert builder.keywords["max_kicks_per_game"] == 3
    assert "attn_history_builder_fn" not in cfg


@pytest.mark.parametrize(
    "pos,stat",
    [
        ("QB", "passing_yards"),
        ("RB", "rushing_yards"),
        ("WR", "receiving_yards"),
        ("TE", "receiving_yards"),
    ],
)
def test_offensive_filter(pos, stat):
    from src.shared.position_pipeline import build_position_callables
    from tests.shared.position_fixtures import check_position_filter

    check_position_filter(build_position_callables(pos)["filter_fn"], pos, stat)


def test_backfield_totals_before_games_filter():
    players = pd.DataFrame(
        {
            "recent_team": ["KC", "KC", "KC", "BUF", "KC", "KC"],
            "season": [2023] * 6,
            "week": [1, 1, 1, 1, 2, 2],
            "targets": [4, 6, 1, 5, 0, 0],
            "carries": [15, 8, 3, 20, 0, 0],
        }
    )
    expected = pd.DataFrame(
        {
            "recent_team": ["BUF", "KC", "KC"],
            "season": [2023] * 3,
            "week": [1, 1, 2],
            "team_rb_targets": [5, 11, 0],
            "team_rb_carries": [20, 26, 0],
        }
    )
    actual = position_data.compute_team_rb_totals(players).sort_values(["recent_team", "week"])
    pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected, check_like=True)


@pytest.mark.parametrize("position", ["K", "DST"])
def test_native_development_inputs_stop_before_confirmation(monkeypatch, position):
    import importlib

    runner = importlib.import_module(f"src.{position.lower()}.run_pipeline")
    full = pd.concat(_frames(position), ignore_index=True).assign(is_home=1)
    loader = "load_data" if position == "K" else "build_data"
    monkeypatch.setattr(f"src.{position.lower()}.data.{loader}", lambda *, impute_context: full)

    def verify_cutoff(frame):
        assert frame.season.tolist() == [2023]
        return frame

    monkeypatch.setattr(f"src.{position.lower()}.targets.compute_targets", verify_cutoff)
    monkeypatch.setattr(f"src.{position.lower()}.features.compute_features", verify_cutoff)
    if position == "K":
        from src.k import data

        kicks = full[["player_id", "season", "week"]].copy()
        monkeypatch.setattr(data, "reconstruct_kicker_kicks_from_pbp", lambda seasons: kicks)
    frame, cfg = position_data.native_frame_and_config(position, runner.CONFIG, through=2023)
    assert frame.season.tolist() == [2023]
    if position == "K":
        assert cfg["attn_history_builder_fn"].keywords["kicks_df"].season.tolist() == [2023]
    assert len(full) == 3
