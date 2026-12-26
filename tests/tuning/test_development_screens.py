"""A/B screens restrict the selection population before fitting or aggregating."""

from types import SimpleNamespace

import pandas as pd
import pytest

from src.tuning import ab_harness as ab
from src.tuning import development
from src.tuning import feature_selection as fs
from src.tuning import warmstart_walkforward as warm

pytestmark = pytest.mark.unit


def _history():
    return pd.DataFrame(
        {
            "season": [2020, 2021, 2022, 2023, 2023, 2024, 2025],
            "season_type": ["REG"] * 4 + ["POST", "REG", "REG"],
            "player_id": ["x"] * 7,
            "week": [1] * 7,
        }
    )


@pytest.mark.parametrize("season", [2022, 2023])
def test_ordinary_arms_share_development_rows_before_injection(monkeypatch, season):
    monkeypatch.setenv(development.SEASON_ENV, str(season))

    def read(path):
        assert path.name == "train.parquet"
        return _history()

    monkeypatch.setattr("src.data.split.read_split", read)

    def mark(*frames):
        return tuple(df.assign(marked=True) for df in frames)

    base = ab._screen_inputs(ab.Variant("base"))
    injected = ab._screen_inputs(ab.Variant("feature", frame_injector=mark))
    assert [list(df.season) for df in base] == [
        list(range(2020, season - 1)),
        [season - 1],
        [season],
    ]
    for control, candidate in zip(base, injected, strict=True):
        assert candidate.marked.all()
        pd.testing.assert_frame_equal(control, candidate.drop(columns="marked"))


@pytest.mark.parametrize("season", [2021, 2024, 2025, 2026])
def test_cannot_retarget_selection_via_environment(monkeypatch, season):
    monkeypatch.setenv(development.SEASON_ENV, str(season))
    with pytest.raises(ValueError, match="Development season"):
        ab.resolve_spec("src.tuning.ab_feature_screen")


def test_reject_injectors_that_replace_the_score_year(monkeypatch):
    monkeypatch.setattr(ab, "general_frames", lambda: development.screen_frames(_history()))

    def inject(tr, va, te):
        return tr, va, te.assign(season=2025)

    with pytest.raises(ValueError, match="declared development split"):
        ab._screen_inputs(ab.Variant("invalid", frame_injector=inject))


def test_reject_scheduler_confirmation_frames_before_dispatch():
    from src.tuning.ablate_scheduler_type import run_position

    history = _history()
    legacy = (
        history[history.season <= 2023],
        history[history.season == 2024],
        history[history.season == 2025],
    )
    with pytest.raises(ValueError, match="declared development split"):
        run_position("RB", [42], frames=legacy)


def test_replay_requires_explicit_historical_spec_and_year(monkeypatch):
    stale = ab.Variant("historical", retrospective_origin=2025)
    mixed = SimpleNamespace(VARIANTS=[ab.Variant("base"), stale], POSITIONS=["QB"])
    with pytest.raises(ValueError, match="cannot mix"):
        ab.resolve_spec(mixed)
    history = _history().query('season_type == "REG"')
    frames = (
        history[history.season <= 2023],
        history[history.season == 2024],
        history[history.season == 2025],
    )
    monkeypatch.setattr(ab, "_retrospective_splits", lambda: frames)
    spec = ab.resolve_spec("src.tuning.ab_oline_confirm")
    for variant in spec.variants.values():
        assert variant.evaluation_split()["role"] == "retrospective"
        if variant.name.endswith("_base"):
            assert ab._screen_inputs(variant)[2].season.tolist() == [variant.retrospective_origin]


def test_warm_start_uses_training_parquet_only(monkeypatch):
    paths = []
    monkeypatch.setattr(warm, "read_split", lambda path: paths.append(path) or _history())
    warm._load_full_featured_frame(retrospective=False)
    assert len(paths) == 1 and paths[0].endswith("/train.parquet")


def test_stale_confirmation_results_cannot_seed_feature_selection(tmp_path):
    report = tmp_path / "rb.json"
    report.write_text('{"suggested_cut":["rolling"]}')
    with pytest.raises(ValueError, match="evaluation split"):
        fs._load_stage1(tmp_path, "RB")
    report.write_text('{"evaluation_split":{"role":"retrospective","season":2025}}')
    with pytest.raises(ValueError, match="evaluation split"):
        fs._load_stage1(tmp_path, "RB")
    report.write_text('{"evaluation_split":{"role":"development","season":2023}}')
    assert fs._load_stage1(tmp_path, "RB")["evaluation_split"] == development.development_split()


@pytest.mark.usefixtures("launch_bucket")
def test_stale_scheduler_results_cannot_enter_rollup(monkeypatch, tmp_path):
    from src.tuning import aggregate_scheduler

    monkeypatch.setattr(aggregate_scheduler.boto3, "client", lambda *_: object())
    monkeypatch.setattr(aggregate_scheduler, "_download", lambda *_: {"summary": {}})
    with pytest.raises(ValueError, match="evaluation split"):
        aggregate_scheduler.main(["--positions", "K", "--local-dir", str(tmp_path)])
