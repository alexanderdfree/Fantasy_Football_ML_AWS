"""Analysis diagnostics must consume native K/DST frames, not the skill splits.

The loader itself (``src.shared.position_data``) is covered in
``tests/shared/test_position_data.py``; these tests follow its analysis callers.
"""

import pandas as pd
import pytest

from src.config import TEST_SEASONS, TRAIN_SEASONS, VAL_SEASONS
from src.shared import position_data
from src.shared.comparison_scoring import scoring_components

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


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_data_completeness_audit_uses_the_position_loader(monkeypatch, position):
    from src.analysis import analysis_data_completeness as completeness

    monkeypatch.setattr(completeness, "load_position_frames", lambda pos: ("native", pos))
    monkeypatch.setattr(completeness, "read_splits", lambda path: ("skill", path))
    expected = (
        ("native", position) if position in ("K", "DST") else ("skill", completeness.SPLITS_DIR)
    )
    assert completeness._build_frames(position) == expected


@pytest.mark.parametrize("position", ["K", "DST"])
def test_artifact_cli_routes_native_frames_without_ordinary_splits(monkeypatch, position):
    from src.analysis import artifact_eval
    from src.data import split

    monkeypatch.setattr(artifact_eval, "resolve_model_dir", lambda pos, reg: "native-models")
    native = _frames(position)
    monkeypatch.setattr(position_data, "load_position_frames", lambda pos: native)

    def ordinary_read():
        raise AssertionError("native CLI must not need ordinary player splits")

    monkeypatch.setattr(split, "read_splits", ordinary_read)
    calls = []

    def build(pos, train, val, test, **kwargs):
        assert pos == position
        assert kwargs["model_dir"] == "native-models"
        assert train is native[0] and val is native[1] and test is native[2]
        calls.append(pos)
        return test

    monkeypatch.setattr(artifact_eval, "build_test_df_from_artifacts", build)
    artifact_eval._main(["--positions", position])
    assert calls == [position]


def test_artifact_cli_skips_absent_models_but_surfaces_missing_data(monkeypatch, capsys):
    from src.analysis import artifact_eval

    def resolve(pos, reg):
        if pos == "K":
            raise FileNotFoundError("no kicker models")
        return "dst-models"

    def load(pos):
        assert pos == "DST"
        raise FileNotFoundError("missing team inputs")

    monkeypatch.setattr(artifact_eval, "resolve_model_dir", resolve)
    monkeypatch.setattr(position_data, "load_position_frames", load)
    with pytest.raises(FileNotFoundError, match="missing team inputs"):
        artifact_eval._main(["--positions", "K", "DST"])
    assert "no kicker models" in capsys.readouterr().out


@pytest.mark.parametrize("position", ["K", "DST"])
def test_covariate_report_uses_native_frames(monkeypatch, position):
    from src.analysis import covariate_shift as shift
    from src.data import split
    from src.shared import feature_build, registry

    native = _frames(position, 17.0)
    monkeypatch.setattr(position_data, "load_position_frames", lambda pos: native)

    def ordinary_read(path):
        raise AssertionError("native report must not consume ordinary player splits")

    monkeypatch.setattr(split, "read_splits", ordinary_read)
    cfg = {
        "filter_fn": lambda frame: frame,
        "compute_targets_fn": lambda frame: frame,
        "get_feature_columns_fn": lambda: ["native_value"],
        "min_games_per_season": 1,
    }
    monkeypatch.setattr(registry, "get_config", lambda pos: cfg)
    monkeypatch.setattr(
        feature_build, "build_position_features", lambda tr, va, te, *a, **kw: (tr, va, te)
    )
    report = shift.shift_report_for_position(position)
    assert (report["n_train"], report["n_val"], report["n_test"]) == (1, 1, 1)
    assert report["features"][0]["mean_z"] == 0.0


@pytest.mark.parametrize("position", ["QB", "RB", "WR", "TE", "K", "DST"])
def test_ablation_runs_keep_and_cut_on_identical_test_rows(monkeypatch, capsys, position):
    from src.analysis import cohort_analysis
    from src.shared import pipeline, registry
    from src.training.context import current_context

    frames = tuple(
        pd.concat([frame, frame.assign(week=18)], ignore_index=True) for frame in _frames(position)
    )
    cfg = {"native": position}
    native_preps, split_reads, calls, native_runs = [], [], [], []

    def prepare(pos):
        native_preps.append(pos)
        return frames, cfg

    def read_splits(path):
        split_reads.append(path)
        return frames

    def run(train, val, test, seed=42):
        ctx = current_context()
        assert ctx is not None and ctx.seed == seed
        assert ctx.artifact_sink is None and ctx.report_sink is None
        calls.append((train, val, test, seed))
        # Full fantasy points and native DST totals deliberately disagree
        # with the identical component predictions and actuals.
        components = dict.fromkeys(scoring_components(position), 0.0)
        return {
            "test_df": test.assign(
                **components,
                **{f"pred_ridge_{name}": value for name, value in components.items()},
                pred_ridge_total=99.0 if position == "DST" else 0.0,
                fantasy_points=123.0,
            )
        }

    def native_run(pos, config, train, val, test, seed=42):
        assert pos == position and config is cfg
        native_runs.append(pos)
        return run(train, val, test, seed)

    monkeypatch.setattr(position_data, "prepare_native_ablation", prepare)
    monkeypatch.setattr(cohort_analysis, "read_splits", read_splits)
    monkeypatch.setattr(pipeline, "run_pipeline", native_run)
    monkeypatch.setattr(registry, "get_runner", lambda pos: run)
    cohort_analysis.run_ablation([position], "/fixture", 1, 17, seed=7)
    if position in ("K", "DST"):
        # Native positions never touch the skill splits; KEEP and CUT both go
        # through run_pipeline with the prepared config.
        assert native_preps == [position] and native_runs == [position, position]
        assert split_reads == []
    else:
        assert native_preps == [] and native_runs == []
        assert split_reads == ["/fixture"]
    assert len(calls) == 2
    assert calls[0][0]["week"].tolist() == [1, 18]
    assert calls[1][0]["week"].tolist() == [1]
    assert calls[0][1]["week"].tolist() == [1, 18]
    assert calls[1][1]["week"].tolist() == [1]
    assert calls[0][2] is calls[1][2] is frames[2]
    assert calls[0][3] == calls[1][3] == 7
    output = capsys.readouterr().out
    ridge = next(line for line in output.splitlines() if line.strip().startswith("Ridge"))
    assert ridge.split()[1:3] == ["0.000", "0.000"]


def test_ablation_excludes_missing_components_and_detects_equal_size_key_drift():
    from src.analysis.cohort_analysis import _ablation_pair

    frame = pd.concat([_frames("K")[2].assign(week=w) for w in (1, 2, 3)], ignore_index=True)
    frame = frame.assign(
        fg_yard_points=[3.0, float("nan"), 0.0],
        pat_points=1.0,
        fg_misses=0.0,
        xp_misses=0.0,
        pred_ridge_total=[4.0, 1.0, float("nan")],
    )
    keep, cut = _ablation_pair("K", frame, frame.iloc[::-1], 17)
    assert keep.week.tolist() == cut.week.tolist() == [1]
    assert keep.fantasy_points.tolist() == cut.fantasy_points.tolist() == [4.0]
    with pytest.raises(ValueError, match="player-weeks"):
        _ablation_pair("K", frame, frame.assign(player_id="another"), 17)


def test_ablation_ranking_separates_same_week_across_seasons():
    from src.analysis.cohort_analysis import _avg_weekly_ranking

    frame = pd.DataFrame(
        {
            "season": [2024, 2024, 2025, 2025],
            "week": [1] * 4,
            "player_id": ["a", "b", "a", "b"],
            "fantasy_points": [2.0, 1.0, 1.0, 3.0],
            "pred": [1.0, 2.0, 1.0, 3.0],
        }
    )
    assert _avg_weekly_ranking(frame, "pred", 1)[0] == 0.5


def test_cohort_ablation_cli_forwards_seed(monkeypatch):
    from src.analysis import cohort_analysis

    calls = []
    monkeypatch.setattr(
        cohort_analysis, "run_ablation", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    cohort_analysis.main(["late_week", "--ablation", "--positions", "K", "--seed", "7"])
    assert calls[0][0][0] == ["K"]
    assert calls[0][1] == {"seed": 7}
