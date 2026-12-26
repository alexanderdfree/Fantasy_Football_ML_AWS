from types import SimpleNamespace

import pytest

from src.analysis import profile_feature_build as profile
from src.shared import pipeline
from src.shared.registry import ALL_POSITIONS

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("position", ALL_POSITIONS)
def test_uncached_profile_uses_runner_inputs(position, monkeypatch):
    frames = (object(), object(), object())
    cfg = {}
    if position in {"K", "DST"}:
        native = SimpleNamespace(frames=frames, bindings={"runtime": True})
        runner = profile.importlib.import_module(f"src.{position.lower()}.run_pipeline")
        monkeypatch.setattr(runner, "provide_dataset", lambda config: native)
    else:
        monkeypatch.setattr(profile, "_load_general_splits", lambda: frames)
    monkeypatch.setattr(pipeline, "_prepare_position_data_uncached", lambda *args: args)
    expected = {"runtime": True} if position in {"K", "DST"} else {}
    assert profile._prepare(position, cfg) == (position, expected, *frames)


def test_profile_cli_writes_stats_and_propagates_failed_positions(tmp_path, capsys, monkeypatch):
    def prepare(position, cfg):
        if position == "TE":
            raise ValueError("no splits")
        return SimpleNamespace(train=[1, 2])

    monkeypatch.setattr(profile, "_prepare", prepare)
    assert profile.main(["rb", "te", "-j", "1", "--output-dir", str(tmp_path)]) == 1
    assert (tmp_path / "RB.prof").stat().st_size > 0
    assert not (tmp_path / "TE.prof").exists()
    text = capsys.readouterr().out
    assert "2 training rows" in text
    assert "TE preparation failed: no splits" in text
