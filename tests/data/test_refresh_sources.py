"""Release producers can overlap I/O without coalescing snapshot identities."""

import json
from threading import Barrier

import pandas as pd
import polars as pl
import pytest

from src import config
from src.data import dst_scoring, loader, nfl_source, redzone_pbp
from src.data.providers import snapshot

pytestmark = pytest.mark.unit


def test_one_pbp_download_per_season_preserves_independent_captures(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    directory = tmp_path / "provider_sources"
    seasons = [2024, 2023]
    requests = []
    both_downloading = Barrier(2, timeout=5)

    def download(years):
        (year,) = years
        requests.append(year)
        both_downloading.wait()
        play = dict.fromkeys(dst_scoring.PBP_COLUMNS, 0)
        play.update(
            season=year,
            week=1,
            season_type="REG",
            game_id=str(year),
            home_team="SEA",
            away_team="MIN",
            posteam="SEA",
            defteam="MIN",
            td_team=None,
            play_type="run",
            rusher_player_id="a",
            receiver_player_id=None,
            pass_attempt=0,
            yardline_100=2,
            kicker_player_id="b",
            unused_field=41,
        )
        return pl.DataFrame([play])

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", download)
    with snapshot.capture_provider_sources(directory), nfl_source.reuse_refresh_pbp(seasons):
        redzone = redzone_pbp.reconstruct_redzone_from_pbp(seasons, cache_dir=str(tmp_path))
        scoring = dst_scoring.load_dst_scoring_events(seasons, tmp_path)
        for year in seasons:
            kicks = nfl_source.pbp_data([year], nfl_source.PBP_KICKER_COLS)
            assert kicks["kicker_player_id"].tolist() == ["b"]
            assert "rusher_player_id" not in kicks and "kick_distance" not in kicks
    assert sorted(requests) == sorted(seasons)
    assert redzone["season"].tolist() == seasons
    assert redzone["inside5_carries"].tolist() == [1, 1]
    assert len(scoring) == 4
    snapshot.verify_provider_snapshot_files(directory)
    records = [json.loads(path.read_text()) for path in directory.glob("*.json")]
    projections = (nfl_source.PBP_REDZONE_COLS, dst_scoring.PBP_COLUMNS, nfl_source.PBP_KICKER_COLS)
    assert {(r["request"]["seasons"][0], tuple(r["request"]["cols"])) for r in records} == {
        (year, cols) for year in seasons for cols in projections
    }

    monkeypatch.setenv("FF_DATASET_ID", "a" * 64)
    for year in seasons:
        for cols in projections:
            replay = nfl_source.pbp_data([year], cols)
            assert replay["season"].tolist() == [year]
            assert list(replay) == [c for c in cols if c in replay]
    assert sorted(requests) == sorted(seasons)


def test_pbp_reuse_is_local_to_one_build_and_only_for_known_projections(monkeypatch):
    calls = []

    def download(years):
        calls.append(years)
        return pl.DataFrame({"season": years, "extra": [len(calls)] * len(years)})

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", download)
    with nfl_source.reuse_refresh_pbp([2024]):
        nfl_source.pbp_data([2024], nfl_source.PBP_REDZONE_COLS)
        nfl_source.pbp_data([2024], nfl_source.PBP_KICKER_COLS)
        assert nfl_source.pbp_data([2024], ("extra",))["extra"].tolist() == [2]
        nfl_source.pbp_data([2024, 2025], ("season",))
    nfl_source.pbp_data([2024], ("season",))
    assert calls == [[2024], [2024], [2024, 2025], [2024]]


def test_team_week_fetches_overlap_with_ordered_results_and_capture(tmp_path, monkeypatch):
    seasons = [2024, 2022, 2023]
    all_downloading = Barrier(len(seasons), timeout=5)

    @snapshot.snapshot_source
    def team_week_stats_release(season):
        all_downloading.wait()
        return pd.DataFrame({"season": [season]})

    monkeypatch.setattr(nfl_source, "team_week_stats_release", team_week_stats_release)
    directory = tmp_path / "provider_sources"
    with snapshot.capture_provider_sources(directory):
        frame = loader.load_team_week_stats(seasons, cache_dir=str(tmp_path))
    assert frame["season"].tolist() == seasons
    assert len(list(directory.glob("*.json"))) == len(seasons)
    snapshot.verify_provider_snapshot_files(directory)
