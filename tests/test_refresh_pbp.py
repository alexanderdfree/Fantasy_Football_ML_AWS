"""Per-build PBP reuse is below the immutable provider capture/replay boundary."""

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context

import pandas as pd
import polars as pl
import pytest

from src.data import dst_scoring, nfl_source
from src.data.providers import snapshot

pytestmark = pytest.mark.unit


@pytest.fixture
def downloads(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("src.config.CACHE_DIR", "data/raw")
    monkeypatch.setattr(snapshot, "_missing", set())
    for name in (
        "FF_CAPTURE_PROVIDER_SOURCES",
        "FF_DATA_RELEASE",
        "FF_DATASET_ID",
        "FF_DATA_FORMAT",
    ):
        monkeypatch.delenv(name, raising=False)
    calls = []

    def fetch(years):
        calls.append(tuple(years))
        return pl.DataFrame(
            {
                "season": [years[0], years[0]],
                "week": [1, 2],
                "kicker_player_id": ["k1", None],
                "punt_blocked": [0.0, 1.0],
                "yardline_100": [19.0, None],
                "epa": [0.1, 0.2],
            }
        )

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", fetch)
    return calls


def test_projection_reuse_preserves_capture_replay_and_source_columns(
    tmp_path, monkeypatch, downloads
):
    cols = (nfl_source.PBP_REDZONE_COLS, dst_scoring.PBP_COLUMNS, nfl_source.PBP_KICKER_COLS)
    expected = [nfl_source.pbp_data([2025], request) for request in cols]
    assert len(downloads) == 3
    downloads.clear()
    captured = tmp_path / "data/raw/provider_sources"
    with snapshot.capture_provider_sources(captured), nfl_source.reuse_refresh_pbp([2025]):
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [
                pool.submit(copy_context().run, nfl_source.pbp_data, [2025], request)
                for request in cols
            ]
            for future, reference in zip(futures, expected, strict=True):
                pd.testing.assert_frame_equal(future.result(), reference, check_exact=True)
        assert downloads == [(2025,)]
    snapshot.verify_provider_snapshot_files(captured)
    assert len(list(captured.glob("*.json"))) == 3
    monkeypatch.setenv("FF_DATASET_ID", "a" * 64)
    with nfl_source.reuse_refresh_pbp([2025]):
        for request, reference in zip(cols, expected, strict=True):
            pd.testing.assert_frame_equal(
                nfl_source.pbp_data([2025], request), reference, check_exact=True
            )
        with pytest.raises(snapshot.SourceUnavailable, match="absent"):
            nfl_source.pbp_data([2025], ("week",))
    assert downloads == [(2025,)]


def test_only_requested_seasons_and_projections_live_until_build_exit(
    downloads, tmp_path, monkeypatch
):
    monkeypatch.setattr(nfl_source.tempfile, "tempdir", str(tmp_path))
    with (
        pytest.raises(RuntimeError, match="build interrupted"),
        nfl_source.reuse_refresh_pbp([2025]),
    ):
        nfl_source.pbp_data([2025], ("week",))
        nfl_source.pbp_data([2025], ("season",))
        nfl_source.pbp_data([2024], ("week",))
        nfl_source.pbp_data([2024, 2025], ("week",))
        assert nfl_source.pbp_data([2025], ("epa",)).columns.tolist() == ["epa"]
        assert downloads == [(2025,), (2024,), (2024, 2025), (2025,)]
        [scratch] = tmp_path.glob("ff-refresh-pbp-*")
        [path] = scratch.glob("*.parquet")
        assert "epa" not in pl.read_parquet_schema(path)
        raise RuntimeError("build interrupted")
    assert not scratch.exists()
    with nfl_source.reuse_refresh_pbp([2025]):
        nfl_source.pbp_data([2025], ("week",))
    nfl_source.pbp_data([2025], ("week",))
    assert len(downloads) == 6
