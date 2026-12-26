"""Unit tests for the nflreadpy → pandas boundary shim (``src/data/nfl_source.py``).

These mock ``nflreadpy``'s ``load_*`` functions with small Polars frames so the
shim's schema-reconciliation logic (renames, ``player_id`` aliasing, PBP column
projection, Polars→pandas conversion) is exercised without any network access.
This is where the legacy-weekly rename contract lives after the migration unified
the loader's weekly path (see tests/test_data_loader.py).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import polars as pl
import pytest
import requests

import src.data.nfl_source as nfl_source
from src.data.providers import snapshot
from src.data.release import DataReleaseError


@pytest.mark.unit
def test_weekly_data_harmonizes_modern_schema(monkeypatch):
    """The modern ``stats_player`` columns get renamed to the legacy weekly
    names the pipeline keys on, and the result is a pandas frame."""
    modern = pl.DataFrame(
        {
            "player_id": ["P00"],
            "season": [2023],
            "week": [1],
            "team": ["KC"],
            "passing_interceptions": [1],
            "sacks_suffered": [2],
            "sack_yards_lost": [14],
        }
    )
    monkeypatch.setattr(
        nfl_source._nflreadpy,
        "load_player_stats",
        lambda seasons, summary_level="week": modern,
    )

    out = nfl_source.weekly_data([2023])

    assert isinstance(out, pd.DataFrame)
    assert {"recent_team", "interceptions", "sacks", "sack_yards"} <= set(out.columns)
    # Pre-rename names must not survive (they'd diverge from downstream schema).
    assert {"team", "passing_interceptions", "sacks_suffered", "sack_yards_lost"}.isdisjoint(
        out.columns
    )
    assert out.iloc[0]["recent_team"] == "KC"
    assert out.iloc[0]["interceptions"] == 1


@pytest.mark.unit
@pytest.mark.parametrize("name", ["rosters", "rosters_weekly"])
def test_roster_adapters_preserve_status_and_expose_player_id(monkeypatch, name):
    """Both adapters normalize NumPy seasons and preserve weekly rows when present."""
    records = pl.DataFrame(
        {
            "gsis_id": ["00-0000001", "00-0000001"],
            "season": [2023, 2023],
            "week": [1, 2],
            "position": ["RB", "RB"],
            "team": ["KC", "KC"],
            "status": ["ACT", "INA"],
        }
    )
    if name == "rosters":
        records = records.head(1)

    def strict_loader(seasons):
        assert seasons == [2023, 2024]
        assert all(type(s) is int for s in seasons)
        return records

    monkeypatch.setattr(nfl_source._nflreadpy, f"load_{name}", strict_loader)
    out = getattr(nfl_source, name)([np.int64(2023), np.int64(2024)])
    expected = records.to_pandas()
    expected["player_id"] = expected["gsis_id"]
    pd.testing.assert_frame_equal(out, expected)


@pytest.mark.unit
def test_pbp_data_selects_only_requested_columns(monkeypatch):
    """``pbp_data`` projects to the requested columns before converting — this
    replaces nfl_data_py's removed ``columns=``/``downcast=`` params."""
    pbp = pl.DataFrame(
        {
            "season": [2023],
            "season_type": ["REG"],
            "week": [1],
            "posteam": ["KC"],
            "yardline_100": [5],
            "rusher_player_id": ["R1"],
            "receiver_player_id": [None],
            "pass_attempt": [0],
            "play_type": ["run"],
            "two_point_attempt": [0],
            "extra_unused_col": [99],
        }
    )
    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", lambda seasons: pbp)

    out = nfl_source.pbp_data([2023], nfl_source.PBP_REDZONE_COLS)

    assert isinstance(out, pd.DataFrame)
    assert set(out.columns) == set(nfl_source.PBP_REDZONE_COLS)
    assert "extra_unused_col" not in out.columns


@pytest.mark.unit
def test_pbp_data_tolerates_missing_columns(monkeypatch):
    """A season missing a requested PBP column degrades to the available subset
    rather than raising (mirrors the per-year try/except in the consumers)."""
    pbp = pl.DataFrame({"season": [2023], "week": [1], "posteam": ["KC"]})
    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", lambda seasons: pbp)

    out = nfl_source.pbp_data([2023], nfl_source.PBP_REDZONE_COLS)

    assert set(out.columns) <= set(nfl_source.PBP_REDZONE_COLS)
    assert "season" in out.columns


@pytest.mark.unit
def test_teams_passthrough_has_logo_columns(monkeypatch):
    """``load_teams`` already exposes ``team_abbr`` + ``team_logo_espn``; the
    shim passes them through unchanged so dst/data.py's logo map is untouched."""
    teams = pl.DataFrame(
        {
            "team_abbr": ["KC", "OAK"],
            "team_logo_espn": ["https://example.test/kc.png", "https://example.test/oak.png"],
        }
    )
    monkeypatch.setattr(
        nfl_source._nflreadpy,
        "load_teams",
        lambda *, current=True: teams.head(1) if current else teams,
    )

    out = nfl_source.teams()

    assert isinstance(out, pd.DataFrame)
    assert {"team_abbr", "team_logo_espn"} <= set(out.columns)
    assert out["team_abbr"].tolist() == ["KC", "OAK"]
    assert out.iloc[0]["team_logo_espn"].endswith("kc.png")


@pytest.fixture
def legacy_snaps(monkeypatch):
    legacy = pl.DataFrame({"season": [2013, 2014], "week": [1, 2], "offense_snaps": [0.0, 25.0]})
    monkeypatch.setattr(nfl_source._nflreadpy, "load_snap_counts", lambda seasons: legacy)
    return legacy.to_pandas()


@pytest.mark.unit
def test_snap_counts_captures_verified_2012_without_changing_later_rows(
    tmp_path, monkeypatch, legacy_snaps
):
    source = pd.DataFrame(
        {"season": [2012], "week": [1], "offense_snaps": [13], "gsis_id": ["00-0000001"]}
    )
    response = requests.Response()
    response.status_code = 200
    response._content = source.to_parquet(index=False)
    digest = hashlib.sha256(response.content).hexdigest()
    monkeypatch.setattr(nfl_source, "_SNAPS_2012_SHA256", digest)

    def get(url, timeout):
        assert url.endswith("/snap_counts_new_2012.parquet") and timeout > 0
        return response

    monkeypatch.setattr(requests, "get", get)
    with snapshot.capture_provider_sources(tmp_path):
        result = nfl_source.snap_counts([np.int64(2012), 2013, 2014])
    assert result.iloc[0].to_dict() == {"season": 2012, "week": 1, "offense_snaps": 13.0}
    pd.testing.assert_frame_equal(result.iloc[1:].reset_index(drop=True), legacy_snaps)
    snapshot.verify_provider_snapshot_files(tmp_path)
    records = {json.loads(p.read_text())["loader"]: p for p in tmp_path.glob("*.json")}
    assert set(records) == {"snap_counts", "_snap_counts_2012"}
    supplement = records["_snap_counts_2012"]
    assert json.loads(supplement.read_text())["request"] == {"expected_sha256": digest}
    pd.testing.assert_frame_equal(pd.read_parquet(supplement.with_suffix(".parquet")), source)


@pytest.mark.unit
def test_2012_supplement_skipped_if_unrequested_already_present_or_replaying(
    tmp_path, monkeypatch, legacy_snaps
):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected provider fetch")

    monkeypatch.setattr(nfl_source, "_snap_counts_2012", unexpected)
    pd.testing.assert_frame_equal(nfl_source.snap_counts([2013, 2014]), legacy_snaps)
    present = legacy_snaps.assign(season=[2012, 2013])
    monkeypatch.setattr(
        nfl_source._nflreadpy, "load_snap_counts", lambda seasons: pl.from_pandas(present)
    )
    pd.testing.assert_frame_equal(nfl_source.snap_counts([2012, 2013]), present)

    # Recreate the old provider key with 2012 requested but no 2012 rows.
    @snapshot.snapshot_source
    def snap_counts(seasons):
        return legacy_snaps

    with snapshot.capture_provider_sources(tmp_path / "provider_sources"):
        snap_counts([2012, 2013, 2014])
    monkeypatch.setattr(nfl_source._nflreadpy, "load_snap_counts", unexpected)
    monkeypatch.setattr(snapshot, "_raw_root", lambda: tmp_path)
    monkeypatch.setenv("FF_DATA_RELEASE", "a" * 64)
    pd.testing.assert_frame_equal(nfl_source.snap_counts([2012, 2013, 2014]), legacy_snaps)


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["changed", "unavailable"])
def test_2012_supplement_fails_closed_without_fabricating_participation(
    monkeypatch, legacy_snaps, capsys, failure
):
    def get(url, timeout):
        if failure == "unavailable":
            raise requests.Timeout()
        response = requests.Response()
        response.status_code = 200
        response._content = b"unverified bytes"
        return response

    monkeypatch.setattr(requests, "get", get)
    pd.testing.assert_frame_equal(nfl_source.snap_counts([2012, 2013, 2014]), legacy_snaps)
    assert "2012 snap coverage remains unknown" in capsys.readouterr().out


@pytest.mark.unit
@pytest.mark.parametrize("error", [snapshot.SourceUnavailable, DataReleaseError])
def test_2012_supplement_never_masks_integrity_failures(monkeypatch, legacy_snaps, error):
    def fail(digest):
        raise error("invalid snapshot")

    monkeypatch.setattr(nfl_source, "_snap_counts_2012", fail)
    with pytest.raises(error, match="invalid snapshot"):
        nfl_source.snap_counts([2012, 2013, 2014])


def _hung(seasons):
    raise ConnectionError(
        "Failed to download play_by_play_2012.parquet: HTTPSConnectionPool(...): "
        "Read timed out. (read timeout=120)"
    )


def _http_failure(status):
    import requests

    class _Response:
        status_code = status

    def loader(seasons):
        cause = requests.exceptions.HTTPError(f"{status} error", response=_Response())
        raise ConnectionError(f"Failed to download: {status}") from cause

    return loader


@pytest.mark.unit
def test_pbp_data_retries_a_hung_download_then_succeeds(monkeypatch):
    """The first request after the session idles hangs until the read timeout;
    the next attempt runs on a fresh connection (seven refresh-splits runs)."""
    pbp = pl.DataFrame({"season": [2012], "week": [1], "posteam": ["KC"], "epa": [0.1]})
    calls: list[list[int]] = []
    naps: list[float] = []

    def flaky(seasons):
        calls.append(list(seasons))
        if len(calls) == 1:
            _hung(seasons)
        return pbp

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", flaky)
    monkeypatch.setattr(nfl_source, "_sleep", naps.append)
    out = nfl_source.pbp_data([2012], ("season", "week", "posteam"))
    assert list(out.columns) == ["season", "week", "posteam"] and len(out) == 1
    assert calls == [[2012], [2012]]
    assert naps == [nfl_source._PBP_RETRY_BACKOFF_S]


@pytest.mark.unit
def test_pbp_download_gives_up_after_the_configured_retries(monkeypatch):
    attempts: list[list[int]] = []

    def always_hangs(seasons):
        attempts.append(list(seasons))
        _hung(seasons)

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", always_hangs)
    monkeypatch.setattr(nfl_source, "_sleep", lambda s: None)
    with pytest.raises(ConnectionError):
        nfl_source._load_pbp_with_retry([2013])
    assert len(attempts) == nfl_source._PBP_MAX_RETRIES + 1


@pytest.mark.unit
def test_pbp_download_does_not_retry_a_missing_season_file_but_does_retry_a_5xx(monkeypatch):
    """nflreadpy wraps a 404 in the same ConnectionError as a hang; the response on
    the cause chain tells them apart."""
    attempts: list[list[int]] = []
    missing = _http_failure(404)

    def track_missing(seasons):
        attempts.append(list(seasons))
        missing(seasons)

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", track_missing)
    monkeypatch.setattr(nfl_source, "_sleep", lambda s: None)
    with pytest.raises(ConnectionError):
        nfl_source._load_pbp_with_retry([1999])
    assert len(attempts) == 1

    served: list[list[int]] = []
    gateway = _http_failure(502)

    def flaky_gateway(seasons):
        served.append(list(seasons))
        if len(served) == 1:
            gateway(seasons)
        return pl.DataFrame({"season": [2012]})

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", flaky_gateway)
    out = nfl_source._load_pbp_with_retry([2012])
    assert len(served) == 2 and out.height == 1


@pytest.mark.unit
def test_pbp_download_does_not_retry_other_errors(monkeypatch):
    def bad_input(seasons):
        raise ValueError("Failed to parse data")

    monkeypatch.setattr(nfl_source._nflreadpy, "load_pbp", bad_input)
    monkeypatch.setattr(nfl_source, "_sleep", lambda s: None)
    with pytest.raises(ValueError):
        nfl_source._load_pbp_with_retry([2012])
