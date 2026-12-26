"""Shared schedule, player ID and red-zone source boundaries on live builds."""

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import polars as pl
import pytest

from src.data import nfl_source, redzone_pbp
from src.data.providers.snapshot import live_provider_sources

pytestmark = pytest.mark.unit


def _failure(status, headers=None):
    error = ConnectionError("nflreadpy failed to download a shared file")
    cause = RuntimeError("HTTP error")
    cause.response = SimpleNamespace(status_code=status, headers=headers or {})
    error.__cause__ = cause
    return error


@pytest.mark.parametrize("status", [404, 408, 429, 502, None])
def test_transient_schedule_download_retries_then_recovers(monkeypatch, status):
    waits = []
    mock = Mock(side_effect=[_failure(status), TimeoutError(), pl.DataFrame({"season": [2026]})])
    monkeypatch.setattr(nfl_source._nflreadpy, "load_schedules", mock)
    monkeypatch.setattr(nfl_source, "_sleep", waits.append)
    with live_provider_sources():
        assert nfl_source.schedules([2026]).season.tolist() == [2026]
    assert waits == [2, 5]
    assert mock.call_count == 3


@pytest.mark.parametrize("status,calls", [(404, 3), (403, 1), (401, 1), (500, 3)])
def test_persistent_schedule_failure_still_stops_publication(monkeypatch, status, calls):
    mock = Mock(side_effect=_failure(status))
    monkeypatch.setattr(nfl_source._nflreadpy, "load_schedules", mock)
    monkeypatch.setattr(nfl_source, "_sleep", lambda _: None)
    with live_provider_sources(), pytest.raises(ConnectionError):
        nfl_source.schedules([2026])
    assert mock.call_count == calls


def test_player_ids_retry_temporary_503_and_preserve_schema(monkeypatch):
    waits = []
    ids = pl.DataFrame({"sleeper_id": ["10"], "gsis_id": ["active"]})
    mock = Mock(side_effect=[_failure(503), ids])
    monkeypatch.setattr(nfl_source._nflreadpy, "load_ff_playerids", mock)
    monkeypatch.setattr(nfl_source, "_sleep", waits.append)
    with live_provider_sources():
        pd.testing.assert_frame_equal(nfl_source.player_ids(), ids.to_pandas())
    assert waits == [2]
    assert mock.call_count == 2


@pytest.mark.parametrize(
    "failure,calls", [(_failure(503), 3), (_failure(403), 1), (ValueError("parse error"), 1)]
)
def test_player_ids_fail_after_bounded_retries_or_immediately_on_bad_data(
    monkeypatch, failure, calls
):
    mock = Mock(side_effect=failure)
    monkeypatch.setattr(nfl_source._nflreadpy, "load_ff_playerids", mock)
    monkeypatch.setattr(nfl_source, "_sleep", lambda _: None)
    with live_provider_sources(), pytest.raises(type(failure)):
        nfl_source.player_ids()
    assert mock.call_count == calls


def test_schedule_retry_respects_rate_limit(monkeypatch):
    mock = Mock(
        side_effect=[_failure(429, {"Retry-After": "8"}), _failure(429, {"Retry-After": "60"})]
    )
    waits = []
    monkeypatch.setattr(nfl_source._nflreadpy, "load_schedules", mock)
    monkeypatch.setattr(nfl_source, "_sleep", waits.append)
    with live_provider_sources(), pytest.raises(ConnectionError):
        nfl_source.schedules([2026])
    assert waits == [8]


def test_redzone_coverage_distinguishes_zero_touches_missing_team_and_failed_pull(
    monkeypatch, tmp_path
):
    played = pd.DataFrame({"season": 2026, "week": [1, 2], "home_team": "SEA", "away_team": "NE"})
    monkeypatch.setattr(nfl_source, "pbp_data", Mock(side_effect=ConnectionError("provider down")))
    assert redzone_pbp.reconstruct_redzone_from_pbp([2026], cache_dir=str(tmp_path)).empty
    assert redzone_pbp.redzone_coverage(tmp_path, 2026, played) == {
        "status": "unavailable",
        "observed": 0,
        "expected": 2,
    }

    # Both teams had documented rushing plays in week 1, all outside the
    # red zone. The away team's second game is missing from the extract.
    pbp = pd.DataFrame(
        {
            "season": 2026,
            "season_type": "REG",
            "week": [1, 1, 2],
            "posteam": ["SEA", "NE", "SEA"],
            "rusher_player_id": ["p1", "p2", "p1"],
            "receiver_player_id": None,
            "pass_attempt": 0,
            "play_type": "run",
            "yardline_100": 50,
            "two_point_attempt": 0,
        }
    )
    monkeypatch.setattr(nfl_source, "pbp_data", lambda *args: pbp)
    result = redzone_pbp.reconstruct_redzone_from_pbp([2026], cache_dir=str(tmp_path))
    assert result.redzone_carries.eq(0).all()
    assert redzone_pbp.redzone_coverage(tmp_path, 2026, played) == {
        "status": "partial",
        "observed": 1,
        "expected": 2,
    }
    assert redzone_pbp.redzone_coverage(tmp_path, 2026, played.iloc[:1])["status"] == "available"
