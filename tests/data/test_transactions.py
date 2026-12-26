"""Transactions remain dated events, independently replayable by league year."""

from datetime import date, datetime

import pandas as pd
import pytest
import requests

from src import config
from src.data import nfl_source, release
from src.data.providers import snapshot
from src.data.transactions import load_transactions
from src.training.context import RunContext, use_context

pytestmark = pytest.mark.unit


def _events(year):
    return pd.DataFrame(
        {
            "season": [year] * 3,
            "date": [date(year, 9, 4), date(year, 9, 4), date(year + 1, 1, 2)],
            "transaction_type": ["waivers", "signings", "other"],
            "transaction_code": ["RL01", "PS01", "SU04"],
            "description": ["Terminated Via Waivers", "Practice Squad", "Suspension Lifted"],
            "gsis_id": ["00-0000001", "00-0000001", None],
            "esb_id": ["ABC123456", "ABC123456", "DEF123456"],
            "full_name": ["A Player", "A Player", "B Player"],
            "from_team": ["LA", None, None],
            "to_team": [None, "LA", None],
        }
    )


def test_independent_years_capture_replay_and_cutoff(tmp_path, monkeypatch):
    calls = []

    def download(url, *, timeout):
        year = int(url.removesuffix(".parquet").split("_")[-1])
        assert url == (
            "https://github.com/nflverse/nflverse-data/releases/download/"
            f"transactions/transactions_{year}.parquet"
        )
        assert timeout > 0
        calls.append(year)
        response = requests.Response()
        response.status_code = 200
        response._content = _events(year).to_parquet(index=False)
        return response

    monkeypatch.setattr(nfl_source.requests, "get", download)
    monkeypatch.setattr(config, "SEASONS", [2025, 2012, 2025])
    directory = tmp_path / "raw" / "provider_sources"
    with use_context(RunContext(tmp_path / "out", tmp_path)):
        with snapshot.capture_provider_sources(directory):
            early = load_transactions(before=datetime(2025, 9, 4, 19))
        assert early["season"].tolist() == [2012] * 3
        assert early["transaction_code"].tolist() == ["RL01", "PS01", "SU04"]
        assert early.iloc[-1]["date"] == pd.Timestamp("2013-01-02")
        assert early.iloc[-1][["gsis_id", "from_team", "to_team"]].isna().all()
        snapshot.verify_provider_snapshot_files(directory)
        monkeypatch.setenv("FF_DATA_RELEASE", "a" * 64)
        pd.testing.assert_frame_equal(load_transactions([2012]), early)
        # The cutoff must never truncate a season on disk.
        assert len(load_transactions([2025])) == 3
        assert len(load_transactions([2025], before=date(2025, 9, 5))) == 2
        for year in (2012, 2025):
            pd.testing.assert_frame_equal(nfl_source.transactions_release(year), _events(year))
        with pytest.raises(release.DataReleaseError, match="transactions_2024"):
            load_transactions([2024])
    assert sorted(calls) == [2012, 2025]


@pytest.mark.parametrize(
    "bad",
    [
        _events(2025).iloc[:0],
        _events(2024),
        _events(2025).drop(columns="to_team"),
        _events(2025).assign(date="invalid"),
        _events(2025).assign(esb_id=None),
    ],
)
def test_invalid_season_never_cached_or_silently_skipped(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(
        nfl_source, "transactions_release", lambda y: bad if y == 2025 else _events(y)
    )
    with pytest.raises(ValueError, match="2025"):
        load_transactions([2013, 2025], tmp_path)
    assert not (tmp_path / "transactions_2025.parquet").exists()


def test_stale_cache_repair_only_when_unpinned(tmp_path, monkeypatch):
    path = tmp_path / "transactions_2025.parquet"
    _events(2024).to_parquet(path)
    calls = []
    monkeypatch.setattr(nfl_source, "transactions_release", lambda y: calls.append(y) or _events(y))
    with release.require_cached_sources(tmp_path), pytest.raises(release.DataReleaseError):
        load_transactions([2025], tmp_path)
    assert calls == []
    assert load_transactions([2025], tmp_path)["season"].unique().tolist() == [2025]
    assert calls == [2025]
    assert pd.read_parquet(path)["season"].unique().tolist() == [2025]


def test_http_failure_does_not_publish_empty_year(tmp_path, monkeypatch):
    response = requests.Response()
    response.status_code = 404
    monkeypatch.setattr(nfl_source, "_sleep", lambda _: pytest.fail("retried a missing season"))
    monkeypatch.setattr(nfl_source.requests, "get", lambda *a, **k: response)
    with pytest.raises(requests.HTTPError):
        load_transactions([2025], tmp_path)
    assert not list(tmp_path.glob("*.parquet"))


def test_retry_precedes_capture_and_dataset_replay_is_read_only(tmp_path, monkeypatch):
    calls = []

    def download(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise requests.Timeout()
        response = requests.Response()
        response.status_code = 503 if len(calls) == 2 else 200
        response._content = _events(2025).to_parquet(index=False)
        return response

    monkeypatch.setattr(nfl_source.requests, "get", download)
    monkeypatch.setattr(nfl_source, "_sleep", lambda _: None)
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    with snapshot.capture_provider_sources(tmp_path / "provider_sources"):
        nfl_source.transactions_release(2025)
    monkeypatch.setenv("FF_DATASET_ID", "a" * 64)
    assert len(load_transactions([2025])) == 3
    assert len(calls) == 3
    assert not list(tmp_path.glob("*.parquet"))
