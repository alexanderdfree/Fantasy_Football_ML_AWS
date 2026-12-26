"""Live team fetches may overlap, but reconciliation must follow the slate."""

from threading import Event

import pytest

from src.data import espn_live

pytestmark = pytest.mark.unit


def test_rosters_overlap_keep_last_team_and_report_failed_fetch(monkeypatch):
    second = Event()
    calls = []

    def get(url):
        team = url.split("/")[-2]
        calls.append(team)
        if team == "1":
            assert second.wait(5)
        elif team == "2":
            second.set()
        else:
            raise TimeoutError
        player = {"id": "10", "position": {"abbreviation": "WR"}}
        return {"season": {"year": 2026}, "athletes": [{"items": [player]}]}

    monkeypatch.setattr(espn_live, "_get_json", get)
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", lambda: {"10": "00-A"})
    frame = espn_live.fetch_active_rosters(
        {"1": "ATL", "": "NYJ", "2": "BUF", "3": "CHI"}, season=2026
    )
    assert sorted(calls) == ["1", "2", "3"]
    assert frame["recent_team"].tolist() == ["BUF"]
    metadata = frame.attrs["source_metadata"]
    assert metadata["parsed_players"] == 2
    assert metadata["status"] == "partial"
    assert metadata["failed_teams"] == ["CHI"]


def test_wrong_season_is_still_fatal(monkeypatch):
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", dict)
    monkeypatch.setattr(espn_live, "_get_json", lambda url: {"season": {"year": 2025}})
    with pytest.raises(ValueError, match="ATL did not confirm season 2026"):
        espn_live.fetch_active_rosters({"1": "ATL", "2": "BUF"}, season=2026)


def test_charts_overlap_with_fallback_only_for_missing_team(monkeypatch):
    fallback = Event()
    calls = []

    def get(url):
        season, _, team, _ = url.rsplit("/", 4)[1:]
        calls.append((team, season))
        if team == "1":
            assert fallback.wait(5)
        elif season == "2026":
            raise TimeoutError
        else:
            fallback.set()
        entry = {"rank": int(team), "slot": 1, "athlete": {"$ref": "/athletes/10"}}
        return {"items": [{"positions": {"wr": {"athletes": [entry]}}}]}

    monkeypatch.setattr(espn_live, "_get_json", get)
    observed = {}
    ranks = espn_live.fetch_depth_chart_ranks(
        2026, {"1": "ATL", "2": "BUF"}, id_map={"10": "00-A"}, observed=observed
    )
    assert sorted(calls) == [("1", "2026"), ("2", "2025"), ("2", "2026")]
    assert ranks == {"00-A": 2.0}
    assert observed == {("ATL", "WR", "00-A"): 1.0}
