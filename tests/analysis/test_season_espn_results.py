"""Only ESPN's observed offense can grade its archived stock-PPR board."""

import json

import pandas as pd
import pytest

from src.analysis.season_espn_results import load_espn_results
from src.data import espn_live, nfl_source

pytestmark = pytest.mark.unit


def _split(**changes):
    result = {
        "seasonId": 2026,
        "scoringPeriodId": 3,
        "statSourceId": 0,
        "statSplitTypeId": 1,
        "proTeamId": 14,
        "appliedTotal": 8.5,
        "stats": {"53": 3, "210": 1},
    }
    return {**result, **changes}


def _entry(*splits, athlete=123, position=3):
    return {
        "player": {
            "id": athlete,
            "defaultPositionId": position,
            "proTeamId": 20,
            "stats": list(splits),
        }
    }


@pytest.fixture
def source(monkeypatch):
    players = []
    calls = []

    def read(url, headers):
        calls.append((url, json.loads(headers["X-Fantasy-Filter"])))
        return {"players": players}

    ids = pd.DataFrame(
        {
            "espn_id": [123.0, "123", 2, 2, 3, 4, 5],
            "gsis_id": ["one", "one", "two", "other", "both", "both", None],
        }
    )
    monkeypatch.setattr(espn_live, "_get_json", read)
    monkeypatch.setattr(nfl_source, "player_ids", lambda: ids)
    return players, calls


@pytest.mark.parametrize("position", [1, 2, 3, 4])
def test_single_stock_league_fetch_uses_weekly_result_team_and_scoring(source, position):
    players, calls = source
    players.append(
        _entry(
            _split(statSourceId=1),
            _split(statSplitTypeId=0),
            _split(seasonId=2025),
            _split(scoringPeriodId=2),
            _split(),
            _split(scoringPeriodId=4, appliedTotal=0, stats={"210": 1}),
            _split(scoringPeriodId=5, appliedTotal=-2, stats={"72": 1, "210": 1}),
            position=position,
        )
    )
    results = load_espn_results(2026, [4, 3, 5])
    assert len(calls) == 1
    url, filters = calls[0]
    assert "/seasons/2026/segments/0/leaguedefaults/3?view=kona_player_info" in url
    assert filters["players"]["limit"] == espn_live._FANTASY_FILTER_LIMIT
    assert list(results.columns) == [
        "week",
        "team",
        "player_id",
        "espn_actual_ppr",
        "espn_actual_half_ppr",
        "espn_actual_standard",
        "espn_has_event",
    ]
    assert results.values.tolist() == [
        [3, "LA", "one", 8.5, 7, 5.5, True],
        [4, "LA", "one", 0, 0, 0, False],
        [5, "LA", "one", -2, -2, -2, True],
    ]


def test_only_unambiguous_offensive_identities(source):
    players, _ = source
    players.extend(_entry(_split(), athlete=athlete) for athlete in [2, 3, 4, 5, 6, None])
    players.extend(_entry(_split(), position=position) for position in [5, 16])
    assert load_espn_results(2026, [3]).empty


def test_pinned_roster_crosswalk_is_used_for_grading(source, monkeypatch):
    players, _ = source
    players.append(_entry(_split()))
    monkeypatch.setattr(nfl_source, "player_ids", lambda: pytest.fail("live crosswalk fetched"))
    pinned = pd.DataFrame({"espn_id": ["123"], "gsis_id": ["pinned"]})
    assert load_espn_results(2026, [3], crosswalk=pinned).player_id.tolist() == ["pinned"]


def test_missing_or_malformed_results_stay_unavailable(source):
    players, _ = source
    players.append(
        _entry(
            _split(proTeamId=None),
            _split(proTeamId=999),
            _split(appliedTotal=0, stats={}),
            _split(appliedTotal=None),
            _split(appliedTotal=True),
            _split(appliedTotal=float("nan")),
            *(_split(stats={"53": rec}) for rec in [None, -1, 2.5, True, "bad", float("inf")]),
        )
    )
    assert load_espn_results(2026, [3]).empty


def test_conflicting_result_teams_cannot_double_grade_a_player(source):
    players, _ = source
    players.append(_entry(_split(), _split(proTeamId=3)))
    with pytest.raises(ValueError, match="Duplicate"):
        load_espn_results(2026, [3])


def test_no_fetch_for_empty_or_invalid_weeks_and_no_truncated_feed(source):
    players, calls = source
    assert load_espn_results(2026, []).empty
    with pytest.raises(ValueError, match="regular-season"):
        load_espn_results(2026, [19])
    assert not calls
    players.extend([_entry(_split())] * espn_live._FANTASY_FILTER_LIMIT)
    with pytest.raises(ValueError, match="truncated"):
        load_espn_results(2026, [3])
