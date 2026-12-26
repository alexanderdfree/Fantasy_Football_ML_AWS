"""Kicker roles are advisories only, even when the sources agree."""

import pandas as pd
import pytest

from src.data.team_depth import TeamDepthChart
from src.prediction import kicker_roles

pytestmark = pytest.mark.unit
_SCHEDULE = pd.DataFrame(
    [
        dict(
            season=2026,
            week=16,
            game_type="REG",
            away_team="SF",
            home_team="KC",
            kickoff="2026-12-27T21:25Z",
        )
    ]
)


@pytest.fixture
def roster():
    return pd.DataFrame(
        [
            ("KC", "K", 2026, "Harrison Butker", "00-0033303", "3055899", 10.0),
            ("KC", "K", 2026, "Justin Tucker", "00-0029597", "15683", 5.0),
            ("KC", "QB", 2026, "Other", "qb", "1", 20.0),
            ("SF", "K", 2026, "Kicker", "k", "2", 7.0),
        ],
        columns=[
            "recent_team",
            "position",
            "roster_season",
            "espn_name",
            "player_id",
            "espn_id",
            "points",
        ],
    )


def _athlete(espn_id="15683", rank=1, season=2026):
    ref = f"http://sports.core.api.espn.com/v2/sports/football/leagues/nfl/seasons/{season}/athletes/{espn_id}?lang=en"
    return {"rank": rank, "athlete": {"$ref": ref}}


def _resolve(roster):
    return kicker_roles.resolve_kicker_roles(
        roster,
        season=2026,
        week=16,
        team_id_to_code={"12": "KC", "25": "SF"},
        schedule_rows=_SCHEDULE,
    )


@pytest.fixture
def sources(monkeypatch):
    chart = TeamDepthChart(
        "https://www.chiefs.com/team/depth-chart",
        "2026-12-26T08:00:00+00:00",
        {"K": [(1, "Justin Tucker")]},
        "Undated chart on a page listing Kansas City Chiefs in 2026 Week 16",
    )
    athletes = [_athlete("3055899", 2), _athlete()]

    def club(team, *, season, week, schedule_rows):
        assert (team, season, week) == ("KC", 2026, 16)
        assert schedule_rows is _SCHEDULE
        return chart

    def espn(season, teams):
        assert season == 2026 and teams == {"12": "KC"}
        pk = {"position": {"abbreviation": "PK"}, "athletes": athletes}
        payload = {"items": [{"positions": {"pk": pk}}], "pageCount": 1}
        return {"12": (season, payload, [])}

    monkeypatch.setattr(kicker_roles, "fetch_team_depth", club)
    monkeypatch.setattr(kicker_roles.espn_live, "fetch_depth_charts", espn)
    return chart, athletes


def test_eligible_kickers_both_retained_despite_different_charts_and_projections(roster, sources):
    before = roster.copy()
    chart, _ = sources
    assert _resolve(roster) == {
        "KC": {
            "status": "listed_first",
            "season": 2026,
            "week": 16,
            "name": "Justin Tucker",
            "player_id": "00-0029597",
            "espn_id": "15683",
            "espn_team_id": "12",
            "source_url": chart.source_url,
            "retrieved_at": chart.retrieved_at,
            "evidence": chart.evidence,
        }
    }
    pd.testing.assert_frame_equal(before, roster)


def test_only_one_eligible_kicker_never_calls_role_sources(roster, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Single-kicker teams do not need a chart lookup")

    monkeypatch.setattr(kicker_roles, "fetch_team_depth", unexpected)
    monkeypatch.setattr(kicker_roles.espn_live, "fetch_depth_charts", unexpected)
    assert _resolve(roster.iloc[1:]) == {}


def test_unavailable_chart_preserves_the_warning(roster, sources, monkeypatch):
    monkeypatch.setattr(
        kicker_roles.espn_live, "fetch_depth_charts", lambda *_: {"12": (None, None, [])}
    )
    assert _resolve(roster)["KC"]["status"] == "unresolved"
    monkeypatch.setattr(kicker_roles, "fetch_team_depth", lambda *args, **kwargs: None)
    assert _resolve(roster)["KC"]["reason"] == "unverified_club_chart"


@pytest.mark.parametrize(
    "entries",
    [
        [],
        [_athlete("3055899")],
        [_athlete(), _athlete("3055899")],
        [_athlete(rank=2)],
        [_athlete(season=2025)],
        [{"rank": 1, "athlete": {}}],
        [_athlete(), {"rank": None}],
    ],
)
def test_missing_conflicting_or_malformed_espn_pk1_is_unresolved(roster, sources, entries):
    _, athletes = sources
    athletes[:] = entries
    assert _resolve(roster)["KC"]["status"] == "unresolved"


@pytest.mark.parametrize(
    "entries",
    [[], [(1, "New Name")], [(2, "Justin Tucker")], [(1, "Justin Tucker"), (1, "Another K")]],
)
def test_club_must_list_one_matching_first_kicker(roster, sources, entries):
    chart, _ = sources
    chart.ranks["K"] = entries
    assert _resolve(roster)["KC"]["status"] == "unresolved"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("espn_name", "Justin Tucker"),
        ("espn_id", "15683"),
        ("player_id", None),
        ("roster_season", 2025),
    ],
)
def test_stale_missing_or_ambiguous_roster_identity_is_unresolved(roster, sources, field, value):
    roster.loc[0, field] = value
    assert _resolve(roster)["KC"]["status"] == "unresolved"
