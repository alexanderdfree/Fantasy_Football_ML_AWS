"""Live skill depth supplements must agree with the active role and current-week identity."""

import pandas as pd
import pytest

from src.data import espn_live, team_depth

pytestmark = pytest.mark.unit


@pytest.fixture
def depth_inputs(monkeypatch):
    roster = pd.DataFrame(
        [
            dict(
                player_id="00-2",
                espn_id="222",
                espn_name="Target Player",
                position="TE",
                recent_team="NE",
                roster_season=2026,
                roster_birth_date="1999-01-01T07:00Z",
            )
        ]
    )
    weekly = pd.DataFrame(
        [
            dict(
                season=2026,
                week=16,
                team="NE",
                game_type="REG",
                status="ACT",
                position="TE",
                player_id="00-2",
                espn_id="222",
                full_name="Target Player",
                birth_date="1999-01-01",
            )
        ]
    )

    def entry(rank, eid):
        return {"rank": rank, "slot": 1, "athlete": {"$ref": f"/athletes/{eid}"}}

    # The fullback rank does not count as tight-end evidence.
    slots = {
        "te": {"athletes": [entry(1, 111)]},
        "fb": {"athletes": [entry(2, 222)]},
    }
    monkeypatch.setattr(espn_live, "_get_json", lambda url: {"items": [{"positions": slots}]})
    chart = team_depth.TeamDepthChart(
        "https://www.patriots.com/team/depth-chart",
        "2026-12-26T10:00:00+00:00",
        {"TE": [(1, "Another Player"), (4, "Target Player")]},
        "2026 depth chart",
        2026,
    )

    def fetch(team, *, season, week):
        assert (team, season, week) == ("NE", 2026, 16)
        return chart

    monkeypatch.setattr(team_depth, "fetch_team_depth", fetch)
    return (
        slots,
        chart,
        dict(
            id_map={"111": "00-1", "222": "00-2"},
            season=2026,
            week=16,
            team_id_to_code={"17": "NE"},
            roster=roster,
            rosters_df=weekly,
            observed={},
            metadata={},
        ),
    )


def test_team_chart_preserves_source_rank_before_model_cap(depth_inputs):
    _, chart, kwargs = depth_inputs
    assert espn_live.fetch_depth_chart_ranks(**kwargs) == {"00-2": 3.0}
    assert kwargs["observed"] == {("NE", "TE", "00-1"): 1.0, ("NE", "TE", "00-2"): 3.0}
    meta = kwargs["metadata"]
    assert meta["status"] == "available"
    assert meta["missing_players"] == 0
    assert meta["mapped_players"] == 1
    (record,) = meta["team_chart_ranks"]
    assert record["rank"] == 4 and record["position"] == "TE"
    assert record["player_id"] == "00-2" and record["espn_id"] == "222"
    assert record["name"] == "Target Player" and record["team"] == "NE"
    assert record["source_url"] == chart.source_url
    assert record["retrieved_at"] == chart.retrieved_at


def test_known_espn_role_never_uses_club_chart(depth_inputs, monkeypatch):
    slots, _, kwargs = depth_inputs
    slots["te"]["athletes"].extend(slots["fb"]["athletes"])
    monkeypatch.setattr(team_depth, "fetch_team_depth", lambda *a, **kw: pytest.fail("covered"))
    assert espn_live.fetch_depth_chart_ranks(**kwargs) == {"00-2": 2.0}
    assert kwargs["metadata"]["provider"] == "ESPN"


def test_club_cannot_add_a_second_starter(depth_inputs):
    _, chart, kwargs = depth_inputs
    chart.ranks["TE"] = [(1, "Target Player"), (2, "Another Player")]
    assert espn_live.fetch_depth_chart_ranks(**kwargs) == {}
    assert kwargs["observed"] == {("NE", "TE", "00-1"): 1.0}
    assert kwargs["metadata"]["missing_players"] == 1


def test_supplement_cannot_promote_a_backup_over_an_unranked_qb(depth_inputs):
    slots, chart, kwargs = depth_inputs
    slots.pop("fb")
    chart.ranks["QB"] = [(1, "Another Player"), (2, "Target Player")]
    for frame, field in (("roster", "espn_name"), ("rosters_df", "full_name")):
        backup = kwargs[frame].assign(position="QB")
        first = backup.assign(player_id="00-3", espn_id="333", **{field: "Another Player"})
        kwargs[frame] = pd.concat([first, backup], ignore_index=True)
    kwargs["id_map"]["333"] = "00-3"
    assert espn_live.fetch_depth_chart_ranks(**kwargs) == {}
    assert kwargs["observed"] == {("NE", "TE", "00-1"): 1.0}
    assert kwargs["metadata"]["missing_players"] == 2


@pytest.mark.parametrize(
    "failure", ["outage", "prior_year", "undated", "wrong_position", "duplicate", "unknown"]
)
def test_unconfirmed_role_stays_missing(depth_inputs, monkeypatch, failure):
    from dataclasses import replace

    _, chart, kwargs = depth_inputs
    if failure == "outage":
        chart = None
    elif failure in {"undated", "prior_year"}:
        chart = replace(chart, chart_season=None if failure == "undated" else 2025)
    elif failure == "wrong_position":
        chart = replace(chart, ranks={"RB": chart.ranks["TE"]})
    elif failure == "duplicate":
        chart.ranks["TE"].append((1, "Target Player"))
    else:
        chart.ranks["TE"].pop()
    monkeypatch.setattr(team_depth, "fetch_team_depth", lambda *a, **kw: chart)
    assert espn_live.fetch_depth_chart_ranks(**kwargs) == {}
    assert kwargs["metadata"]["missing_players"] == 1
    assert not kwargs["metadata"].get("team_chart_ranks")
    assert ("NE", "TE", "00-2") not in kwargs["observed"]


@pytest.mark.parametrize(
    "change",
    [
        {"season": 2025},
        {"week": 15},
        {"game_type": "POST"},
        {"position": "FB"},
        {"team": "ARI"},
        {"status": "RES"},
        {"player_id": "00-other"},
        {"espn_id": None},
        {"espn_id": "999"},
        {"full_name": "Someone Else"},
        {"birth_date": "2000-01-01"},
    ],
)
def test_team_chart_requires_exact_active_weekly_identity(depth_inputs, change):
    _, _, kwargs = depth_inputs
    kwargs["rosters_df"] = kwargs["rosters_df"].assign(**change)
    assert espn_live.fetch_depth_chart_ranks(**kwargs) == {}
    assert kwargs["metadata"]["missing_players"] == 1


@pytest.mark.parametrize(
    "competing",
    [
        {"espn_id": None, "player_id": "00-other", "birth_date": "2001-01-01"},
        {"espn_id": "999", "full_name": "Someone Else", "team": "BUF"},
        {"player_id": "00-other", "full_name": "Someone Else", "team": "BUF"},
    ],
)
def test_team_chart_rejects_competing_weekly_name_or_id(depth_inputs, competing):
    _, _, kwargs = depth_inputs
    weekly = kwargs["rosters_df"]
    kwargs["rosters_df"] = pd.concat([weekly, weekly.assign(**competing)], ignore_index=True)
    assert espn_live.fetch_depth_chart_ranks(**kwargs) == {}
    assert kwargs["metadata"]["missing_players"] == 1
