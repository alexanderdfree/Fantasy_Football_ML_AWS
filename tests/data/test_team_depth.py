"""Only current, unambiguous NFL club tables can supplement the live roster."""

import io
from datetime import UTC, datetime, timedelta

import pytest

from src.data import team_depth

pytestmark = pytest.mark.unit

_URL = "https://www.patriots.com/team/depth-chart"
_PAGE = f"""
<link rel="canonical" href="{_URL}">
<main><h1>New England Patriots Unofficial Depth Chart</h1>
<p>The 2026 depth chart is unofficial.</p>
<table summary="Offense" class="d3-o-table d3-o-depthchart">
<tr><th>Position</th><th>FIRST</th><th>SECOND</th><th>THIRD</th><th>FOURTH</th></tr>
<tr><td>TE</td><td><a href="/team/players-roster/henry/">Hunter Henry</a></td>
<td></td><td></td><td><a href="/team/players-roster/westover/">Jack Westover</a></td></tr>
</table>
<table summary="Special Teams" class="d3-o-depthchart">
<tr><th>Position</th><th>First</th><th>Second</th></tr>
<tr><td>PK</td><td><a href="/team/players-roster/kicker/">First Kicker</a></td><td></td></tr>
</table></main>"""


def _read(monkeypatch, html, final_url=_URL):
    def serve(url, timeout):
        assert url == _URL and timeout > 0
        response = io.BytesIO(html.encode())
        response.url = final_url
        return response

    monkeypatch.setattr(team_depth.urllib.request, "urlopen", serve)
    return team_depth.fetch_team_depth("NE", season=2026, week=16)


def test_club_columns_preserve_blank_slots(monkeypatch):
    chart = _read(monkeypatch, _PAGE)
    assert chart.chart_season == 2026
    assert chart.source_url == _URL
    assert chart.ranks == {
        "TE": [(1, "Hunter Henry"), (4, "Jack Westover")],
        "K": [(1, "First Kicker")],
    }


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("New England Patriots", "Kansas City Chiefs"),
        (_URL, "https://example.org/team/depth-chart"),
        ("2026 depth chart", "2025 depth chart"),
        ("2026 depth chart", "Week 15 depth chart"),
        ("<th>SECOND</th>", "<th>FIRST</th>"),
        ("<td></td><td></td>", '<td colspan="2"></td>'),
        ("<td></td><td></td>", "<td></td>"),
        ("First Kicker", 'First Kicker</a><a href="/team/players-roster/second/">Other'),
        ("2026 depth chart", '<a href="/news/">2026 depth chart</a>'),
        ("2026 depth chart", "<script>2026 depth chart</script>"),
        ("2026 depth chart", ""),
    ],
)
def test_unknown_season_team_or_columns_leave_the_gap(monkeypatch, before, after):
    assert _read(monkeypatch, _PAGE.replace(before, after)) is None


def test_undated_chart_requires_current_club_game_but_remains_undated(monkeypatch):
    now = datetime.now(UTC)
    kickoff = (now + timedelta(days=1)).isoformat()
    schedule = f"""<script>var regionalGames=[{{"Title":"New England Patriots at New York Jets",
        "StartTime":"{kickoff}","Week":"16","NflSeason":"2026"}}];</script>"""
    page = _PAGE.replace("2026 depth chart", "depth chart")
    chart = _read(monkeypatch, schedule + page)
    assert chart.chart_season is None
    assert "2026 Week 16" in chart.evidence
    assert _read(monkeypatch, schedule.replace('"16"', '"15"') + page) is None
    assert (
        _read(monkeypatch, schedule.replace("New England Patriots", "Buffalo Bills") + page) is None
    )
    assert _read(monkeypatch, schedule.replace(kickoff, now.isoformat()) + page) is None
    assert _read(monkeypatch, schedule + _PAGE.replace("2026", "2025")) is None
    assert _read(monkeypatch, schedule + _PAGE.replace("2026", "2025 Week 16")) is None
    assert _read(monkeypatch, schedule + _PAGE.replace("2026", "2026 Week 15")) is None
    for label in ("2025", "2026 Week 15"):
        heading = f"<h2><span>{label}</span> Unofficial <b>Depth Chart</b></h2>"
        assert _read(monkeypatch, schedule + page.replace("<main>", "<main>" + heading)) is None
    assert _read(monkeypatch, _PAGE.replace("2026", "<span>2026</span>")).chart_season == 2026


def test_uncharted_source_failure_redirect_or_oversize_is_safe(monkeypatch):
    def unavailable(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(team_depth.urllib.request, "urlopen", unavailable)
    assert team_depth.fetch_team_depth("NE", season=2026, week=16) is None
    assert _read(monkeypatch, _PAGE, "https://example.org/team/depth-chart") is None
    monkeypatch.setattr(team_depth, "_MAX_BYTES", 100)
    assert _read(monkeypatch, _PAGE) is None
