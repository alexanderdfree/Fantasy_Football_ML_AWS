"""Only current, unambiguous NFL club tables can supplement the live roster."""

import io
from datetime import UTC, datetime, timedelta, timezone

import pandas as pd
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


def _read(monkeypatch, html, final_url=_URL, *, schedule_rows=None):
    def serve(url, timeout):
        assert url == _URL and timeout > 0
        response = io.BytesIO(html.encode())
        response.url = final_url
        return response

    monkeypatch.setattr(team_depth.urllib.request, "urlopen", serve)
    return team_depth.fetch_team_depth("NE", season=2026, week=16, schedule_rows=schedule_rows)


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


@pytest.mark.parametrize("label", ["Week 15", "2025", "2025 Season", "2026 NFL Season – Week 15"])
def test_separate_stale_period_heading_invalidates_dated_chart(monkeypatch, label):
    html = _PAGE.replace("</h1>", f"</h1><h2><strong>{label}</strong></h2>")
    assert _read(monkeypatch, html) is None


def test_period_headers_exclude_news_and_links(monkeypatch):
    headings = """
        <h2>Week <b>16</b></h2><h3>2026 Season</h3>
        <a href="/news/"><h3>2025 depth chart</h3></a>
        <h3><a href="/news/">Week 15</a></h3>
        <article><h3>Week 14</h3></article>
        <h3>Week 13 injury report</h3><script>Week 12</script>
    """
    html = _PAGE.replace("</h1>", "</h1>" + headings)
    assert _read(monkeypatch, html).chart_season == 2026
    # The standalone 2026 heading does not establish the chart's age.
    assert _read(monkeypatch, html.replace("The 2026", "The")) is None


@pytest.mark.parametrize(
    "label", ["Week 15", "2025 Season", "Special Teams – Week 15", "2025 Special Teams Depth Chart"]
)
def test_conflicting_period_before_second_chart_rejects_page(monkeypatch, label):
    heading = f"<h2><span>{label}</span></h2>"
    assert _read(monkeypatch, _PAGE.replace("</table>", "</table>" + heading, 1)) is None


def test_section_date_does_not_apply_to_other_tables(monkeypatch):
    page = _PAGE.replace("2026 depth chart", "2026 Offense Depth Chart")
    assert _read(monkeypatch, page) is None
    page = page.replace("</table>", "</table><h2>2026 Special Teams Depth Chart</h2>", 1)
    assert _read(monkeypatch, page).chart_season == 2026
    assert _read(monkeypatch, page.replace("2026 Offense", "Offense")) is None


@pytest.mark.parametrize("container", ["article", "aside", "nav", "template", "a"])
def test_non_chart_tables_are_excluded_with_their_headings(monkeypatch, container):
    intro, tables = _PAGE.split('<table summary="Offense"')
    offense, special = tables.split("</table>", 1)
    archive = f'<{container}><h2>2025 Depth Chart</h2><table summary="Offense"{offense}</table></{container}>'
    assert _read(monkeypatch, intro + archive + "</main>") is None
    assert _read(monkeypatch, intro + archive + special).ranks == {"K": [(1, "First Kicker")]}
    with_archive = _PAGE.replace("</p>", "</p>" + archive)
    assert _read(monkeypatch, with_archive).ranks["TE"][-1] == (4, "Jack Westover")


def test_undated_chart_requires_current_club_game_but_remains_undated(monkeypatch):
    now = datetime.now(UTC)
    start = now + timedelta(days=1)
    kickoff = start.astimezone(timezone(timedelta(hours=-5))).isoformat()
    rows = pd.DataFrame(
        [
            dict(
                season=2026,
                week=16,
                game_type="REG",
                away_team="NE",
                home_team="NYJ",
                kickoff=start.isoformat(),
            )
        ]
    )
    schedule = f"""<script>var regionalGames=[{{"Title":"New England Patriots at New York Jets",
        "StartTime":"{kickoff}","Week":"16","NflSeason":"2026"}}];</script>"""
    page = _PAGE.replace("2026 depth chart", "depth chart")
    assert _read(monkeypatch, schedule + page) is None

    def read(html, slate=rows):
        return _read(monkeypatch, html, schedule_rows=slate)

    chart = read(schedule + page)
    assert chart.chart_season is None
    assert "2026 Week 16" in chart.evidence
    standalone = page.replace("</h1>", "</h1><h2>2026 Season</h2>")
    assert read(schedule + standalone).chart_season is None
    assert read(schedule + standalone, rows.assign(kickoff=start + timedelta(minutes=1))) is None
    stale = standalone.replace("</table>", "</table><h2>Week 15</h2>", 1)
    assert read(schedule + stale) is None
    assert read(schedule.replace('"16"', '"15"') + page) is None
    assert read(schedule.replace("New England Patriots", "Buffalo Bills") + page) is None
    assert read(schedule.replace("New York Jets", "Buffalo Bills") + page) is None
    assert read(schedule + page, rows.assign(home_team="NE", away_team="NYJ")) is None
    assert read(schedule + page, rows.assign(kickoff=start + timedelta(minutes=1))) is None
    assert read(schedule + page, rows.assign(kickoff=start.replace(tzinfo=None))) is None
    assert read(schedule + page, rows.assign(week=15)) is None
    assert read(schedule + page, pd.concat([rows, rows])) is None
    assert read(schedule.replace(kickoff, now.isoformat()) + page, rows.assign(kickoff=now)) is None
    assert read(schedule + _PAGE.replace("2026", "2025")) is None
    assert read(schedule + _PAGE.replace("2026", "2025 Week 16")) is None
    assert read(schedule + _PAGE.replace("2026", "2026 Week 15")) is None
    for label in ("2025", "2026 Week 15"):
        heading = f"<h2><span>{label}</span> Unofficial <b>Depth Chart</b></h2>"
        assert read(schedule + page.replace("<main>", "<main>" + heading)) is None
    assert _read(monkeypatch, _PAGE.replace("2026", "<span>2026</span>")).chart_season == 2026


def test_uncharted_source_failure_redirect_or_oversize_is_safe(monkeypatch):
    def unavailable(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(team_depth.urllib.request, "urlopen", unavailable)
    assert team_depth.fetch_team_depth("NE", season=2026, week=16) is None
    assert _read(monkeypatch, _PAGE, "https://example.org/team/depth-chart") is None
    monkeypatch.setattr(team_depth, "_MAX_BYTES", 100)
    assert _read(monkeypatch, _PAGE) is None
