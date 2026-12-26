"""Official roof decisions must belong to the projected game."""

import hashlib
import json
from contextlib import nullcontext
from html import escape
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data import roof_reports as reports

pytestmark = pytest.mark.unit

TEAM_NAMES = {"ATL": "Atlanta Falcons", "CHI": "Chicago Bears", "SF": "San Francisco 49ers"}


def game(home="ATL", **changes):
    result = {
        "season": 2026,
        "week": 6,
        "game_type": "REG",
        "home_team": home,
        "away_team": "CHI" if home == "ATL" else "TEN",
        "kickoff": "2026-10-18T17:00:00Z",
        "neutral_site": False,
        "venue": {"fullName": "Mercedes-Benz Stadium" if home == "ATL" else "Lucas Oil Stadium"},
    }
    return {**result, **changes}


def atlanta_page(roof="Closed", **changes):
    event = {
        "@type": "SportsEvent",
        "homeTeam": {"name": "Atlanta Falcons"},
        "awayTeam": {"name": "Chicago Bears"},
        "location": {"name": "Mercedes-Benz Stadium"},
        "startDate": "2026-10-18T17:00:00.000Z",
        **changes,
    }
    return f"""
        <script type="application/ld+json">{json.dumps(event)}</script>
        <div class="events_feature_details-subtext-container">
          <div class="events_feature_details_label">Roof Status</div>
          <div class="events_feature_details_dt">{roof}</div>
        </div>"""


def indianapolis_page(roof="Open", **changes):
    module = {
        "GameDateTime": "2026-10-18T13:00:00-04:00",
        "IsNeutralSite": False,
        "GameInformation": {
            "Week": {"Season": 2026, "Week": 6, "SeasonType": "REG"},
            "Home": {"Abbreviation": "IND"},
            "Away": {"Abbreviation": "TEN"},
            "Venue": {"Name": "Lucas Oil Stadium"},
        },
        **changes,
    }
    payload = escape(json.dumps({"Name": "GameTileLiveItems", "Module": module}), quote=True)
    return f"""
        <div data-gameid="official-game-id" data-json-module="{payload}"></div>
        <div class="nfl-c-custom-promo__description">
          <h4>Roof &amp; Window</h4>
          <p><strong>🏟️ Roof:</strong> {roof}</p>
          <p><strong>🪟 Window:</strong> Closed</p>
          <p>Gates Open at 11:00 AM.</p>
        </div>"""


def test_official_roof_field_is_distinct_from_open_gates_and_window():
    assert reports.parse_roof_report(atlanta_page(), game(), team_names=TEAM_NAMES) == "closed"
    assert reports.parse_roof_report(indianapolis_page(), game("IND")) == "open"
    assert reports.parse_roof_report(indianapolis_page("Closed"), game("IND")) == "closed"


@pytest.mark.parametrize("roof", ["TBD", "Weather Permitting", "Open at kickoff", "", "Unknown"])
@pytest.mark.parametrize("home", ["ATL", "IND"])
def test_unannounced_or_conditional_roof_remains_unknown(roof, home):
    html = atlanta_page(roof) if home == "ATL" else indianapolis_page(roof)
    assert reports.parse_roof_report(html, game(home), team_names=TEAM_NAMES) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"awayTeam": {"name": "San Francisco 49ers"}},
        {"homeTeam": {"name": "Chicago Bears"}, "awayTeam": {"name": "Atlanta Falcons"}},
        {"location": {"name": "Soldier Field"}},
        {"startDate": "2025-10-18T17:00:00Z"},
        {"startDate": "2026-10-18T20:25:00Z"},
        {"startDate": "2026-10-18T17:00:00"},
        {"startDate": None},
    ],
)
def test_atlanta_event_identity_must_match(changes):
    assert reports.parse_roof_report(atlanta_page(**changes), game(), team_names=TEAM_NAMES) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"away_team": "HOU"},
        {"home_team": "TEN"},
        {"season": 2025},
        {"week": 7},
        {"kickoff": "2026-10-18T20:25:00Z"},
        {"venue": {"fullName": "Nissan Stadium"}},
        {"neutral_site": True},
        {"game_type": "PRE"},
    ],
)
def test_indianapolis_event_identity_must_match(changes):
    assert reports.parse_roof_report(indianapolis_page(), game("IND", **changes)) is None


@pytest.mark.parametrize("home", ["ATL", "IND"])
def test_conflicting_roof_fields_are_not_selected_arbitrarily(home):
    make = atlanta_page if home == "ATL" else indianapolis_page
    html = make("Open") + make("Closed")
    assert reports.parse_roof_report(html, game(home), team_names=TEAM_NAMES) is None


def test_indianapolis_static_page_requires_embedded_game_identity():
    html = '<div class="nfl-c-custom-promo__description"><h4>Roof &amp; Window</h4><p>Roof: Closed</p></div>'
    assert reports.parse_roof_report(html, game("IND")) is None


@pytest.mark.parametrize("home", ["ATL", "IND"])
def test_malformed_embedded_event_does_not_prove_roof(home):
    make = atlanta_page if home == "ATL" else indianapolis_page
    html = make().replace('"homeTeam": {"name": "Atlanta Falcons"}', '"homeTeam": "ATL"')
    if home == "IND":
        html = html.replace(
            "&quot;Module&quot;: {", "&quot;Module&quot;: null, &quot;unused&quot;: {"
        )
    assert reports.parse_roof_report(html, game(home), team_names=TEAM_NAMES) is None


def test_atlanta_discovery_uses_official_index_and_preserves_provenance(monkeypatch):
    index = "https://www.mercedesbenzstadium.com/"
    detail = index + "falcons-gameday/chicago-bears"
    pages = {
        index: f'<a href="{detail}">Game Details</a><a href="//unverified.example/falcons-gameday/chicago-bears">Roof Open</a>',
        detail: atlanta_page(),
    }
    visited = []

    def read(url):
        visited.append(url)
        return pages[url]

    monkeypatch.setattr(reports, "_read_html", read)
    monkeypatch.setattr(
        reports.nfl_source,
        "teams",
        lambda: pd.DataFrame(
            {"team_abbr": list(TEAM_NAMES), "team_name": list(TEAM_NAMES.values())}
        ),
    )
    result = reports.fetch_verified_roof(game())
    assert visited == [index, detail]
    assert result["roof"] == "closed"
    assert result["url"] == detail
    assert result["source_html_sha256"] == hashlib.sha256(pages[detail].encode("utf-8")).hexdigest()
    assert result["provider"] == "Mercedes-Benz Stadium"
    assert result["value_kind"] == "official_game_roof_announcement"
    assert result["effective_event"] == {
        "season": 2026,
        "week": 6,
        "home_team": "ATL",
        "away_team": "CHI",
        "venue": "Mercedes-Benz Stadium",
        "kickoff": "2026-10-18T17:00:00+00:00",
    }
    assert pd.Timestamp(result["retrieved_at"]).tzinfo is not None


@pytest.mark.parametrize(
    "current,modern_name,historical,old_name",
    [
        ("LAC", "Los Angeles Chargers", "SD", "San Diego Chargers"),
        ("LV", "Las Vegas Raiders", "OAK", "Oakland Raiders"),
        ("LA", "Los Angeles Rams", "STL", "St. Louis Rams"),
    ],
)
def test_historical_directory_rows_cannot_replace_current_opponent_name(
    monkeypatch, current, modern_name, historical, old_name
):
    index = "https://www.mercedesbenzstadium.com/"
    detail = index + "falcons-gameday/" + modern_name.lower().replace(" ", "-")
    pages = {
        index: f'<a href="{detail}">Game Details</a>',
        detail: atlanta_page(awayTeam={"name": modern_name}),
    }
    monkeypatch.setattr(reports, "_read_html", pages.__getitem__)
    monkeypatch.setattr(
        reports.nfl_source,
        "teams",
        lambda: pd.DataFrame(
            {
                "team_abbr": ["ATL", current, historical],
                "team_name": ["Atlanta Falcons", modern_name, old_name],
            }
        ),
    )
    result = reports.fetch_verified_roof(game(away_team=current))
    assert result["roof"] == "closed"
    assert result["url"] == detail


def test_indianapolis_discovery_follows_rotated_home_game_url(monkeypatch):
    index = "https://www.colts.com/game-day/"
    detail = "https://www.colts.com/game-day/regular-season-game-4"
    upcoming = game("IND", week=7, kickoff="2026-10-25T17:00:00Z")
    pages = {
        index: f'<a href="{detail}">Next Home Game</a>',
        detail: indianapolis_page("Closed")
        .replace("2026-10-18", "2026-10-25")
        .replace("&quot;Week&quot;: 6", "&quot;Week&quot;: 7"),
    }
    monkeypatch.setattr(reports, "_read_html", pages.__getitem__)
    result = reports.fetch_verified_roof(upcoming)
    assert result["roof"] == "closed"
    assert result["url"] == detail
    assert result["effective_event"]["week"] == 7


@pytest.mark.parametrize(
    ("team", "page", "field"),
    [
        ("ATL", atlanta_page(), "events_feature_details_dt"),
        ("IND", indianapolis_page(), "nfl-c-custom-promo__description"),
    ],
)
def test_unparsed_roof_announcement_is_not_a_pending_decision(team, page, field):
    assert reports._roof_fields(page, game(team), TEAM_NAMES)
    assert reports._roof_fields(page.replace(field, "changed"), game(team), TEAM_NAMES) is None


def _undecided_indianapolis_page():
    return indianapolis_page().split('<div class="nfl-c-custom-promo__description">')[0]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "candidate", [_undecided_indianapolis_page(), indianapolis_page()], ids=["pending", "open"]
)
@pytest.mark.parametrize(
    "other",
    [
        indianapolis_page("Open if weather permits"),
        indianapolis_page().replace("</p>", "</p><p>Roof: Closed</p>", 1),
        indianapolis_page("Closed"),
        indianapolis_page().replace("nfl-c-custom-promo__description", "changed"),
        indianapolis_page().replace("&quot;Week&quot;: 6", "&quot;Week&quot;: null"),
        "<html>Unrecognized official game page</html>",
        _undecided_indianapolis_page(),
        None,  # Failed detail request.
    ],
    ids=["conditional", "conflict", "closed", "layout", "bad-week", "unknown", "pending", "error"],
)
def test_roof_requires_unambiguous_discovery(monkeypatch, candidate, other, reverse):
    index = "https://www.colts.com/game-day/"
    first, second = (index + f"regular-season-game-{n}" for n in (3, 4))
    pages = {index: f'<a href="{first}"></a><a href="{second}"></a>'}
    pages[first], pages[second] = (other, candidate) if reverse else (candidate, other)

    def read(url):
        if pages[url] is None:
            raise OSError("detail unavailable")
        return pages[url]

    monkeypatch.setattr(reports, "_read_html", read)
    check = {}
    assert reports.fetch_verified_roof(game("IND"), metadata=check) is None
    assert check["status"] == "unavailable"
    assert "url" not in check


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("pending", [True, False])
def test_verified_other_week_does_not_veto_unique_game(monkeypatch, reverse, pending):
    index = "https://www.colts.com/game-day/"
    current, other = (index + f"regular-season-game-{n}" for n in (3, 4))
    if reverse:
        current, other = other, current
    pages = {
        index: f'<a href="{current}"></a><a href="{other}"></a>',
        current: _undecided_indianapolis_page() if pending else indianapolis_page("Open"),
        other: indianapolis_page("Closed")
        .replace("2026-10-18", "2026-10-25")
        .replace("&quot;Week&quot;: 6", "&quot;Week&quot;: 7"),
    }
    monkeypatch.setattr(reports, "_read_html", pages.__getitem__)
    check = {}
    result = reports.fetch_verified_roof(game("IND"), metadata=check)
    if pending:
        assert result is None
        assert check["status"] == "pending"
        assert check["url"] == current
    else:
        assert result["roof"] == "open"
        assert result["url"] == current
        assert check == {}


def test_duplicate_links_to_same_undecided_game_are_unambiguous(monkeypatch):
    index = "https://www.colts.com/game-day/"
    detail = index + "regular-season-game-3"
    pages = {
        index: f'<a href="{detail}"></a><a href="{detail}"></a>',
        detail: _undecided_indianapolis_page(),
    }
    monkeypatch.setattr(reports, "_read_html", pages.__getitem__)
    check = {}
    assert reports.fetch_verified_roof(game("IND"), metadata=check) is None
    assert check["status"] == "pending"
    assert check["url"] == detail


def test_stale_home_game_link_and_source_outage_remain_unknown(monkeypatch):
    index = "https://www.colts.com/game-day/"
    detail = "https://www.colts.com/game-day/regular-season-game-3"
    monkeypatch.setattr(
        reports,
        "_read_html",
        {index: f'<a href="{detail}">Next Home Game</a>', detail: indianapolis_page()}.__getitem__,
    )
    check = {}
    assert reports.fetch_verified_roof(game("IND", week=7), metadata=check) is None
    assert check["status"] == "unavailable"
    assert "url" not in check

    def unavailable(url):
        raise OSError("upstream unavailable")

    monkeypatch.setattr(reports, "_read_html", unavailable)
    check = {}
    assert reports.fetch_verified_roof(game("IND"), metadata=check) is None
    assert check["status"] == "unavailable"
    assert pd.Timestamp(check["checked_at"]).tzinfo is not None
    assert "url" not in check


def test_no_request_for_unverified_venue(monkeypatch):
    monkeypatch.setattr(
        reports, "_read_html", lambda _: pytest.fail("Unexpected roof source request")
    )
    assert reports.fetch_verified_roof(game("ATL", neutral_site=True)) is None
    assert reports.fetch_verified_roof(game("ATL", venue={"fullName": "Other Venue"})) is None


@pytest.mark.parametrize(
    "decision, expected, status",
    [
        ("<p>Retractable Roof – Closed</p>", "closed", None),
        ("<p>Roof Status: <strong>Open</strong></p>", "open", None),
        ("<p>Gates open at 4 pm.</p>", None, "pending"),
        ("<p>The roof is expected to be open.</p>", None, "unavailable"),
        ("<p>Roof: Open if weather permits</p>", None, "unavailable"),
        ("<p>Roof: Closed</p><p>Roof: TBD</p>", None, "unavailable"),
        ("<p>Roof: Open</p><p>Roof: Closed</p>", None, "unavailable"),
    ],
)
def test_dallas_announcement_is_specific_to_opponent_date_and_local_start(
    monkeypatch, decision, expected, status
):
    matchup = game(
        "DAL",
        away_team="JAX",
        week=16,
        kickoff="2026-12-28T01:20:00Z",
        venue={"fullName": "AT&T Stadium"},
    )
    names = {"JAX": "Jacksonville Jaguars", "CHI": "Chicago Bears"}
    html = f"""<article><h1>Jacksonville Jaguars vs. Dallas Cowboys</h1>
    <span class="dateline">December 27, 2026 </span>
    <p>The Dallas Cowboys will take on the Jacksonville Jaguars on Sunday, December 27
    at 7:20 PM at AT&amp;T Stadium.</p>{decision}</article>"""
    assert reports.parse_roof_report(html, matchup, team_names=names) == expected
    for change in ({"away_team": "CHI"}, {"kickoff": "2026-12-28T02:20:00Z"}):
        assert reports.parse_roof_report(html, matchup | change, team_names=names) is None
    assert (
        reports.parse_roof_report(html.replace("2026", "2025"), matchup, team_names=names) is None
    )

    monkeypatch.setattr(
        reports.nfl_source,
        "teams",
        lambda: pd.DataFrame({"team_abbr": list(names), "team_name": list(names.values())}),
    )
    base = "https://attstadium.com/events/"
    path = "jacksonville-jaguars-vs-dallas-cowboys/"
    visited = []

    def read(url):
        visited.append(url)
        if url == base:
            return f'<a href="/events/another-match/"></a><a href="{path}"></a>'
        return html

    monkeypatch.setattr(reports, "_read_html", read)
    check = {}
    report = reports.fetch_verified_roof(matchup, metadata=check)
    assert visited == [base, base + path]
    if expected:
        assert check == {}
        assert report["roof"] == expected
        assert report["provider"] == "AT&T Stadium"
        assert report["url"] == base + path
    else:
        assert report is None
        assert check["status"] == status
        if status == "unavailable":
            assert "url" not in check
        else:
            assert check["url"] == base + path
            assert check["source_html_sha256"] == hashlib.sha256(html.encode()).hexdigest()


@pytest.mark.parametrize("status", [200, 302, 403])
def test_dallas_event_loader_requires_direct_success(monkeypatch, status):
    url = "https://attstadium.com/events/"

    def get(target, *, timeout, allow_redirects):
        assert (target, timeout, allow_redirects) == (url, 20, False)
        return SimpleNamespace(status_code=status, content=b"article")

    monkeypatch.setattr(reports.requests, "get", get)
    if status == 200:
        assert reports._read_html(url) == "article"
    else:
        with pytest.raises(ValueError, match=str(status)):
            reports._read_html(url)


def test_source_html_accepts_redirect_within_official_https_host(monkeypatch):
    response = SimpleNamespace(
        geturl=lambda: "https://www.colts.com/game-day/regular-season-game-4/",
        read=lambda: b"<html>Official roof announcement</html>",
    )
    monkeypatch.setattr(
        reports.urllib.request, "urlopen", lambda *args, **kwargs: nullcontext(response)
    )
    assert reports._read_html("https://www.colts.com/game-day/regular-season-game-4") == (
        "<html>Official roof announcement</html>"
    )


@pytest.mark.parametrize(
    "destination",
    ["http://www.colts.com/game-day/", "https://unverified.example/game-day/"],
)
def test_source_html_rejects_http_downgrade_and_other_host(monkeypatch, destination):
    response = SimpleNamespace(
        geturl=lambda: destination,
        read=lambda: pytest.fail("Unverified response must not be read"),
    )
    monkeypatch.setattr(
        reports.urllib.request, "urlopen", lambda *args, **kwargs: nullcontext(response)
    )
    with pytest.raises(ValueError, match="HTTPS host"):
        reports._read_html("https://www.colts.com/game-day/")


def test_atlanta_current_event_detail_info_container_wrapper():
    html = atlanta_page("Closed").replace(
        "events_feature_details-subtext-container", "event-detail-info--container"
    )
    assert reports.parse_roof_report(html, game(), team_names=TEAM_NAMES) == "closed"


def test_indianapolis_live_forge_d3_sibling_headline_and_description():
    module = {
        "GameDateTime": "2026-12-26T21:30:00+00:00",
        "IsNeutralSite": False,
        "GameInformation": {
            "Week": {"Season": 2026, "Week": 16, "SeasonType": "REG"},
            "Home": {"Abbreviation": "IND"},
            "Away": {"Abbreviation": "CIN"},
            "Venue": {"Name": "Lucas Oil Stadium"},
        },
    }
    payload = escape(json.dumps({"Name": "GameTileLiveItems", "Module": module}), quote=True)
    html = f"""
        <div data-json-module="{payload}"></div>
        <div class="d3-o-media-object__body nfl-c-custom-promo__body">
          <h4 class="d3-o-media-object__roofline nfl-c-custom-promo__headline"><p>Roof &amp; Window</p></h4>
          <div class="d3-o-media-object__summary nfl-c-custom-promo__description">
            <p><strong>🏟️ Roof:</strong> Closed</p>
            <p><strong>🪟 Window:</strong> Closed</p>
          </div>
        </div>"""
    upcoming = game("IND", away_team="CIN", week=16, kickoff="2026-12-26T21:30:00Z")
    assert reports.parse_roof_report(html, upcoming) == "closed"
    conflict = html + html.replace("Closed", "Open")
    assert reports.parse_roof_report(conflict, upcoming) is None
