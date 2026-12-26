"""Official NFL.com 90-minute gameday inactives discovery, parsing, and boundaries."""

from __future__ import annotations

import json
from contextlib import nullcontext
from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data import official_inactives as inactives

pytestmark = pytest.mark.unit


def _teams_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "team_abbr": ["SEA", "LA", "STL", "GB", "CHI", "PHI", "HOU"],
            "team_nick": ["Seahawks", "Rams", "Rams", "Packers", "Bears", "Eagles", "Texans"],
        }
    )


def _article_html(
    body: str,
    *,
    headline: str = "Week 16 Christmas inactives: Los Angeles Rams at Seattle Seahawks",
    published: str = "2026-12-25T23:45:00Z",
    article_type: str = "NewsArticle",
) -> str:
    doc = {
        "@context": "https://schema.org",
        "@type": article_type,
        "headline": headline,
        "datePublished": published,
        "articleBody": body,
    }
    return f'<script type="application/ld+json">{json.dumps(doc)}</script>'


def test_discover_inactives_urls_filters_to_target_week_and_official_host():
    index_html = """
    <a href="/news/week-16-christmas-inactives-rams-at-seahawks">Christmas</a>
    <a href="/news/week-16-thursday-night-inactives-texans-at-eagles">TNF</a>
    <a href="/news/week-15-sunday-inactives-list">Wrong week</a>
    <a href="https://other.example/news/week-16-sunday-inactives">Other host</a>
    <a href="http://www.nfl.com/news/week-16-monday-inactives">HTTP downgrade</a>
    <a href="/news/week-16-sunday-inactives?ref=1">Query stripped rejected</a>
    <a href="/inactives/">Self link</a>
    """
    assert inactives.discover_inactives_urls(index_html, 16) == [
        "https://www.nfl.com/news/week-16-christmas-inactives-rams-at-seahawks",
        "https://www.nfl.com/news/week-16-thursday-night-inactives-texans-at-eagles",
    ]


def test_parse_inactives_article_handles_entities_nbsp_parentheticals_and_filters_positions():
    body = (
        "RAMS\n"
        "LB Omar Speights\n"
        "QB Ty Simpson (emergency third quarterback)\n"
        "WR Brennan Presley\n\n"
        "SEAHAWKS\n"
        "QB Nick Mullens (emergency third quarterback)\n"
        "RB Zach Charbonnet\xa0\n"
        "LB Henry To&#39;oTo&#39;o\n"
        "PK Jason Myers\n"
        "WR Irvin Charles\n"
    )
    now = datetime(2026, 12, 26, 0, 30, tzinfo=UTC)
    parsed = inactives.parse_inactives_article(
        _article_html(body),
        season=2026,
        week=16,
        team_nicks=inactives._team_nick_map(_teams_df()),
        retrieved_at=now,
        valid_date_window=(
            pd.Timestamp("2026-12-19T00:00:00Z"),
            pd.Timestamp("2026-12-30T00:00:00Z"),
        ),
    )
    assert parsed is not None
    assert [(r["team"], r["position"], r["name"]) for r in parsed["records"]] == [
        ("LA", "QB", "Ty Simpson"),
        ("LA", "WR", "Brennan Presley"),
        ("SEA", "QB", "Nick Mullens"),
        ("SEA", "RB", "Zach Charbonnet"),
        ("SEA", "K", "Jason Myers"),
        ("SEA", "WR", "Irvin Charles"),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"published": "2025-12-25T23:45:00Z"},  # stale prior-season Week 16 article
        {"published": "2026-12-26T05:00:00Z"},  # future timestamp past retrieved_at
        {"published": "2026-12-25T23:45:00"},  # timezone-naive
        {"published": ""},  # missing publication timestamp
        {"headline": "Week 15 Christmas inactives: Rams at Seahawks"},  # wrong week
        {"headline": "Week 16 Christmas recap: Rams at Seahawks"},  # not inactives
    ],
)
def test_parse_inactives_article_rejects_stale_future_or_mismatched_articles(kwargs):
    now = datetime(2026, 12, 26, 0, 30, tzinfo=UTC)
    parsed = inactives.parse_inactives_article(
        _article_html("SEAHAWKS\nRB Zach Charbonnet\n", **kwargs),
        season=2026,
        week=16,
        team_nicks=inactives._team_nick_map(_teams_df()),
        retrieved_at=now,
        valid_date_window=(
            pd.Timestamp("2026-12-19T00:00:00Z"),
            pd.Timestamp("2026-12-30T00:00:00Z"),
        ),
    )
    assert parsed is None


def test_fetch_official_inactives_skips_network_outside_kickoff_window(monkeypatch):
    monkeypatch.setattr(
        inactives, "_read_html", lambda *a, **k: pytest.fail("Should not fetch outside window")
    )
    roster = pd.DataFrame(
        {
            "player_id": ["00-1"],
            "espn_name": ["Zach Charbonnet"],
            "position": ["RB"],
            "recent_team": ["SEA"],
        }
    )
    # Missing kickoff column
    report_no_col = inactives.fetch_official_inactives(
        2026,
        16,
        roster,
        scheduled_teams={"SEA"},
        schedule_rows=pd.DataFrame({"season": [2026], "week": [16], "home_team": ["SEA"]}),
        now=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
    )
    assert report_no_col.inactive_ids == set()
    assert report_no_col.metadata["status"] == "not_needed"

    # Kickoff > 6h away
    report_early = inactives.fetch_official_inactives(
        2026,
        16,
        roster,
        scheduled_teams={"SEA"},
        schedule_rows=pd.DataFrame({"kickoff": ["2026-12-27T18:00:00Z"]}),
        now=datetime(2026, 12, 25, 12, 0, tzinfo=UTC),
    )
    assert report_early.inactive_ids == set()
    assert report_early.metadata["status"] == "not_needed"


def test_fetch_official_inactives_resolves_scheduled_players_and_ignores_off_slate_and_ambiguous(
    monkeypatch,
):
    roster = pd.DataFrame(
        [
            {
                "player_id": "00-zc",
                "espn_name": "Zach Charbonnet",
                "position": "RB",
                "recent_team": "SEA",
            },
            {
                "player_id": "00-dup1",
                "espn_name": "John Smith",
                "position": "WR",
                "recent_team": "SEA",
            },
            {
                "player_id": "00-dup2",
                "espn_name": "John Smith",
                "position": "WR",
                "recent_team": "SEA",
            },
        ]
    )
    article_url = "https://www.nfl.com/news/week-16-christmas-inactives-rams-at-seahawks"
    pages = {
        inactives.INACTIVES_INDEX_URL: (f'<a href="{article_url}">Inactives</a>', "0" * 64),
        article_url: (
            _article_html(
                "SEAHAWKS\nRB Zach Charbonnet\nWR John Smith\nWR Unknown Player\n\n"
                "TEXANS\nWR Tank Dell\n",
                published="2026-12-25T23:45:00Z",
            ),
            "a" * 64,
        ),
    }
    monkeypatch.setattr(inactives.nfl_source, "teams", _teams_df)
    monkeypatch.setattr(inactives, "_read_html", pages.__getitem__)
    report = inactives.fetch_official_inactives(
        2026,
        16,
        roster,
        scheduled_teams={"SEA", "LA"},
        schedule_rows=pd.DataFrame({"kickoff": ["2026-12-26T01:15:00Z"]}),
        now=datetime(2026, 12, 26, 0, 15, tzinfo=UTC),
    )
    assert report.inactive_ids == {"00-zc"}
    assert report.rows.to_dict("records") == [
        {
            "player_id": "00-zc",
            "position": "RB",
            "team": "SEA",
            "season": 2026,
            "week": 16,
            "status": "INA",
        }
    ]
    assert report.metadata["covered_teams"] == ["SEA"]
    assert report.metadata["unmatched_names"] == ["SEA WR John Smith", "SEA WR Unknown Player"]
    assert report.metadata["status"] == "partial"
    assert len(report.metadata["articles"]) == 1
    assert report.metadata["articles"][0]["sha256"] == "a" * 64


@pytest.mark.parametrize(
    ("body", "published", "status", "covered", "missing"),
    [
        ("TEXANS\nWR Tank Dell", "2026-12-25T23:45:00Z", "not_posted", [], ["LA", "SEA"]),
        ("RAMS\nLB Omar Speights", "2026-12-25T23:45:00Z", "partial", ["LA"], ["SEA"]),
        (
            "RAMS\nOT Joel Smith\nSEAHAWKS\nNOT YET ANNOUNCED\nTBD BY KICKOFF",
            "2026-12-25T23:45:00Z",
            "partial",
            ["LA"],
            ["SEA"],
        ),
        (
            "RAMS\nLB Omar Speights\nSEAHAWKS\nCB Alex Smith",
            "2026-12-25T23:45:00Z",
            "available",
            ["LA", "SEA"],
            [],
        ),
        ("SEAHAWKS\nRB Zach Charbonnet", "2026-12-26T01:00:00Z", "not_posted", [], ["LA", "SEA"]),
    ],
)
def test_only_on_slate_teams_due_by_the_observation_time_count_toward_coverage(
    monkeypatch, body, published, status, covered, missing
):
    url = "https://www.nfl.com/news/week-16-sunday-inactives"
    pages = {
        inactives.INACTIVES_INDEX_URL: (f'<a href="{url}">Inactives</a>', "0" * 64),
        url: (_article_html(body, published=published), "a" * 64),
    }
    monkeypatch.setattr(inactives.nfl_source, "teams", _teams_df)
    monkeypatch.setattr(inactives, "_read_html", pages.__getitem__)
    report = inactives.fetch_official_inactives(
        2026,
        16,
        pd.DataFrame(
            [
                {
                    "player_id": "00-zc",
                    "espn_name": "Zach Charbonnet",
                    "position": "RB",
                    "recent_team": "SEA",
                }
            ]
        ),
        scheduled_teams={"SEA", "LA", "GB", "CHI"},
        schedule_rows=pd.DataFrame(
            [
                {"home_team": "SEA", "away_team": "LA", "kickoff": "2026-12-26T01:15:00Z"},
                {"home_team": "GB", "away_team": "CHI", "kickoff": "2026-12-27T18:00:00Z"},
            ]
        ),
        now=datetime(2026, 12, 26, 0, 15, tzinfo=UTC),
    )
    assert report.inactive_ids == set()
    assert report.metadata["status"] == status
    assert report.metadata["covered_teams"] == covered
    assert report.metadata["missing_teams"] == missing


@pytest.mark.parametrize("replay", [False, True])
def test_publication_during_a_slow_fetch_respects_the_observation_cutoff(monkeypatch, replay):
    start = datetime(2026, 12, 26, 16, 24, tzinfo=UTC)
    finish = datetime(2026, 12, 26, 16, 31, tzinfo=UTC)
    clock = SimpleNamespace(now=lambda tz: start)
    monkeypatch.setattr(inactives, "datetime", clock)
    monkeypatch.setattr(inactives.nfl_source, "teams", _teams_df)

    def read(url):
        if url == inactives.INACTIVES_INDEX_URL:
            return '<a href="/news/week-16-sunday-inactives">Inactives</a>', "0" * 64
        clock.now = lambda tz: finish
        return _article_html(
            "SEAHAWKS\nRB Zach Charbonnet", published="2026-12-26T16:30:00Z"
        ), "a" * 64

    monkeypatch.setattr(inactives, "_read_html", read)
    roster = pd.DataFrame(
        {
            "player_id": ["00-zc"],
            "espn_name": ["Zach Charbonnet"],
            "position": ["RB"],
            "recent_team": ["SEA"],
        }
    )
    report = inactives.fetch_official_inactives(
        2026,
        16,
        roster,
        scheduled_teams={"SEA", "LA"},
        schedule_rows=pd.DataFrame(
            [{"home_team": "SEA", "away_team": "LA", "kickoff": "2026-12-26T18:00:00Z"}]
        ),
        now=start if replay else None,
    )
    assert report.inactive_ids == (set() if replay else {"00-zc"})
    assert report.metadata["missing_teams"] == ([] if replay else ["LA"])
    assert report.metadata["status"] == ("not_posted" if replay else "partial")


def test_fetch_official_inactives_degrades_gracefully_on_network_failure(monkeypatch):
    monkeypatch.setattr(inactives.nfl_source, "teams", _teams_df)

    def fail(_url):
        raise OSError("network down")

    monkeypatch.setattr(inactives, "_read_html", fail)
    roster = pd.DataFrame(
        {
            "player_id": ["00-zc"],
            "espn_name": ["Zach Charbonnet"],
            "position": ["RB"],
            "recent_team": ["SEA"],
        }
    )
    report = inactives.fetch_official_inactives(
        2026,
        16,
        roster,
        scheduled_teams={"SEA"},
        schedule_rows=pd.DataFrame({"kickoff": ["2026-12-26T01:15:00Z"]}),
        now=datetime(2026, 12, 26, 0, 15, tzinfo=UTC),
    )
    assert report.inactive_ids == set()
    assert report.rows.empty
    assert report.metadata["status"] == "unavailable"
    assert report.metadata["errors"]


@pytest.mark.parametrize(
    "destination",
    ["http://www.nfl.com/inactives/", "https://evil.example/inactives/"],
)
def test_read_html_rejects_redirect_outside_official_https_host(monkeypatch, destination):
    response = SimpleNamespace(
        geturl=lambda: destination,
        read=lambda: pytest.fail("Unverified response must not be read"),
    )
    monkeypatch.setattr(
        inactives.urllib.request, "urlopen", lambda *args, **kwargs: nullcontext(response)
    )
    with pytest.raises(ValueError, match="official host"):
        inactives._read_html(inactives.INACTIVES_INDEX_URL)
