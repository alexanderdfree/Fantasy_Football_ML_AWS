"""Live schedule enrichment must reach the actual model feature merge."""

import json
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest

from src.data import live_schedule as live
from src.data.providers import snapshot
from src.shared import weather_features

pytestmark = pytest.mark.unit


def sample():
    schedules = pd.DataFrame(
        {
            "game_id": ["2026_01_SF_LA"],
            "season": [2026],
            "week": [1],
            "game_type": ["REG"],
            "home_team": ["LA"],
            "away_team": ["SF"],
            "gameday": ["2026-09-10"],
            "gametime": ["20:35"],
            "home_score": [None],
            "away_score": [None],
            "spread_line": [2.5],
            "total_line": [47.5],
            "roof": ["dome"],
            "surface": ["matrixturf"],
            "home_rest": [10],
            "away_rest": [7],
            "div_game": [1],
            "temp": [None],
            "wind": [None],
        }
    )
    slate = pd.DataFrame(
        {
            "game_id": ["401872657"],
            "season": [2026],
            "week": [1],
            "game_type": ["REG"],
            "home_team": ["LA"],
            "away_team": ["SF"],
            "home_score": [None],
            "away_score": [None],
            "spread_line": [3.5],
            "total_line": [48.5],
            "kickoff": ["2026-09-11T00:35Z"],
            "venue": [{"id": "9119", "fullName": "Melbourne Cricket Ground"}],
            "neutral_site": [True],
            "forecast_temp": [55.0],
        }
    )
    return slate, schedules


def test_neutral_venue_live_odds_weather_and_rest_reach_model(monkeypatch):
    slate, schedules = sample()
    monkeypatch.setattr(live.espn_live, "_get_json", lambda url: {"grass": True, "indoor": False})
    monkeypatch.setattr(
        live, "_venue_forecast", lambda venue, kickoff: {"temp": 58.0, "wind": 11.0}
    )
    enriched, meta = live.enrich_schedule_rows(slate, schedules)
    assert len(enriched) == 1  # numeric ESPN ID did not duplicate the nflverse game
    monkeypatch.setattr(weather_features, "_load_schedules", lambda: enriched)
    players = pd.DataFrame(
        {
            "player_id": ["A", "B"],
            "season": [2026, 2026],
            "week": [1, 1],
            "recent_team": ["LA", "SF"],
        }
    )
    result = weather_features.merge_schedule_features(players)
    assert result.implied_team_total.tolist() == [26.0, 22.5]
    assert result.is_dome.tolist() == [0, 0]
    assert result.is_grass.tolist() == [1, 1]
    assert result.is_divisional.tolist() == [1, 1]
    assert result.rest_advantage.tolist() == [3, -3]
    assert result.temp_adjusted.tolist() == [58.0, 58.0]
    assert result.wind_adjusted.tolist() == [11.0, 11.0]
    assert meta["coverage"] == {"forecast": 1}
    assert meta["by_game"][0]["weather"] == "forecast"
    assert meta["by_game"][0]["venue"] == "Melbourne Cricket Ground"
    assert meta["by_game"][0]["roof"] == "outdoors"
    assert meta["source_result"]["status"] == "available"
    assert meta["source_result"]["coverage"]["forecast_games"] == 1


def test_forecast_outage_is_reported_and_keeps_espn_temperature(monkeypatch):
    slate, schedules = sample()
    monkeypatch.setattr(live.espn_live, "_get_json", lambda url: {"grass": True, "indoor": False})
    monkeypatch.setattr(live, "_venue_forecast", lambda *args: {})
    enriched, meta = live.enrich_schedule_rows(slate, schedules)
    assert enriched.temp.iloc[0] == 55.0
    assert pd.isna(enriched.wind.iloc[0])
    assert meta["coverage"] == {"partial_or_unavailable": 1}
    assert meta["by_game"][0]["weather"] == "unavailable"
    assert meta["by_game"][0]["value_origin"] == "provider_fallback_partial"
    assert meta["source_result"]["status"] == "partial"


def test_forecast_uses_kickoff_hour_and_explicit_units():
    payload = {
        "hourly_units": {"temperature_2m": "°F", "wind_speed_10m": "mp/h"},
        "hourly": {
            "time": ["2026-09-13T16:00", "2026-09-13T17:00"],
            "temperature_2m": [70.0, 73.0],
            "wind_speed_10m": [3.0, 9.0],
        },
    }
    assert live._forecast_at_kickoff(payload, "2026-09-13T17:15Z") == {"temp": 73.0, "wind": 9.0}
    assert live._forecast_at_kickoff(payload, "2026-10-13T17:15Z") == {}
    payload["hourly_units"]["wind_speed_10m"] = "km/h"
    with pytest.raises(ValueError, match="units"):
        live._forecast_at_kickoff(payload, "2026-09-13T17:00Z")


@pytest.mark.parametrize("country", ["England", "Scotland", "Wales", "Northern Ireland"])
def test_uk_venue_country_names_reach_kickoff_forecast(monkeypatch, country):
    kickoff = (pd.Timestamp.now("UTC") + pd.Timedelta(days=1)).floor("h")
    requests = []

    def get_json(url):
        requests.append(url)
        query = parse_qs(urlsplit(url).query)
        if urlsplit(url).hostname == "geocoding-api.open-meteo.com":
            assert query["name"] == ["London"]
            assert query["countryCode"] == ["GB"]
            return {
                "results": [
                    {
                        "name": "London",
                        "country_code": "GB",
                        "latitude": 51.50853,
                        "longitude": -0.12574,
                    }
                ]
            }
        assert query["latitude"] == ["51.50853"]
        assert query["longitude"] == ["-0.12574"]
        assert query["temperature_unit"] == ["fahrenheit"]
        assert query["wind_speed_unit"] == ["mph"]
        return {
            "hourly_units": {"temperature_2m": "°F", "wind_speed_10m": "mp/h"},
            "hourly": {
                "time": [kickoff.strftime("%Y-%m-%dT%H:%M")],
                "temperature_2m": [56.4],
                "wind_speed_10m": [10.7],
            },
        }

    monkeypatch.setattr(live.espn_live, "_get_json", get_json)
    assert live._venue_forecast(
        {"fullName": "Wembley Stadium", "address": {"city": "London", "country": country}},
        kickoff.isoformat(),
    ) == {"temp": 56.4, "wind": 10.7}
    assert len(requests) == 2


def test_missing_schedule_context_fails_instead_of_neutralizing_every_feature():
    slate, schedules = sample()
    with pytest.raises(ValueError, match="missing"):
        live.enrich_schedule_rows(slate, schedules.drop(columns=["roof"]))


@pytest.mark.parametrize(
    "venue_id,detail",
    [
        (None, {"grass": True, "indoor": False}),
        ("9119", {}),
        ("9119", {"grass": True}),
        ("9119", {"indoor": False}),
        ("9119", {"grass": None, "indoor": False}),
    ],
)
def test_neutral_venue_requires_complete_authoritative_details(monkeypatch, venue_id, detail):
    slate, schedules = sample()
    slate.at[0, "venue"] = {"id": venue_id}
    monkeypatch.setattr(live.espn_live, "_get_json", lambda url: detail)
    with pytest.raises(ValueError, match="Cannot verify a neutral"):
        live.enrich_schedule_rows(slate, schedules)


def test_missing_live_lines_keep_current_calendar_lines(monkeypatch):
    slate, schedules = sample()
    slate[["spread_line", "total_line"]] = float("nan")
    monkeypatch.setattr(live.espn_live, "_get_json", lambda url: {"grass": True, "indoor": True})
    enriched, _ = live.enrich_schedule_rows(slate, schedules)
    assert enriched.spread_line.tolist() == [2.5]
    assert enriched.total_line.tolist() == [47.5]


def test_unknown_retractable_roof_does_not_use_outdoor_forecast(monkeypatch):
    slate, schedules = sample()
    schedules["roof"] = float("nan")
    slate["neutral_site"] = False
    monkeypatch.setattr(live.espn_live, "_get_json", lambda url: {"grass": False, "indoor": True})
    monkeypatch.setattr(live, "_venue_forecast", lambda *args: pytest.fail("unknown roof"))
    enriched, metadata = live.enrich_schedule_rows(slate, schedules)
    assert enriched[["temp", "wind"]].isna().all().all()
    assert metadata["coverage"] == {"unknown_roof": 1}
    assert metadata["by_game"][0]["weather"] == "unavailable"
    assert metadata["by_game"][0]["roof"] == "unknown"
    assert metadata["source_result"]["status"] == "unavailable"
    assert metadata["source_result"]["content_id"] is None
    json.dumps(metadata, allow_nan=False)  # API clients require valid JSON


@pytest.mark.parametrize(
    "home,away,venue,roof",
    [
        ("ATL", "CHI", "Mercedes-Benz Stadium", "closed"),
        ("IND", "TEN", "Lucas Oil Stadium", "open"),
    ],
)
def test_verified_game_roof_reaches_weather_and_feature_calendar(
    monkeypatch, home, away, venue, roof
):
    slate, schedules = sample()
    for frame in (slate, schedules):
        frame["home_team"], frame["away_team"] = home, away
    schedules["roof"] = float("nan")
    slate["neutral_site"] = False
    slate.at[0, "venue"] = {"fullName": venue}
    evidence = {
        "roof": roof,
        "url": "https://www.colts.com/game-day/verified-game",
        "value_kind": "official_game_roof_announcement",
    }
    seen = []

    def verified(game, *, metadata):
        assert snapshot.provider_replay_mode() is None
        seen.append((game["season"], game["week"], game["home_team"], game["away_team"]))
        return evidence

    monkeypatch.setattr(live.roof_reports, "fetch_verified_roof", verified)
    monkeypatch.setattr(live, "_venue_forecast", lambda *args: {"temp": 57.0, "wind": 8.0})
    monkeypatch.setenv("FF_DATASET_ID", "pinned-history")
    with snapshot.live_provider_sources():
        enriched, meta = live.enrich_schedule_rows(slate, schedules)
    assert seen == [(2026, 1, home, away)]
    assert enriched.roof.tolist() == [roof]
    assert enriched.temp.tolist() == ([65.0] if roof == "closed" else [57.0])
    assert enriched.wind.tolist() == ([0.0] if roof == "closed" else [8.0])
    assert meta["by_game"][0]["roof_announcement"] == evidence
    assert meta["by_game"][0]["weather"] == ("indoor" if roof == "closed" else "forecast")
    assert meta["source_result"]["status"] == "available"


def test_missing_game_roof_announcement_keeps_unknown_retractable_weather(monkeypatch):
    slate, schedules = sample()
    for frame in (slate, schedules):
        frame["home_team"], frame["away_team"] = "ATL", "CHI"
    schedules["roof"] = float("nan")
    slate["neutral_site"] = False
    slate.at[0, "venue"] = {"fullName": "Mercedes-Benz Stadium"}
    monkeypatch.setattr(live.roof_reports, "fetch_verified_roof", lambda game, *, metadata: None)
    monkeypatch.setattr(live, "_venue_forecast", lambda *args: pytest.fail("unknown roof"))
    enriched, meta = live.enrich_schedule_rows(slate, schedules)
    assert enriched[["temp", "wind"]].isna().all().all()
    assert meta["coverage"] == {"unknown_roof": 1}
    assert meta["by_game"][0]["roof_announcement"] is None


@pytest.mark.parametrize("decision", ["Closed", "Open"])
def test_dallas_awaiting_decision_then_refreshed_weather(monkeypatch, decision):
    slate, schedules = sample()
    for frame in (slate, schedules):
        frame["home_team"], frame["away_team"], frame["week"] = "DAL", "JAX", 16
    schedules["game_id"] = "2026_16_JAX_DAL"
    schedules["roof"] = float("nan")
    slate["kickoff"] = "2026-12-28T01:20Z"
    slate["neutral_site"] = False
    slate.at[0, "venue"] = {"id": "3687", "fullName": "AT&T Stadium"}
    monkeypatch.setattr(live.espn_live, "_get_json", lambda url: {"indoor": True})
    monkeypatch.setattr(
        live.nfl_source,
        "teams",
        lambda: pd.DataFrame({"team_abbr": ["JAX"], "team_name": ["Jacksonville Jaguars"]}),
    )
    index = "https://attstadium.com/events/"
    url = index + "jacksonville-jaguars-vs-dallas-cowboys/"
    pages = {
        index: f'<a href="{url}">Game details</a>',
        url: """<article><h1>Jacksonville Jaguars vs. Dallas Cowboys</h1>
        <span class="dateline">December 27, 2026</span>
        <p>The Dallas Cowboys will take on the Jacksonville Jaguars on Sunday, December 27
        at 7:20 PM at AT&amp;T Stadium.</p></article>""",
    }
    monkeypatch.setattr(live.roof_reports, "_read_html", pages.__getitem__)
    monkeypatch.setattr(live, "_venue_forecast", lambda *args: pytest.fail("unknown roof"))
    pending, meta = live.enrich_schedule_rows(slate, schedules)
    assert pending[["roof", "temp", "wind"]].isna().all().all()
    game = meta["by_game"][0]
    assert game["roof_check"]["status"] == "pending"
    assert game["roof_check"]["url"] == url
    assert game["roof_check"]["effective_event"]["kickoff"] == "2026-12-28T01:20:00+00:00"
    assert pd.Timestamp(game["roof_check"]["retrieved_at"]).tzinfo is not None
    assert game["roof_announcement"] is None
    assert game["weather"] == "unavailable"
    assert game["value_origin"] == "missing_for_imputation"
    assert meta["source_result"]["status"] == "unavailable"
    json.dumps(meta, allow_nan=False)

    pages[url] = pages[url].replace("</article>", f"<p>Roof: {decision}</p></article>")
    if decision == "Open":
        monkeypatch.setattr(live, "_venue_forecast", lambda *args: {"temp": 51.0, "wind": 7.0})
    refreshed, meta = live.enrich_schedule_rows(slate, schedules)
    game = meta["by_game"][0]
    assert "roof_check" not in game
    assert game["roof_announcement"]["roof"] == decision.lower()
    assert game["roof_announcement"]["url"] == url
    assert refreshed.roof.iloc[0] == decision.lower()
    assert (refreshed.temp.iloc[0], refreshed.wind.iloc[0]) == (
        (51.0, 7.0) if decision == "Open" else (65.0, 0.0)
    )
    assert meta["source_result"]["status"] == "available"
