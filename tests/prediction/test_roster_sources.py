"""Exercise the live provider adapters and forecast consumer across an actual release."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src.artifacts import roster_release
from src.data import espn_live, nfl_source
from src.data.providers.snapshot import provider_replay_mode
from src.prediction import publish_rosters, roster_sources
from tests.artifacts.storage import MemoryS3

pytestmark = pytest.mark.unit


@pytest.fixture
def league(monkeypatch):
    now = datetime.now(UTC)
    teams = {str(n): code for n, code in enumerate(sorted(roster_sources._TEAMS), 1)}
    index = [
        {"team": {"id": tid, "abbreviation": {"LA": "LAR", "WAS": "WSH"}.get(code, code)}}
        for tid, code in teams.items()
    ]
    slate = pd.DataFrame({"team_id": ["1", "2"], "recent_team": ["ARI", "ATL"]})
    schedule = pd.DataFrame(
        [
            {
                "game_id": "1",
                "kickoff": (now + timedelta(days=1)).isoformat(),
                "home_team": "ARI",
                "away_team": "ATL",
            }
        ]
    )
    payloads = {
        f"{espn_live._ESPN_BASE}/teams?limit=100": {"sports": [{"leagues": [{"teams": index}]}]}
    }
    crosswalk = []
    weekly = []
    rosters = {}
    for tid, code in teams.items():
        athletes = []
        for slot, (group, pos) in enumerate(
            [
                ("offense", "QB"),
                ("defense", "CB"),
                ("specialTeam", "PK"),
                ("injuredReserveOrOut", "RB"),
                ("practiceSquad", "TE"),
            ]
        ):
            eid = f"{tid}{slot}"
            item = {
                "id": eid,
                "displayName": f"Name {eid}",
                "position": {"abbreviation": pos},
                "dateOfBirth": "2000-04-01",
            }
            athletes.append({"position": group, "items": [item]})
            if eid != "10" and pos != "CB":
                crosswalk.append({"espn_id": int(eid), "gsis_id": f"p{eid}", "pfr_id": f"pf{eid}"})
            weekly.append(
                {
                    "player_id": f"p{eid}",
                    "team": code,
                    "position": pos,
                    "espn_id": eid,
                    "season": 2026,
                    "week": 1,
                    "full_name": item["displayName"],
                    "birth_date": "2000-04-01",
                    "status": "ACT",
                }
            )
        roster = {"team": {"id": tid}, "season": {"year": 2026}, "athletes": athletes}
        rosters[tid] = roster
        payloads[f"{espn_live._ESPN_BASE}/teams/{tid}/roster"] = roster
        payloads[f"{espn_live._CORE_BASE}/seasons/2026/teams/{tid}/depthcharts"] = {
            "items": [
                {
                    "positions": {
                        "qb": {"athletes": [{"rank": 1, "athlete": {"$ref": f"/athletes/{tid}0"}}]}
                    }
                }
            ]
        }
    report = {
        "status": "success",
        "season": {"year": 2026},
        "timestamp": now.isoformat(),
        "injuries": [
            {
                "id": "1",
                "injuries": [
                    {
                        "status": "Out",
                        "athlete": {
                            "position": {"abbreviation": "QB"},
                            "team": {"abbreviation": "ARI"},
                            "headshot": {
                                "href": "https://a.espncdn.com/i/headshots/nfl/players/full/10.png"
                            },
                        },
                    }
                ],
            },
            {"id": "2", "injuries": []},
        ],
    }
    payloads[f"{espn_live._ESPN_BASE}/injuries"] = report
    fetch = Mock(side_effect=payloads.__getitem__)
    monkeypatch.setenv("FF_DATA_RELEASE", "f" * 64)
    monkeypatch.setattr(espn_live, "fetch_slate", lambda *args: (slate, schedule))
    monkeypatch.setattr(espn_live, "_get_json", fetch)
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", lambda: pytest.fail("reused process cache"))
    monkeypatch.setattr(nfl_source, "rosters_weekly", lambda *args: pd.DataFrame(weekly))
    monkeypatch.setattr(nfl_source, "rosters", lambda *args: pd.DataFrame(weekly))

    def identities():
        assert provider_replay_mode() is None
        return pd.DataFrame(crosswalk)

    monkeypatch.setattr(nfl_source, "player_ids", identities)
    return SimpleNamespace(
        slate=slate,
        schedule=schedule,
        now=now,
        index=index,
        fetch=fetch,
        rosters=rosters,
        report=report,
        crosswalk=crosswalk,
    )


def test_roundtrip_uses_one_response_per_endpoint_and_excludes_byes(league, monkeypatch):
    tables, meta = roster_sources.collect(2026, 1)
    assert league.fetch.call_count == 66  # index + 32 rosters + 32 charts + one injury feed
    assert provider_replay_mode() is not None
    assert len(meta["raw"]["rosters"]) == len(meta["raw"]["depth_charts"]) == 32
    assert meta["sources"]["roster"]["recovered_players"] == 1
    s3 = MemoryS3()
    release_id = publish_rosters.stage_frames(s3, "bucket", tables, meta)
    roster_release.promote(s3, "bucket", release_id)
    directory = roster_release.load_directory(s3, "bucket")["players"]
    rows = {p["espn_id"]: p for p in directory}
    assert len(rows) == 160
    assert rows["10"]["injury_status"] == "Out"
    assert rows["11"]["player_id"] == "p11"
    assert meta["sources"]["roster"]["directory_coverage"] == {
        "players": 160,
        "weekly_recovered": 32,
        "unresolved": 0,
    }
    assert rows["12"]["position"] == "K"
    assert rows["13"]["status"] == "injuredReserveOrOut"
    assert rows["14"]["status"] == "practiceSquad"
    assert rows["30"]["inactive"] is None and rows["30"]["depth_rank"] == 1
    monkeypatch.setattr(roster_sources.boto3, "client", lambda _: s3)
    monkeypatch.setenv("FF_ROSTER_MODE", "active")
    monkeypatch.setenv("FF_ROSTER_BUCKET", "bucket")
    monkeypatch.setenv("FF_ROSTER_RELEASE", release_id)
    monkeypatch.setattr(espn_live, "_get_json", lambda _: pytest.fail("unexpected live fetch"))
    loaded = roster_sources.for_forecast(2026, 1, league.slate, league.schedule, datetime.now(UTC))
    assert loaded.release_id == release_id
    assert set(loaded.active["player_id"]) == {"p10", "p12", "p20", "p22"}
    assert loaded.ranks == {"p10": 1.0, "p20": 1.0}
    assert loaded.observed_depth == {("ARI", "QB", "p10"): 1.0, ("ATL", "QB", "p20"): 1.0}
    assert loaded.source_times == {
        name: meta["sources"]["depth_charts" if name == "depth" else name]["fetched_at"]
        for name in ("roster", "injuries", "inactives", "depth")
    }
    assert loaded.injuries.statuses == {"p10": 0.0}
    assert loaded.injuries.injuries["report_status"].tolist() == ["Out"]
    assert loaded.inactives.inactive_ids == set()
    assert loaded.ids["10"] == "p10"
    assert "11" not in loaded.ids
    assert len(loaded.weekly) == 160


@pytest.mark.parametrize(
    "failure", ["missing_team", "missing_group", "duplicate", "stale", "wrong_season"]
)
def test_bad_provider_cannot_replace_roster(league, failure):
    if failure == "missing_team":
        league.index.pop()
    elif failure == "missing_group":
        league.rosters["3"]["athletes"].pop(1)
    elif failure == "duplicate":
        league.rosters["3"]["athletes"][1]["items"][0]["id"] = "11"
    elif failure == "stale":
        league.report["timestamp"] = (league.now - timedelta(hours=5)).isoformat()
    else:
        league.rosters["31"]["season"]["year"] = 2025
    with pytest.raises(ValueError):
        roster_sources.collect(2026, 1)


def test_ambiguous_crosswalk_does_not_create_new_active_identity(league):
    league.crosswalk.append({"espn_id": "20", "gsis_id": "incorrect", "pfr_id": "wrong"})
    tables, meta = roster_sources.collect(2026, 1)
    assert meta["sources"]["roster"]["recovered_players"] == 2
    assert "incorrect" not in set(tables["active_rosters"].player_id)


@pytest.mark.parametrize("failure", ["week", "matchup", "deadline", "age", "injury_age", "ids"])
def test_mismatch_does_not_fall_back_to_live(league, monkeypatch, failure):
    tables, meta = roster_sources.collect(2026, 1)
    monkeypatch.setenv("FF_ROSTER_MODE", "active")
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "bucket")
    monkeypatch.setattr(roster_sources.boto3, "client", lambda _: None)
    monkeypatch.setattr(roster_release, "load_frames", lambda *a, **kw: (tables, meta))
    if failure == "week":
        meta["week"] += 1
    elif failure == "matchup":
        meta["games"][0]["away_team"] = "GB"
    elif failure == "deadline":
        kickoff = (league.now + timedelta(minutes=89)).isoformat()
        meta["games"][0]["kickoff"] = kickoff
        league.schedule["kickoff"] = kickoff
        meta["sources"]["inactives"]["fetched_at"] = (league.now - timedelta(minutes=4)).isoformat()
    elif failure == "age":
        meta["as_of"] = (league.now - timedelta(hours=5)).isoformat()
    elif failure == "injury_age":
        meta["sources"]["injuries"]["source_updated_at"] = (
            league.now - timedelta(hours=5)
        ).isoformat()
    else:
        tables["active_rosters"].loc[0, "player_id"] = "other"
    with pytest.raises(ValueError):
        roster_sources.for_forecast(2026, 1, league.slate, league.schedule, datetime.now(UTC))


def test_directory_identity_requires_independent_unambiguous_evidence(league, monkeypatch):
    weekly = nfl_source.rosters_weekly([2026])
    weekly.loc[weekly.espn_id == "11", "birth_date"] = "1999-04-01"
    weekly.loc[weekly.espn_id == "21", "team"] = "HOU"
    weekly.loc[weekly.espn_id == "31", "position"] = "DL"
    weekly.loc[weekly.espn_id == "41", "position"] = "DB"
    weekly.loc[weekly.espn_id == "51", "player_id"] = "p61"
    weekly.loc[weekly.espn_id == "71", "week"] = 2
    weekly.loc[weekly.espn_id == "81", "espn_id"] = "91"
    # A conflicting ESPN identity outside the current roster still vetoes the match.
    league.crosswalk.append({"espn_id": "12345678", "gsis_id": "p101"})
    monkeypatch.setattr(nfl_source, "rosters_weekly", lambda *args: weekly)
    tables, meta = roster_sources.collect(2026, 1)
    directory = tables["rosters"].set_index("espn_id")
    assert directory.loc["41", "player_id"] == "p41"
    unknown = {"11", "21", "31", "51", "61", "71", "81", "91", "101"}
    assert set(directory.index[directory["player_id"].isna()]) == unknown
    assert meta["sources"]["roster"]["directory_coverage"]["unresolved"] == len(unknown)
    assert "p41" not in set(tables["player_ids"].player_id)
    assert "p41" not in set(tables["active_rosters"].player_id)


def test_prior_chart_may_inform_model_but_never_establish_starter_membership(league, monkeypatch):
    def fetch(url):
        if url.endswith("/2026/teams/1/depthcharts"):
            return {"items": []}
        return league.fetch(url.replace("/2025/", "/2026/"))

    monkeypatch.setattr(espn_live, "_get_json", fetch)
    tables, metadata = roster_sources.collect(2026, 1)
    assert metadata["sources"]["depth_charts"]["prior_season_teams"] == ["ARI"]
    metadata["release_id"] = "a" * 64
    monkeypatch.setenv("FF_ROSTER_MODE", "active")
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "bucket")
    monkeypatch.setattr(roster_sources.boto3, "client", lambda _: None)
    monkeypatch.setattr(roster_release, "load_frames", lambda *a, **kw: (tables, metadata))
    loaded = roster_sources.for_forecast(2026, 1, league.slate, league.schedule, datetime.now(UTC))
    assert loaded.ranks == {"p10": 1.0, "p20": 1.0}
    assert loaded.observed_depth == {("ATL", "QB", "p20"): 1.0}
