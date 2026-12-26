"""Exercise the live provider adapters and forecast consumer across an actual release."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src.artifacts import roster_release
from src.data import espn_live, nfl_source, team_depth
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
                    "status": {"injuredReserveOrOut": "RES", "practiceSquad": "DEV"}.get(
                        group, "ACT"
                    ),
                    "game_type": "REG",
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
    monkeypatch.setattr(team_depth, "fetch_team_depth", lambda *args, **kwargs: None)
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", lambda: pytest.fail("reused process cache"))
    monkeypatch.setattr(nfl_source, "rosters_weekly", lambda *args: pd.DataFrame(weekly))
    monkeypatch.setattr(nfl_source, "rosters", lambda *args: pd.DataFrame(weekly))

    def identities():
        assert provider_replay_mode() is None
        return pd.DataFrame(crosswalk)

    monkeypatch.setattr(nfl_source, "player_ids", identities)
    names = Mock(
        return_value=pd.DataFrame(
            {
                "gsis_id": ["p10"],
                "display_name": ["Name 10"],
                "common_first_name": ["Alternate"],
                "last_name": ["10"],
                "uncached_field": [123],
            }
        )
    )
    monkeypatch.setattr(nfl_source, "player_metadata", names)
    return SimpleNamespace(
        slate=slate,
        schedule=schedule,
        now=now,
        index=index,
        fetch=fetch,
        rosters=rosters,
        report=report,
        crosswalk=crosswalk,
        weekly=weekly,
        names=names,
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
    league.names.assert_called_once_with()
    assert meta["sources"]["player_metadata"]["status"] == "available"
    pd.testing.assert_frame_equal(
        loaded.tables["player_metadata"], league.names.return_value.drop(columns=["uncached_field"])
    )
    roster = tables["rosters"].set_index("espn_id")
    assert "eligible" not in roster
    assert roster.at["10", "modeled_roster_member"]  # Out, but part of the modeled roster.
    assert not roster.at["14", "modeled_roster_member"]  # Practice squad.
    assert set(loaded.active["player_id"]) == {"p10", "p12", "p20", "p22"}
    assert loaded.ranks == {"p20": 1.0}  # p10 is Out, but retains archive evidence.
    assert loaded.observed_depth == {("ARI", "QB", "p10"): 1.0, ("ATL", "QB", "p20"): 1.0}
    assert loaded.depth_metadata["fetched_at"] == loaded.source_times["depth"]
    assert loaded.depth_metadata["mapped_players"] == 1
    assert loaded.depth_metadata["missing_players"] == 0
    assert loaded.depth_metadata["covered_teams"] == ["ATL"]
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


def test_missing_primary_crosswalk_does_not_publish_weekly_only_identities(league):
    for row in league.crosswalk:
        row["gsis_id"] = None
    with pytest.raises(ValueError, match="No usable ESPN player ID crosswalk"):
        roster_sources.collect(2026, 1)


def _read_forecast(league, monkeypatch, tables, metadata):
    metadata["release_id"] = "a" * 64
    monkeypatch.setenv("FF_ROSTER_MODE", "active")
    monkeypatch.setenv("FF_MODEL_S3_BUCKET", "bucket")
    monkeypatch.setattr(roster_sources.boto3, "client", lambda _: None)
    monkeypatch.setattr(roster_release, "load_frames", lambda *a, **kw: (tables, metadata))
    return roster_sources.for_forecast(2026, 1, league.slate, league.schedule, datetime.now(UTC))


def test_scheduled_release_scopes_verified_returns_and_reserve_exclusions(league, monkeypatch):
    weekly = nfl_source.rosters_weekly([2026])
    weekly.loc[weekly.espn_id.isin(["13", "23", "33"]), "status"] = "ACT"
    weekly.loc[weekly.espn_id.eq("20"), "status"] = "RES"
    monkeypatch.setattr(nfl_source, "rosters_weekly", lambda _: weekly)
    verifier = Mock()
    monkeypatch.setattr(roster_sources, "OfficialRosterVerifier", lambda *a: verifier)
    verifier.verify_activation.side_effect = lambda player, _: (
        {"player_id": "p" + player["espn_id"], "team": player["recent_team"], "status": "ACT"}
        if player["espn_id"] in {"13", "33"}
        else None
    )
    exclusion = {"player_id": "p20", "team": "ATL", "status": "RES"}
    verifier.verify_inactive_identity.return_value = exclusion

    tables, metadata = roster_sources.collect(2026, 1)
    active = set(tables["active_rosters"]["player_id"])
    assert {"p13", "p33"} <= active
    assert not {"p20", "p23"} & active
    league_evidence = metadata["sources"]["roster"]["verified_activations"]
    assert {p["player_id"] for p in league_evidence} == {"p13", "p33"}
    scheduled = metadata["sources"]["scheduled_roster"]
    assert [p["player_id"] for p in scheduled["verified_activations"]] == ["p13"]
    assert scheduled["verified_exclusions"] == [exclusion]
    assert [p["espn_id"] for p in scheduled["unresolved_players"]] == ["23"]
    assert scheduled["status"] == "partial"
    loaded = _read_forecast(league, monkeypatch, tables, metadata)
    assert set(loaded.active["player_id"]) == {"p10", "p12", "p13", "p22"}


def test_only_scheduled_omissions_affect_the_forecast(league):
    # Unknown quarterbacks on one scheduled team and one team on bye.
    for tid in ("1", "3"):
        league.rosters[tid]["athletes"][0]["items"].append(
            {
                "id": f"900{tid}",
                "displayName": "Unknown",
                "position": {"abbreviation": "QB"},
            }
        )
    _, meta = roster_sources.collect(2026, 1)
    assert len(meta["sources"]["roster"]["unresolved_players"]) == 2
    scheduled = meta["sources"]["scheduled_roster"]
    assert [row["espn_id"] for row in scheduled["unresolved_players"]] == ["9001"]
    assert scheduled["status"] == "partial"
    assert scheduled["parsed_players"] == 5
    assert scheduled["mapped_players"] == 4
    assert scheduled["recovered_players"] == 1


@pytest.mark.parametrize(
    "failure", ["week", "matchup", "deadline", "age", "injury_age", "ids", "reserve", "trade"]
)
def test_mismatch_does_not_fall_back_to_live(league, monkeypatch, failure):
    tables, meta = roster_sources.collect(2026, 1)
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
    elif failure in {"reserve", "trade"}:
        weekly = tables["weekly_rosters"]
        column, value = ("status", "RES") if failure == "reserve" else ("team", "PHI")
        weekly.loc[weekly.player_id.eq("p20"), column] = value
    else:
        tables["active_rosters"].loc[0, "player_id"] = "other"
    with pytest.raises(ValueError):
        _read_forecast(league, monkeypatch, tables, meta)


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


def test_inactive_starter_remains_in_evidence_only(league, monkeypatch):
    tables, metadata = roster_sources.collect(2026, 1)
    tables["inactives"] = pd.DataFrame({"player_id": ["p20"]})
    loaded = _read_forecast(league, monkeypatch, tables, metadata)
    assert loaded.observed_depth == {("ARI", "QB", "p10"): 1.0, ("ATL", "QB", "p20"): 1.0}
    assert not loaded.ranks
    assert loaded.depth_metadata["missing_players"] == loaded.depth_metadata["mapped_players"] == 0


def test_team_depth_capture_replays_without_live_fetch(league, monkeypatch):
    league.rosters["2"]["athletes"][0]["items"][0]["position"]["abbreviation"] = "TE"
    next(row for row in league.weekly if row["espn_id"] == "20")["position"] = "TE"

    def fetch(url):
        if url.endswith("/2026/teams/2/depthcharts"):
            starter = {"rank": 1, "athlete": {"$ref": "/athletes/999"}}
            return {"items": [{"positions": {"qb": {"athletes": [starter]}}}]}
        return league.fetch(url)

    monkeypatch.setattr(espn_live, "_get_json", fetch)
    club_fetch = Mock(
        return_value=team_depth.TeamDepthChart(
            "https://www.atlantafalcons.com/team/depth-chart",
            league.now.isoformat(),
            {"TE": [(4, "Name 20")]},
            "2026 depth chart",
            2026,
        )
    )
    monkeypatch.setattr(team_depth, "fetch_team_depth", club_fetch)
    tables, metadata = roster_sources.collect(2026, 1)
    assert tables["rosters"].set_index("espn_id").at["20", "depth_rank"] == 3.0
    raw = metadata["raw"]["depth_charts"]["2"]["items"][0]["positions"]
    assert len(raw["qb"]["athletes"]) == 1
    loaded = _read_forecast(league, monkeypatch, tables, metadata)
    club_fetch.assert_called_once_with("ATL", season=2026, week=1)
    assert loaded.ranks == {"p20": 3.0}
    assert loaded.observed_depth["ATL", "TE", "p20"] == 3.0
    assert loaded.depth_metadata["team_chart_ranks"][0]["rank"] == 4
    assert loaded.depth_metadata["missing_players"] == 0


def test_missing_chart_does_not_use_prior_season_for_model_or_archive(league, monkeypatch):
    def fetch(url):
        assert "/2025/" not in url
        if url.endswith("/2026/teams/2/depthcharts"):
            return {"items": []}
        return league.fetch(url)

    monkeypatch.setattr(espn_live, "_get_json", fetch)
    tables, metadata = roster_sources.collect(2026, 1)
    assert metadata["sources"]["depth_charts"]["missing_teams"] == ["ATL"]
    directory = tables["rosters"].set_index("espn_id")
    assert pd.isna(directory.at["20", "depth_rank"])
    assert directory.at["10", "depth_rank"] == 1.0
    # Older verified releases may already contain a stale or mismatched rank.
    tables["depth_charts"] = pd.concat(
        [
            tables["depth_charts"],
            pd.DataFrame(
                [
                    dict(
                        team="ATL",
                        player_id="p20",
                        espn_id="20",
                        position="QB",
                        source_season=2025,
                        depth_rank=1.0,
                    ),
                    dict(
                        team="ATL",
                        player_id="p20",
                        espn_id="20",
                        position="RB",
                        source_season=2026,
                        depth_rank=1.0,
                    ),
                ]
            ),
        ]
    )
    loaded = _read_forecast(league, monkeypatch, tables, metadata)
    assert loaded.ranks == {}
    assert loaded.observed_depth == {("ARI", "QB", "p10"): 1.0}
    assert loaded.depth_metadata["status"] == "unavailable"
    assert loaded.depth_metadata["missing_players"] == 1
    assert "ATL" in loaded.depth_metadata["missing_teams"]


@pytest.mark.parametrize("missing", ["game_type", "last_name", "gsis_id", "empty_names"])
def test_rejects_incomplete_live_history_inputs(league, monkeypatch, missing):
    if missing == "game_type":
        weekly = nfl_source.rosters_weekly([2026]).drop(columns=[missing])
        monkeypatch.setattr(nfl_source, "rosters_weekly", lambda _: weekly)
    elif missing == "empty_names":
        league.names.return_value = league.names.return_value.iloc[:0]
    else:
        league.names.return_value = league.names.return_value.drop(columns=[missing])
    with pytest.raises(ValueError, match="incompatible nflverse roster inputs"):
        roster_sources.collect(2026, 1)
