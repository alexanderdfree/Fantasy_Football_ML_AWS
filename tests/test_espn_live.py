"""Unit tests for the ESPN live-data parsers (src/data/espn_live.py).

Pure-parser tests over fixture payloads shaped like the real ESPN responses —
no network. The key invariants: the spread-sign flip to nflverse convention,
team-code normalization, the espn_id-from-href extraction, and the active-roster
filtering.
"""

import pandas as pd
import pytest

from src.data import espn_live


@pytest.mark.unit
def test_espn_to_nflverse_team_maps_only_the_two_outliers():
    assert espn_live.espn_to_nflverse_team("LAR") == "LA"
    assert espn_live.espn_to_nflverse_team("WSH") == "WAS"
    # The other 30 pass through unchanged.
    for code in ("KC", "SF", "NE", "JAX", "LAC", "LV", "GB"):
        assert espn_live.espn_to_nflverse_team(code) == code
    assert espn_live.espn_to_nflverse_team(None) is None


@pytest.mark.unit
def test_norm_espn_id_strips_float_suffix():
    assert espn_live._norm_espn_id("4678006") == "4678006"
    assert espn_live._norm_espn_id(4678006) == "4678006"
    assert espn_live._norm_espn_id(4678006.0) == "4678006"
    assert espn_live._norm_espn_id("nan") is None
    assert espn_live._norm_espn_id(None) is None
    assert espn_live._norm_espn_id("") is None


@pytest.mark.unit
def test_extract_espn_id_from_headshot_then_links():
    assert (
        espn_live._extract_espn_id(
            {"headshot": {"href": "https://a.espncdn.com/i/headshots/nfl/players/full/2578570.png"}}
        )
        == "2578570"
    )
    # No headshot → fall back to the player link.
    assert (
        espn_live._extract_espn_id(
            {"links": [{"href": "https://www.espn.com/nfl/player/_/id/3139477/patrick-mahomes"}]}
        )
        == "3139477"
    )
    assert espn_live._extract_espn_id({}) is None


@pytest.mark.unit
def test_parse_scoreboard_flips_spread_to_home_perspective():
    # ESPN: negative spread = home favored. nflverse: positive = home favored.
    payload = {
        "season": {"year": 2026},
        "week": {"number": 1},
        "events": [
            {
                "id": "401",
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_SCHEDULED"}},
                        "competitors": [
                            {"homeAway": "home", "team": {"abbreviation": "SEA", "id": "26"}},
                            {"homeAway": "away", "team": {"abbreviation": "NE", "id": "17"}},
                        ],
                        "odds": [{"spread": -3.5, "overUnder": 44.5}],
                    }
                ],
            },
            {
                "id": "402",
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_SCHEDULED"}},
                        "competitors": [
                            {"homeAway": "home", "team": {"abbreviation": "IND", "id": "11"}},
                            {"homeAway": "away", "team": {"abbreviation": "BAL", "id": "33"}},
                        ],
                        # away (BAL) favored → ESPN reports +3.5 (home perspective).
                        "odds": [{"spread": 3.5, "overUnder": 49.5}],
                    }
                ],
            },
        ],
    }
    games = espn_live._parse_scoreboard_games(payload)
    assert len(games) == 2
    sea = games[0]
    assert sea["home_team"] == "SEA" and sea["away_team"] == "NE"
    assert sea["is_scheduled"] is True
    # SEA home-favored: ESPN -3.5 → nflverse +3.5.
    assert sea["spread_line"] == 3.5
    assert sea["total_line"] == 44.5
    ind = games[1]
    # IND home-underdog: ESPN +3.5 → nflverse -3.5.
    assert ind["spread_line"] == -3.5


@pytest.mark.unit
def test_parse_scoreboard_handles_missing_odds():
    payload = {
        "season": {"year": 2026},
        "week": {"number": 1},
        "events": [
            {
                "id": "1",
                "competitions": [
                    {
                        "status": {"type": {"name": "STATUS_SCHEDULED"}},
                        "competitors": [
                            {"homeAway": "home", "team": {"abbreviation": "GB", "id": "9"}},
                            {"homeAway": "away", "team": {"abbreviation": "MIN", "id": "16"}},
                        ],
                        "odds": [],
                    }
                ],
            }
        ],
    }
    games = espn_live._parse_scoreboard_games(payload)
    assert games[0]["spread_line"] is None
    assert games[0]["total_line"] is None


@pytest.mark.unit
def test_parse_roster_skips_inactive_groups_and_nonskill():
    payload = {
        "athletes": [
            {
                "position": "offense",
                "items": [
                    {"id": "1", "displayName": "Star WR", "position": {"abbreviation": "WR"}},
                    {"id": "2", "displayName": "Center", "position": {"abbreviation": "C"}},
                ],
            },
            {
                "position": "injuredReserveOrOut",
                "items": [
                    {"id": "3", "displayName": "Hurt RB", "position": {"abbreviation": "RB"}}
                ],
            },
            {
                "position": "practiceSquad",
                "items": [{"id": "4", "displayName": "PS TE", "position": {"abbreviation": "TE"}}],
            },
        ]
    }
    players = espn_live._parse_roster_players(payload, team_code="SEA")
    ids = {p["espn_id"] for p in players}
    assert ids == {"1"}  # only the active skill player; C / IR / PS excluded
    assert players[0]["position"] == "WR"
    assert players[0]["recent_team"] == "SEA"


@pytest.mark.unit
def test_roster_metadata_reaches_fetch_result_with_source_season(monkeypatch):
    payload = {
        "season": {"year": 2026},
        "athletes": [
            {
                "position": "offense",
                "items": [
                    {
                        "id": "4686658",
                        "displayName": "Mike Washington Jr.",
                        "position": {"abbreviation": "RB"},
                        "dateOfBirth": "2003-07-03T07:00Z",
                        "experience": {"years": 0},
                    },
                    {
                        "id": "3116136",
                        "displayName": "Justin Jackson",
                        "position": {"abbreviation": "RB"},
                        "dateOfBirth": "1996-04-22T07:00Z",
                        "debutYear": 2018,
                        "experience": {"years": 6},
                    },
                ],
            }
        ],
    }
    monkeypatch.setattr(espn_live, "_get_json", lambda _url: payload)
    monkeypatch.setattr(
        espn_live, "espn_to_gsis_map", lambda: {"4686658": "WAS569019", "3116136": "00-0034440"}
    )
    frame = espn_live.fetch_active_rosters({"13": "LV"}).set_index("player_id")
    assert frame.loc["WAS569019", "roster_birth_date"] == "2003-07-03T07:00Z"
    assert frame.loc["WAS569019", "roster_experience_years"] == 0
    assert frame.loc["WAS569019", "roster_season"] == 2026
    assert frame.loc["00-0034440", "roster_debut_year"] == 2018
    # Display metadata must not replace pipeline input fields.
    assert not {"birth_date", "entry_year", "rookie_year", "season"}.intersection(frame.columns)


@pytest.mark.unit
def test_roster_missing_metadata_stays_unknown():
    payload = {
        "athletes": [
            {
                "position": "offense",
                "items": [{"id": "1", "position": {"abbreviation": "WR"}, "age": 25}],
            }
        ]
    }
    player = espn_live._parse_roster_players(payload, team_code="SEA")[0]
    assert player["roster_birth_date"] is None  # Never synthesize DOB from current age.
    assert player["roster_experience_years"] is None
    assert player["roster_debut_year"] is None
    assert player["roster_season"] is None


@pytest.mark.unit
def test_parse_injuries_extracts_id_position_team():
    payload = {
        "injuries": [
            {
                "displayName": "Arizona Cardinals",
                "injuries": [
                    {
                        "status": "Out",
                        "athlete": {
                            "displayName": "Some RB",
                            "position": {"abbreviation": "RB"},
                            "team": {"abbreviation": "WSH"},
                            "headshot": {
                                "href": "https://a.espncdn.com/i/headshots/nfl/players/full/12345.png"
                            },
                        },
                    }
                ],
            }
        ]
    }
    recs = espn_live._parse_injuries(payload)
    assert len(recs) == 1
    r = recs[0]
    assert r["espn_id"] == "12345"
    assert r["position"] == "RB"
    assert r["team"] == "WAS"  # WSH → WAS
    assert r["status"] == "Out"


@pytest.mark.unit
def test_parse_depthchart_reranks_legacy_single_slot_entries():
    # ESPN's raw `rank` is grid-numbered (WRs 1, 4, 7); we re-rank by sorted
    # order when slot metadata is absent. Defense + fullback are dropped.
    payload = {
        "items": [
            {"name": "Base D", "positions": {"lde": {"athletes": [_dc(1, "999")]}}},
            {
                "name": "3WR 1TE",
                "positions": {
                    "qb": {"athletes": [_dc(2, "101"), _dc(1, "100")]},
                    "wr": {"athletes": [_dc(7, "202"), _dc(1, "200"), _dc(4, "201")]},
                    "fb": {"athletes": [_dc(1, "300")]},
                },
            },
        ]
    }
    entries = espn_live._parse_depthchart(payload)
    by_id = {e["espn_id"]: e for e in entries}
    assert "999" not in by_id and "300" not in by_id  # defense + FB excluded
    assert (by_id["100"]["position"], by_id["100"]["order"]) == ("QB", 1)
    assert by_id["101"]["order"] == 2
    # WR re-ranked by raw rank 1<4<7 -> order 1,2,3.
    assert [by_id[i]["order"] for i in ("200", "201", "202")] == [1, 2, 3]


@pytest.mark.unit
@pytest.mark.parametrize("shape", ["athlete_slots", "position_keys"])
@pytest.mark.parametrize("missing_identity", [False, True])
def test_live_depth_slots_match_training_through_current_week_context(
    monkeypatch, shape, missing_identity
):
    from src.data.loader import _normalize_espn_depth
    from src.prediction.upcoming import _fill_current_week_context

    # Actual ESPN core shape: one WR key, three athlete.slot values, and grid
    # ranks 1/4, 2/5, 3/6. Older payloads expose the slots as separate keys.
    ids = ["101", "102", "103", "104", "105", "106"]
    slots = [1, 2, 8, 1, 2, 8]
    crosswalk = {pid: f"g{pid}" for pid in ids}
    if missing_identity:
        del crosswalk["101"]
        del crosswalk["102"]
    positions = {}
    for rank, (pid, slot) in enumerate(zip(ids, slots, strict=True), 1):
        entry = _dc(rank, pid)
        if missing_identity and pid == "101":
            # One missing ESPN reference and one unmapped ESPN->GSIS identity:
            # both starters still occupy their slot ahead of the backups.
            entry["athlete"] = {}
        if shape == "athlete_slots":
            key = "wr"
            entry["slot"] = slot
        else:
            key = {1: "lwr", 2: "rwr", 8: "swr"}[slot]
        positions.setdefault(key, {"athletes": []})["athletes"].insert(0, entry)
    payload = {"items": [{"name": "3WR 1TE", "positions": positions}]}
    archive = pd.DataFrame(
        {
            "dt": ["2025-09-01T00:00:00Z"] * 6,
            "team": ["CIN"] * 6,
            "pos_grp": ["3WR 1TE"] * 6,
            "gsis_id": [crosswalk.get(pid) for pid in ids],
            "pos_abb": ["WR"] * 6,
            "pos_slot": slots,
            "pos_rank": list(range(1, 7)),
        }
    )
    schedule = pd.DataFrame(
        {
            "season": [2025],
            "week": [1],
            "game_type": ["REG"],
            "gameday": ["2025-09-07"],
            "home_team": ["CIN"],
            "away_team": ["CLE"],
        }
    )
    expected = (
        _normalize_espn_depth(archive, schedule, 2025)
        .set_index("gsis_id")
        .depth_team.astype(float)
        .to_dict()
    )
    monkeypatch.setattr(espn_live, "_get_json", lambda url: payload)
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", lambda: crosswalk)
    ranks = espn_live.fetch_depth_chart_ranks(2025, {"4": "CIN"})
    assert ranks == expected
    assert all(ranks[f"g{pid}"] == 2.0 for pid in ids[3:])
    if not missing_identity:
        assert all(ranks[f"g{pid}"] == 1.0 for pid in ids[:3])
    current = pd.DataFrame({"player_id": list(expected), "depth_chart_rank": 3.0})
    history = pd.DataFrame(columns=["player_id", "season", "week", "depth_chart_rank"])
    result = _fill_current_week_context(current, history, depth_chart_ranks=ranks)
    assert result.set_index("player_id").depth_chart_rank.to_dict() == expected


@pytest.mark.unit
def test_depth_player_uses_best_slot_across_formations():
    def slot(rank, pid, value):
        return {**_dc(rank, pid), "slot": value}

    groups = [
        {
            "positions": {
                "wr": {"athletes": [slot(1, "100", 1), slot(4, "101", 1), slot(2, "102", 2)]}
            }
        },
        {"positions": {"wr": {"athletes": [slot(1, "103", 1), slot(2, "101", 2)]}}},
    ]
    for ordered in (groups, list(reversed(groups))):
        entries = espn_live._parse_depthchart({"items": ordered})
        matches = [entry for entry in entries if entry["espn_id"] == "101"]
        assert matches == [{"espn_id": "101", "position": "WR", "order": 1}]


@pytest.mark.unit
def test_explicit_single_slot_preserves_source_depth_gaps():
    entries = espn_live._parse_depthchart(
        {
            "items": [
                {
                    "positions": {
                        "qb": {
                            "athletes": [
                                {**_dc(2, "100"), "slot": 9},
                                {**_dc(4, "101"), "slot": 9},
                            ]
                        }
                    }
                }
            ]
        }
    )
    assert {entry["espn_id"]: entry["order"] for entry in entries} == {"100": 2.0, "101": 4.0}


@pytest.mark.unit
@pytest.mark.parametrize("rank", [None, float("nan"), float("inf")])
@pytest.mark.parametrize("explicit_slots", [False, True])
def test_missing_depth_rank_does_not_create_a_starter(rank, explicit_slots):
    unknown, known = _dc(rank, "101"), _dc(2, "102")
    if explicit_slots:
        unknown["slot"], known["slot"] = 1, 2
    payload = {"items": [{"positions": {"wr": {"athletes": [unknown, known]}}}]}
    assert espn_live._parse_depthchart(payload) == [
        {"espn_id": "102", "position": "WR", "order": 1}
    ]


@pytest.mark.unit
def test_fetch_depth_chart_ranks_clamps_to_three_and_maps_gsis(monkeypatch):
    payload = {
        "items": [
            {
                "positions": {
                    "qb": {"athletes": [_dc(1, "100"), _dc(2, "101"), _dc(3, "102"), _dc(4, "103")]}
                }
            }
        ]
    }
    monkeypatch.setattr(espn_live, "_get_json", lambda url: payload)
    monkeypatch.setattr(
        espn_live,
        "espn_to_gsis_map",
        lambda: {"100": "00-A", "101": "00-B", "102": "00-C", "103": "00-D"},
    )
    observed = {}
    ranks = espn_live.fetch_depth_chart_ranks(2026, {"33": "BAL"}, observed=observed)
    assert observed == {("BAL", "QB", pid): rank for pid, rank in ranks.items()}
    # Order 1/2/3 map straight; the 4th-string clamps to the nflverse [1,3] cap.
    assert ranks == {"00-A": 1.0, "00-B": 2.0, "00-C": 3.0, "00-D": 3.0}


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["empty", "outage", "malformed"])
def test_depth_chart_never_promotes_a_prior_season_starter(monkeypatch, failure):
    calls = []

    def fake_get_json(url):
        calls.append(url)
        if failure == "outage":
            raise OSError("provider offline")
        return {"items": [] if failure == "empty" else [None]}

    monkeypatch.setattr(espn_live, "_get_json", fake_get_json)
    observed = {}
    meta = {}
    assert (
        espn_live.fetch_depth_chart_ranks(
            2026, {"33": "BAL"}, id_map={"100": "00-A"}, metadata=meta, observed=observed
        )
        == {}
    )
    assert observed == {}
    assert len(calls) == 1 and "/seasons/2026/" in calls[0]
    assert meta["status"] == "unavailable"
    assert meta["missing_teams"] == ["BAL"]


@pytest.mark.unit
def test_depth_chart_catalog_captures_the_current_source_document(monkeypatch):
    payload = {"items": [{"positions": {"qb": {"athletes": [_dc(1, "100")]}}}]}
    monkeypatch.setattr(espn_live, "_get_json", lambda url: payload)
    assert espn_live.fetch_depth_charts(2026, {"33": "BAL"}) == {
        "33": (2026, payload, [{"espn_id": "100", "position": "QB", "order": 1}])
    }


@pytest.mark.unit
def test_pinned_depth_preserves_capture_time_and_counts_only_scheduled_roles():
    roster = pd.DataFrame(
        {
            "recent_team": ["BAL", "KC", "KC"],
            "position": ["QB", "WR", "QB"],
            "player_id": ["00-A", "00-B", "00-C"],
        }
    )
    observed = {("BAL", "QB", "00-A"): 1.0, ("KC", "WR", "00-B"): 2.0}
    meta = {"fetched_at": "2026-09-12T12:00:00+00:00"}
    assert espn_live.depth_chart_ranks(
        2026, {"33": "BAL"}, observed, roster=roster, metadata=meta
    ) == {"00-A": 1.0}
    assert meta["fetched_at"] == "2026-09-12T12:00:00+00:00"
    assert meta["covered_teams"] == ["BAL"]
    assert meta["missing_players"] == 0
    assert meta["status"] == "available"


@pytest.mark.unit
def test_current_depth_chart_requires_matching_player_team_and_position(monkeypatch):
    payload = {
        "items": [
            {"positions": {"qb": {"athletes": [_dc(1, "100"), _dc(2, "101"), _dc(3, "102")]}}}
        ]
    }
    monkeypatch.setattr(
        espn_live, "_get_json", lambda url: payload if "/33/" in url else {"items": []}
    )
    roster = pd.DataFrame(
        {
            "recent_team": ["KC", "BAL", "BAL", "BAL"],
            "position": ["QB", "QB", "RB", "K"],
            "player_id": ["00-A", "00-B", "00-C", "00-K"],
        }
    )
    meta = {}
    observed = {}
    ranks = espn_live.fetch_depth_chart_ranks(
        2026,
        {"33": "BAL", "12": "KC"},
        id_map={"100": "00-A", "101": "00-B", "102": "00-C"},
        roster=roster,
        observed=observed,
        metadata=meta,
    )
    assert ranks == {"00-B": 2.0}
    assert observed == {
        ("BAL", "QB", "00-A"): 1.0,
        ("BAL", "QB", "00-B"): 2.0,
        ("BAL", "QB", "00-C"): 3.0,
    }
    assert meta["status"] == "partial"
    assert meta["mapped_players"] == 1
    assert meta["missing_players"] == 2
    assert meta["missing_teams"] == ["KC"]


@pytest.mark.unit
def test_injury_coverage_counts_unmatched_scheduled_skill_players_once(monkeypatch):
    now = espn_live.datetime.now(espn_live.UTC)
    records = [
        {"espn_id": eid, "position": pos, "team": team, "status": "Out"}
        for eid, pos, team in [
            ("100", "QB", "BAL"),
            ("101", "RB", "BAL"),
            ("101", "RB", "BAL"),
            ("102", "LB", "BAL"),
            ("103", "WR", "KC"),
            ("104", "PK", "BAL"),
        ]
    ]
    monkeypatch.setattr(
        espn_live,
        "_get_json",
        lambda url: {
            "status": "success",
            "season": {"year": 2026},
            "timestamp": now.isoformat(),
            "injuries": [{"id": "33", "injuries": []}],
        },
    )
    monkeypatch.setattr(espn_live, "_parse_injuries", lambda payload: records)
    report = espn_live.fetch_injury_report(2026, 16, {"33": "BAL"}, now=now, id_map={"100": "00-A"})
    assert report.metadata["unmapped_players"] == 2
    assert report.metadata["mapped_players"] == 1


@pytest.mark.unit
def test_injury_features_use_one_crosswalk_for_vacancies_and_worst_status():
    records = [
        {"espn_id": key, "status": status, "team": "BAL", "position": "WR"}
        for key, status in [
            ("A", "Questionable"),
            ("B", "Out"),
            ("B", "Questionable"),
            ("C", "Active"),
            ("D", "Doubtful"),
            ("E", "Injured Reserve"),
            ("F", "Suspension"),
            ("unmapped", "Out"),
        ]
    ]
    crosswalk = {key: f"00-{key}" for key in "ABCDEF"}
    injuries, statuses = espn_live._injury_features(records, 2026, 1, crosswalk)
    assert statuses == {"00-A": 0.5, "00-B": 0.0, "00-D": 0.1, "00-E": 0.0}
    assert injuries.set_index("gsis_id").report_status.to_dict() == {
        "00-B": "Out",
        "00-D": "Doubtful",
        "00-E": "Out",
        "00-F": "Out",
    }


def _dc(rank, athlete_id):
    """A depthchart athlete entry (rank + an athlete $ref carrying the id)."""
    return {"rank": rank, "athlete": {"$ref": f"http://core/athletes/{athlete_id}?lang=en"}}


@pytest.mark.unit
def test_get_json_sends_no_custom_user_agent(monkeypatch):
    """2026-08 incident pin: ESPN's WAF 403s custom (``ff-predictor/1.0``) and
    spoofed-browser UAs from non-browser clients, but passes honest tool UAs —
    ``_get_json`` must NOT re-add a custom User-Agent (urllib's default goes out)."""
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        return _Resp()

    monkeypatch.setattr(espn_live.urllib.request, "urlopen", fake_urlopen)
    assert espn_live._get_json("https://example.com/x") == {}
    assert not captured["req"].has_header("User-agent")


@pytest.mark.unit
def test_fetch_games_default_degrades_but_raise_on_error_raises(monkeypatch):
    def boom(url):
        raise RuntimeError("ESPN GET failed after 3 tries (403)")

    monkeypatch.setattr(espn_live, "_get_json", boom)
    assert espn_live.fetch_games(2026, 1) == []  # legacy defensive default
    with pytest.raises(RuntimeError):
        espn_live.fetch_games(2026, 1, raise_on_error=True)


@pytest.mark.unit
def test_next_unplayed_week_outage_raises_not_offseason(monkeypatch):
    """The 2026-08 silent-stale pin: when every scoreboard probe errors (ESPN
    403-ing the CI runner), ``next_unplayed_week`` must raise
    ``EspnUnreachableError`` rather than return None ("verified offseason") —
    None kept CI green while serving froze on a 20-day-old artifact."""
    calls = []

    def boom(url):
        calls.append(url)
        raise RuntimeError("403 Forbidden")

    monkeypatch.setattr(espn_live, "_get_json", boom)
    with pytest.raises(espn_live.EspnUnreachableError):
        espn_live.next_unplayed_week(2026)
    # Early abort: a hard outage must not grind through all 2x18 weekly probes.
    assert len(calls) == espn_live._CONSECUTIVE_FAILURE_ABORT


@pytest.mark.unit
def test_next_unplayed_week_verified_offseason_returns_none(monkeypatch):
    # Every probe SUCCEEDS and none has a scheduled game -> verified offseason.
    monkeypatch.setattr(espn_live, "fetch_games", lambda s, w, raise_on_error=False: [])
    assert espn_live.next_unplayed_week(2026, lookahead_seasons=0) is None


@pytest.mark.unit
def test_next_unplayed_week_tolerates_isolated_failures(monkeypatch):
    # Two isolated probe failures (below the consecutive-abort threshold), then
    # a played week, then a scheduled one -> blips don't mask the real answer.
    seq = iter(["err", "err", "played", "sched"])

    def fake(season, week, raise_on_error=False):
        kind = next(seq)
        if kind == "err":
            raise RuntimeError("blip")
        return [{"is_scheduled": kind == "sched"}]

    monkeypatch.setattr(espn_live, "fetch_games", fake)
    assert espn_live.next_unplayed_week(2026) == (2026, 4)


@pytest.mark.unit
def test_next_unplayed_week_partial_failures_without_week_raises(monkeypatch):
    # Failures interleaved with successful-but-empty probes (never hitting the
    # consecutive abort) and no scheduled week found: offseason can't be
    # verified, so returning None would be a guess -> raise.
    state = {"n": 0}

    def fake(season, week, raise_on_error=False):
        state["n"] += 1
        if state["n"] % 2:
            raise RuntimeError("blip")
        return []

    monkeypatch.setattr(espn_live, "fetch_games", fake)
    with pytest.raises(espn_live.EspnUnreachableError):
        espn_live.next_unplayed_week(2026, lookahead_seasons=0)


@pytest.mark.unit
def test_get_json_passes_extra_headers_without_adding_ua(monkeypatch):
    """The fantasy API needs X-Fantasy-Filter; extra headers must pass through
    while the no-custom-User-Agent contract still holds."""
    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        captured["req"] = req
        return _Resp()

    monkeypatch.setattr(espn_live.urllib.request, "urlopen", fake_urlopen)
    espn_live._get_json("https://example.com/x", headers={"X-Fantasy-Filter": '{"a":1}'})
    assert captured["req"].get_header("X-fantasy-filter") == '{"a":1}'
    assert not captured["req"].has_header("User-agent")


def _fantasy_stat(season, week, source, split, total, stats=None):
    return {
        "seasonId": season,
        "scoringPeriodId": week,
        "statSourceId": source,
        "statSplitTypeId": split,
        "appliedTotal": total,
        "stats": stats or {},
    }


def _fantasy_player(espn_id, pos_id, stats):
    return {"player": {"id": espn_id, "defaultPositionId": pos_id, "stats": stats}}


@pytest.mark.unit
def test_parse_fantasy_projections_selects_week_and_drops_placeholders():
    payload = {
        "players": [
            # QB with a genuine W1 projection (no receptions stat -> 0.0).
            _fantasy_player(100, 1, [_fantasy_stat(2026, 1, 1, 1, 19.23)]),
            # WR with a projection + receptions (id 53).
            _fantasy_player(200, 3, [_fantasy_stat(2026, 1, 1, 1, 19.97, {"53": 7.0087})]),
            # Only season-split (splitTypeId 0) + actuals (sourceId 0) -> skipped.
            _fantasy_player(
                300, 2, [_fantasy_stat(2026, 0, 1, 0, 250.0), _fantasy_stat(2026, 1, 0, 1, 12.0)]
            ),
            # 0.00 deep-bench placeholder -> "no genuine projection", dropped.
            _fantasy_player(400, 2, [_fantasy_stat(2026, 1, 1, 1, 0.0)]),
            # Defense (posId 16) -> out of scope.
            _fantasy_player(500, 16, [_fantasy_stat(2026, 1, 1, 1, 8.0)]),
            # Prior-season W1 entry only -> skipped.
            _fantasy_player(600, 3, [_fantasy_stat(2025, 1, 1, 1, 15.0)]),
        ]
    }
    recs = espn_live._parse_fantasy_projections(payload, 2026, 1)
    by_id = {r["espn_id"]: r for r in recs}
    assert set(by_id) == {"100", "200"}
    # Malformed receptions value degrades to 0.0 rather than raising.
    garbled = {
        "players": [_fantasy_player(700, 3, [_fantasy_stat(2026, 1, 1, 1, 9.0, {"53": "n/a"})])]
    }
    (rec,) = espn_live._parse_fantasy_projections(garbled, 2026, 1)
    assert rec["receptions"] == 0.0
    assert by_id["100"]["position"] == "QB"
    assert by_id["100"]["ppr_total"] == 19.23
    assert by_id["100"]["receptions"] == 0.0
    assert by_id["200"]["position"] == "WR"
    assert by_id["200"]["receptions"] == pytest.approx(7.0087)


@pytest.mark.unit
def test_fetch_fantasy_projections_maps_gsis_and_shapes_frame(monkeypatch):
    payload = {
        "players": [
            _fantasy_player(100, 1, [_fantasy_stat(2026, 1, 1, 1, 19.23)]),
            _fantasy_player(200, 3, [_fantasy_stat(2026, 1, 1, 1, 19.97, {"53": 7.0})]),
            # No crosswalk entry -> dropped with a logged count.
            _fantasy_player(999, 3, [_fantasy_stat(2026, 1, 1, 1, 9.0)]),
        ]
    }
    captured = {}

    def fake_get_json(url, headers=None):
        captured["url"] = url
        captured["headers"] = headers
        return payload

    monkeypatch.setattr(espn_live, "_get_json", fake_get_json)
    monkeypatch.setattr(espn_live, "espn_to_gsis_map", lambda: {"100": "00-QB", "200": "00-WR"})
    df = espn_live.fetch_fantasy_projections(2026, 1)
    assert "leaguedefaults/3" in captured["url"] and "scoringPeriodId=1" in captured["url"]
    assert "X-Fantasy-Filter" in captured["headers"]
    assert sorted(df["player_id"]) == ["00-QB", "00-WR"]
    row = df.set_index("player_id").loc["00-WR"]
    assert (row["season"], row["week"]) == (2026, 1)
    assert row["espn_ppr_total"] == pytest.approx(19.97)
    assert row["espn_receptions"] == pytest.approx(7.0)


@pytest.mark.unit
def test_live_archive_captures_only_requested_projections_from_the_display_response(monkeypatch):
    defense = _fantasy_player(
        900, 16, [_fantasy_stat(2026, 4, 1, 1, 7.0, {"120": 18, "127": 300, "99": 3.5})]
    )
    defense["player"]["proTeamId"] = 14
    payload = {
        "players": [
            _fantasy_player(
                100,
                3,
                [
                    _fantasy_stat(2026, 4, 0, 1, 23, {"42": 100}),
                    _fantasy_stat(2026, 4, 1, 0, 90, {"42": 400}),
                    _fantasy_stat(2026, 3, 1, 1, 9, {"42": "malformed"}),
                    _fantasy_stat(2026, 4, 1, 1, 17.25, {"42": 74.1534, "53": 6.1}),
                ],
            ),
            _fantasy_player(200, 5, [_fantasy_stat(2026, 4, 1, 1, 8, {"214": 57, "86": 1})]),
            _fantasy_player(300, 1, [_fantasy_stat(2026, 4, 1, 1, 0, {"3": 0})]),
            _fantasy_player(400, 5, [_fantasy_stat(2026, 4, 1, 1, 2, {"86": 2})]),
            _fantasy_player(500, 5, [_fantasy_stat(2026, 4, 1, 1, 8, {"214": 33})]),
            defense,
        ]
    }
    reads = []

    def get(url, **kwargs):
        reads.append(url)
        return payload

    monkeypatch.setattr(espn_live, "_get_json", get)
    frame = espn_live.fetch_fantasy_projections(
        2026, 4, id_map={"100": "WR1", "200": "K1", "300": "QB1", "400": "K2"}
    )
    assert len(reads) == 1
    assert frame["player_id"].tolist() == ["WR1"]
    assert frame["espn_ppr_total"].tolist() == [17.25]
    archived = {r["player_id"]: r for r in frame.attrs["archive_stats"]}
    # The sparse K and defense splits are insufficient for live grading.
    assert set(archived) == {"WR1"}
    assert archived["WR1"]["receiving_yards"] == 74.1534
    assert all((r["season"], r["week"]) == (2026, 4) for r in archived.values())


@pytest.mark.unit
def test_archive_rejects_ambiguous_ids_after_the_live_crosswalk(monkeypatch):
    payload = {
        "players": [
            _fantasy_player(i, 1, [_fantasy_stat(2026, 4, 1, 1, 18, {"3": 225})]) for i in (1, 2)
        ]
    }
    monkeypatch.setattr(espn_live, "_get_json", lambda *args, **kwargs: payload)
    frame = espn_live.fetch_fantasy_projections(2026, 4, id_map={"1": "QB1", "2": "QB1"})
    assert frame.attrs["archive_stats"] == []


@pytest.mark.unit
@pytest.mark.parametrize("bad_component", ["unavailable", float("nan")])
def test_unusable_espn_raw_stats_preserve_display_without_grading(monkeypatch, bad_component):
    payload = {
        "players": [_fantasy_player(1, 1, [_fantasy_stat(2026, 4, 1, 1, 18, {"3": bad_component})])]
    }
    monkeypatch.setattr(espn_live, "_get_json", lambda *args, **kwargs: payload)
    frame = espn_live.fetch_fantasy_projections(2026, 4, id_map={"1": "QB1"})
    assert frame["espn_ppr_total"].tolist() == [18]
    assert frame.attrs["archive_stats"] == []


@pytest.mark.unit
def test_fetch_fantasy_projections_empty_on_failure(monkeypatch):
    def boom(url, headers=None):
        raise RuntimeError("fantasy API down")

    monkeypatch.setattr(espn_live, "_get_json", boom)
    assert espn_live.fetch_fantasy_projections(2026, 1).empty


@pytest.mark.unit
def test_fetch_slate_handles_missing_odds(monkeypatch):
    """#1400 regression: one odds-less game must not TypeError the whole slate."""
    games = [
        {
            "game_id": "2026_05_NE_SEA",
            "season": 2026,
            "week": 5,
            "home_team": "SEA",
            "away_team": "NE",
            "home_team_id": "26",
            "away_team_id": "17",
            "spread_line": 3.5,
            "total_line": 44.5,
            "is_scheduled": True,
        },
        {
            # Odds off-board: the parser deliberately emits None (see
            # test_parse_scoreboard_handles_missing_odds).
            "game_id": "2026_05_MIN_GB",
            "season": 2026,
            "week": 5,
            "home_team": "GB",
            "away_team": "MIN",
            "home_team_id": "9",
            "away_team_id": "16",
            "spread_line": None,
            "total_line": None,
            "is_scheduled": True,
        },
    ]
    for game in games:
        game.update(kickoff="2026-10-11T17:00Z", venue={}, neutral_site=False, forecast_temp=None)
    monkeypatch.setattr(espn_live, "fetch_games", lambda season, week: games)

    team_rows, sched_rows = espn_live.fetch_slate(2026, 5)

    assert len(team_rows) == 4
    assert team_rows.kickoff.eq("2026-10-11T17:00Z").all()
    assert team_rows.groupby("game_id").size().tolist() == [2, 2]
    by_team = team_rows.set_index("recent_team")
    # Priced game: away side negated as before.
    assert float(by_team.loc["SEA", "spread_line"]) == 3.5
    assert float(by_team.loc["NE", "spread_line"]) == -3.5
    # Odds-less game: both sides keep the parser's None (NaN in the frame).
    assert pd.isna(by_team.loc["GB", "spread_line"])
    assert pd.isna(by_team.loc["MIN", "spread_line"])
    assert len(sched_rows) == 2
    assert pd.isna(sched_rows.set_index("game_id").loc["2026_05_MIN_GB", "spread_line"])
