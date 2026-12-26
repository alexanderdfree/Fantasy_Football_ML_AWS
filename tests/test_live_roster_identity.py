"""Live identities require corroboration and expose omissions to consumers."""

import copy
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from src.contracts import upcoming_status
from src.data import espn_live
from src.data.roster_identity import current_rosters, resolve_player

pytestmark = pytest.mark.unit


@pytest.fixture
def sources(monkeypatch):
    payload = {
        "season": {"year": 2026},
        "athletes": [
            {
                "position": "offense",
                "items": [
                    {
                        "id": "4431346",
                        "displayName": "Mark Redman",
                        "position": {"abbreviation": "TE"},
                        "dateOfBirth": "2002-01-20T08:00Z",
                    }
                ],
            }
        ],
    }
    reference = pd.DataFrame(
        [
            {
                "season": 2026,
                "week": 1,
                "team": "GB",
                "position": "TE",
                "player_id": "00-0040598",
                "full_name": "Mark Redman",
                "birth_date": "2002-01-20",
                "status": "ACT",
            }
        ]
    )
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {})
    monkeypatch.setattr(espn_live, "_get_json", lambda _: payload)
    return payload, reference


def fetch(reference):
    return espn_live.fetch_active_rosters({"9": "GB"}, season=2026, week=1, rosters_df=reference)


def test_recovers_active_player_and_shares_identity_with_injury_depth_consumers(sources):
    _, reference = sources
    frame = fetch(reference)
    assert frame.player_id.tolist() == ["00-0040598"]
    assert "4431346" not in espn_live.espn_to_gsis_map()
    assert frame.attrs["recovered_ids"] == {"4431346": "00-0040598"}
    records = [{"espn_id": "4431346", "status": "Out", "position": "TE", "team": "GB"}]
    ids = frame.attrs["recovered_ids"]
    injuries, statuses = espn_live._injury_features(records, 2026, 1, ids)
    assert injuries.gsis_id.tolist() == ["00-0040598"]
    assert statuses == {"00-0040598": 0.0}
    metadata = frame.attrs["source_metadata"]
    assert metadata["status"] == "available"
    assert metadata["parsed_players"] == metadata["mapped_players"] == 1
    assert metadata["recovered_players"] == 1


@pytest.mark.parametrize("status", ["EXE", "RES", "INA"])
def test_repeat_refresh_revalidates_recovered_eligibility(sources, status):
    _, reference = sources
    first = fetch(reference)
    reference.loc[0, "status"] = status
    second = fetch(reference)
    assert first.player_id.tolist() == ["00-0040598"]
    assert second.empty
    assert second.attrs["recovered_ids"] == {}
    assert second.attrs["source_metadata"]["status"] == "partial"


@pytest.mark.parametrize("primary_crosswalk", [False, True])
@pytest.mark.parametrize("status", ["DEV", "CUT", "RES", "INA"])
def test_current_official_inactive_identity_becomes_attributed_exclusion(
    sources, monkeypatch, primary_crosswalk, status
):
    _, reference = sources
    reference.loc[0, "status"] = status
    crosswalk = {"4431346": "00-0040598"} if primary_crosswalk else {}
    monkeypatch.setattr(espn_live, "_espn_to_gsis", crosswalk)
    evidence = {
        "player_id": "00-0040598",
        "team": "GB",
        "position": "TE",
        "status": status,
        "roster_url": "https://www.nfl.com/teams/green-bay-packers/roster",
    }
    verify = Mock(return_value=evidence)
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    assert frame.empty
    assert frame.attrs["recovered_ids"] == {}
    assert espn_live.espn_to_gsis_map() == crosswalk
    metadata = frame.attrs["source_metadata"]
    assert metadata["unresolved_players"] == []
    assert metadata["verified_exclusions"] == [evidence]
    assert metadata["status"] == "available"
    assert verify.call_args.args[:3] == ("GB", "TE", "Mark Redman")
    assert verify.call_args.kwargs["espn_player"]["espn_id"] == "4431346"


@pytest.mark.parametrize("primary_crosswalk", [False, True])
def test_unavailable_official_confirmation_preserves_unresolved_eligibility(
    sources, monkeypatch, primary_crosswalk
):
    _, reference = sources
    reference.loc[0, "status"] = "DEV"
    if primary_crosswalk:
        monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=Mock(return_value=None)),
    )
    assert frame.empty
    assert frame.attrs["source_metadata"]["status"] == "partial"
    assert frame.attrs["source_metadata"]["verified_exclusions"] == []
    assert frame.attrs["source_metadata"]["unresolved_players"][0]["reason"] == (
        "eligibility_unconfirmed:DEV"
    )


@pytest.mark.parametrize("primary_crosswalk", [False, True])
def test_official_eligibility_cannot_bypass_a_missing_identity_match(
    sources, monkeypatch, primary_crosswalk
):
    _, reference = sources
    reference.loc[0, "status"] = "DEV"
    reference.loc[0, "birth_date"] = "2002-01-21"
    if primary_crosswalk:
        monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    verify = Mock(side_effect=AssertionError("Mismatched identity must stay unresolved"))
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    assert frame.empty
    verify.assert_not_called()


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("status", "ACT"),
        ("season", 2025),
        ("week", 2),
        ("team", "LA"),
        ("position", "WR"),
        ("player_id", "00-0099999"),
    ],
)
def test_crosswalk_distinguishes_absent_week_from_conflicting_player(
    sources, monkeypatch, column, value
):
    _, reference = sources
    reference.loc[0, "status"] = "DEV"
    reference.loc[0, column] = value
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    verify = Mock(side_effect=AssertionError("No exact current inactive conflict"))
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    if column in {"team", "position", "player_id"}:
        assert frame.empty
        assert frame.attrs["source_metadata"]["unresolved_players"][0]["reason"] == (
            "missing_weekly_identity" if column == "player_id" else "conflicting_weekly_affiliation"
        )
    else:
        assert frame.player_id.tolist() == ["00-0040598"]
    verify.assert_not_called()


@pytest.mark.parametrize("status", ["RES", "INA", "EXE", "SUS", "RET", "UNKNOWN"])
def test_primary_id_cannot_override_nonactive_weekly_evidence(sources, monkeypatch, status):
    _, reference = sources
    reference["status"] = status
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    frame = fetch(reference)
    assert frame.empty
    assert frame.attrs["source_metadata"]["unresolved_players"][0]["reason"] == (
        "eligibility_unconfirmed:" + status
    )


@pytest.mark.parametrize("status", ["ACT", "RES", "INA"])
def test_stale_team_assignment_cannot_win_by_iteration_order(sources, monkeypatch, status):
    payload, reference = sources
    reference["status"] = status
    reference["espn_id"] = "4431346"
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    for teams in ({"9": "GB", "8": "DET"}, {"8": "DET", "9": "GB"}):
        frame = espn_live.fetch_active_rosters(teams, season=2026, week=1, rosters_df=reference)
        if status == "ACT":
            assert frame.recent_team.tolist() == ["GB"]
        else:
            assert frame.empty
        assert frame.attrs["source_metadata"]["status"] == "partial"


@pytest.mark.parametrize("confirmed", [False, True])
def test_primary_absent_from_current_week_is_not_presumed_active(sources, monkeypatch, confirmed):
    _, reference = sources
    reference = reference.assign(full_name="Another Player", player_id="00-0012345")
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    monkeypatch.setattr(
        espn_live, "_espn_to_crosswalk_alias", {"4431346": ("Mark Redman", "2002-01-20")}
    )
    cut = {"player_id": "00-0040598", "status": "CUT"}
    verify = Mock(return_value=cut if confirmed else None)
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_unlisted_exclusion=verify),
    )
    assert frame.empty
    verify.assert_called_once()
    meta = frame.attrs["source_metadata"]
    assert meta["verified_exclusions"] == ([cut] if confirmed else [])
    assert bool(meta["unresolved_players"]) is not confirmed


@pytest.mark.parametrize("primary", [False, True])
@pytest.mark.parametrize("confirmed", [False, True])
def test_ir_return_requires_official_active_identity(sources, monkeypatch, primary, confirmed):
    payload, reference = sources
    payload["athletes"][0]["position"] = "injuredReserveOrOut"
    reference["espn_id"] = "4431346"
    if primary:
        monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    evidence = {"player_id": "00-0040598", "status": "ACT"}
    verify = Mock(return_value=evidence if confirmed else None)
    result = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_activation=verify),
    )
    verify.assert_called_once()
    meta = result.attrs["source_metadata"]
    if confirmed:
        assert result.player_id.tolist() == ["00-0040598"]
        assert meta["verified_activations"] == [evidence]
        assert result.attrs["recovered_ids"] == ({} if primary else {"4431346": "00-0040598"})
    else:
        assert result.empty
        assert meta["unresolved_players"][0]["reason"] == "activation_unconfirmed"


@pytest.mark.parametrize("group", ["injuredReserveOrOut", "practiceSquad", "suspended"])
def test_ir_return_cannot_bypass_dob_or_reinstate_other_inactive_groups(
    sources, monkeypatch, group
):
    payload, reference = sources
    payload["athletes"][0]["position"] = group
    if group == "injuredReserveOrOut":
        reference["birth_date"] = "2002-01-22"
    reference["espn_id"] = "4431346"
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    verify = Mock(side_effect=AssertionError("Invalid reinstatement"))
    result = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_activation=verify),
    )
    assert result.empty
    verify.assert_not_called()


@pytest.mark.parametrize("confirmed", [False, True])
def test_crosswalk_with_conflicting_weekly_statuses_requires_official_confirmation(
    sources, monkeypatch, confirmed
):
    _, reference = sources
    reference = pd.concat([reference, reference.assign(status="DEV")])
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    evidence = {"player_id": "00-0040598", "team": "GB", "position": "TE", "status": "DEV"}
    verify = Mock(return_value=evidence if confirmed else None)
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    assert frame.empty
    verify.assert_called_once()
    metadata = frame.attrs["source_metadata"]
    if confirmed:
        assert metadata["status"] == "available"
        assert metadata["verified_exclusions"] == [evidence]
    else:
        assert metadata["status"] == "partial"
        assert metadata["unresolved_players"][0]["reason"] == "eligibility_unconfirmed:ACT,DEV"


def test_official_exclusion_cannot_retarget_a_primary_crosswalk_identity(sources, monkeypatch):
    _, reference = sources
    reference.loc[0, "status"] = "DEV"
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    verify = Mock(return_value={"player_id": "00-0099999", "status": "DEV"})
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    assert frame.empty
    assert frame.attrs["source_metadata"]["status"] == "partial"
    assert frame.attrs["source_metadata"]["verified_exclusions"] == []


def test_recovery_is_not_reused_when_the_next_weekly_reference_is_unavailable(sources):
    _, reference = sources
    assert not fetch(reference).empty
    second = fetch(None)
    assert second.empty
    assert (
        second.attrs["source_metadata"]["unresolved_players"][0]["reason"]
        == "identity_reference_unavailable"
    )


def test_build_local_recovery_reaches_depth_and_expert_consumers(sources, monkeypatch):
    _, reference = sources
    frame = fetch(reference)
    ids = frame.attrs["recovered_ids"]
    monkeypatch.setattr(espn_live, "_get_json", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        espn_live,
        "_parse_depthchart",
        lambda _: [{"espn_id": "4431346", "position": "TE", "order": 2}],
    )
    monkeypatch.setattr(
        espn_live,
        "_parse_fantasy_projections",
        lambda *args: [
            {
                "espn_id": "4431346",
                "position": "TE",
                "team": "GB",
                "team_id": "9",
                "ppr_total": 2.5,
                "receptions": 1.0,
            }
        ],
    )
    assert espn_live.fetch_depth_chart_ranks(2026, {"9": "GB"}, id_map=ids, roster=frame) == {
        "00-0040598": 2.0
    }
    points = espn_live.fetch_fantasy_projections(
        2026, 1, id_map=ids, roster=frame, team_id_to_code={"9": "GB"}
    )
    assert points.player_id.tolist() == ["00-0040598"]
    assert points.espn_ppr_total.tolist() == [2.5]
    assert "4431346" not in espn_live.espn_to_gsis_map()


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("season", 2025),
        ("week", 2),
        ("team", "LA"),
        ("position", "WR"),
        ("birth_date", "2002-01-21"),
        ("birth_date", None),
        ("player_id", "null"),
        ("player_id", None),
    ],
)
def test_wrong_context_or_missing_identity_cannot_create_player(sources, column, value):
    _, reference = sources
    reference.loc[0, column] = value
    frame = fetch(reference)
    assert frame.empty
    assert frame.attrs["source_metadata"]["status"] == "partial"
    assert len(frame.attrs["source_metadata"]["unresolved_players"]) == 1


def test_ambiguous_same_name_and_birthday_remains_unresolved(sources):
    _, reference = sources
    reference = pd.concat([reference, reference.assign(player_id="00-0099999")])
    frame = fetch(reference)
    assert frame.empty
    assert frame.attrs["source_metadata"]["unresolved_players"][0]["reason"] == "ambiguous_identity"


def test_fallback_identity_requires_unambiguous_team(sources):
    _, reference = sources
    frame = fetch(pd.concat([reference, reference.assign(team="LA")]))
    assert frame.empty
    assert (
        frame.attrs["source_metadata"]["unresolved_players"][0]["reason"]
        == "conflicting_weekly_affiliation"
    )


@pytest.mark.parametrize("birthday", ["2002-01-21", None])
@pytest.mark.parametrize(
    ("espn_id", "reason"),
    [
        (4431346.0, "ambiguous_identity"),
        ("123", "conflicting_espn_identity"),
        ("not-a-number", "conflicting_espn_identity"),
    ],
)
def test_weekly_id_conflict_survives_birthday_filter(sources, birthday, espn_id, reason):
    _, reference = sources
    other = reference.assign(player_id="00-0099999", espn_id=espn_id, birth_date=birthday)
    verify = Mock(side_effect=AssertionError("Identity conflicts cannot establish exclusion"))
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=pd.concat([reference, other], ignore_index=True),
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    assert frame.empty
    assert frame.attrs["recovered_ids"] == {}
    metadata = frame.attrs["source_metadata"]
    assert metadata["status"] == "partial"
    assert metadata["unresolved_players"][0]["reason"] == reason
    assert metadata["verified_exclusions"] == []
    verify.assert_not_called()


def test_birthday_still_disambiguates_namesakes_without_weekly_id_evidence(sources):
    _, reference = sources
    other = reference.assign(player_id="00-0099999", birth_date="2002-01-21")
    frame = fetch(pd.concat([other, reference], ignore_index=True))
    assert frame.attrs["recovered_ids"] == {"4431346": "00-0040598"}


@pytest.mark.parametrize("birthday", ["2002-01-21", None])
@pytest.mark.parametrize("status", ["INA", "RES"])
def test_matching_identity_keeps_all_weekly_eligibility_evidence(sources, birthday, status):
    _, reference = sources
    other = reference.assign(espn_id="4431346", birth_date=birthday, status=status)
    frame = fetch(pd.concat([reference, other], ignore_index=True))
    assert frame.empty
    assert frame.attrs["recovered_ids"] == {}
    unresolved = frame.attrs["source_metadata"]["unresolved_players"]
    assert unresolved[0]["reason"] == f"eligibility_unconfirmed:ACT,{status}"


@pytest.mark.parametrize("status", ["EXE", "INA", "RES", "UNKNOWN"])
def test_fallback_cannot_turn_uncertain_eligibility_into_active_player(sources, status):
    _, reference = sources
    reference.loc[0, "status"] = status
    frame = fetch(reference)
    assert frame.empty
    metadata = frame.attrs["source_metadata"]
    assert metadata["unresolved_players"][0]["reason"] == f"eligibility_unconfirmed:{status}"
    quality = upcoming_status.data_quality({"roster": metadata})
    assert any(issue["source"] == "roster" for issue in quality["issues"])


def test_conflicting_espn_identity_is_not_overridden(sources):
    _, reference = sources
    reference["espn_id"] = "123"
    frame = fetch(reference)
    assert frame.empty
    assert (
        frame.attrs["source_metadata"]["unresolved_players"][0]["reason"]
        == "conflicting_espn_identity"
    )


def test_missing_birthday_in_espn_is_not_a_name_only_match(sources):
    payload, reference = sources
    del payload["athletes"][0]["items"][0]["dateOfBirth"]
    assert fetch(reference).empty


def test_explicit_weekly_espn_id_cannot_override_dob_for_active_recovery(sources):
    _, reference = sources
    reference["espn_id"] = "4431346"
    reference["birth_date"] = "2002-01-21"
    result = fetch(reference)
    assert result.empty
    assert result.attrs["recovered_ids"] == {}
    assert result.attrs["source_metadata"]["status"] == "partial"


@pytest.mark.parametrize("dob", [None, "2002-01-21"])
def test_crosswalk_alias_requires_a_verified_birthday(sources, monkeypatch, dob):
    _, reference = sources
    reference["full_name"] = "Marcus Redman"
    monkeypatch.setattr(espn_live, "_espn_to_crosswalk_alias", {"4431346": ("Marcus Redman", dob)})
    assert fetch(reference).empty


def test_authoritative_crosswalk_still_works_without_weekly_reference(sources, monkeypatch):
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"4431346": "00-0040598"})
    verify = Mock(side_effect=AssertionError("A missing weekly reference is not a conflict"))
    frame = espn_live.fetch_active_rosters(
        {"9": "GB"},
        season=2026,
        week=1,
        rosters_df=None,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    assert frame.player_id.tolist() == ["00-0040598"]
    assert frame.attrs["source_metadata"]["recovered_players"] == 0
    verify.assert_not_called()


def test_wrong_roster_season_fails_instead_of_publishing(sources):
    payload, reference = sources
    payload["season"]["year"] = 2025
    with pytest.raises(ValueError, match="confirm season"):
        fetch(reference)


def test_identity_resolution_does_not_modify_reference(sources):
    payload, reference = sources
    before = reference.copy(deep=True)
    player = espn_live._parse_roster_players(copy.deepcopy(payload), "GB")[0]
    assert resolve_player(player, current_rosters(reference, 2026, 1))[0] == "00-0040598"
    pd.testing.assert_frame_equal(reference, before)


def test_crosswalk_name_alias_recovers_active_player_when_gsis_missing(monkeypatch):
    payload = {
        "season": {"year": 2026},
        "athletes": [
            {
                "position": "offense",
                "items": [
                    {
                        "id": "4691889",
                        "displayName": "Greg Desrosiers Jr.",
                        "position": {"abbreviation": "RB"},
                        "dateOfBirth": "2001-03-27T08:00Z",
                    }
                ],
            }
        ],
    }
    reference = pd.DataFrame(
        [
            {
                "season": 2026,
                "week": 16,
                "team": "LAC",
                "position": "RB",
                "player_id": "00-0041376",
                "full_name": "Gregory Desrosiers",
                "birth_date": "2001-03-27",
                "status": "ACT",
            }
        ]
    )
    monkeypatch.setattr(espn_live, "_espn_to_gsis", None)
    monkeypatch.setattr(espn_live, "_espn_to_crosswalk_alias", None)
    monkeypatch.setattr(
        espn_live.nfl_source,
        "player_ids",
        lambda: pd.DataFrame(
            [
                {
                    "espn_id": 4691889.0,
                    "gsis_id": float("nan"),
                    "name": "Gregory Desrosiers",
                    "birthdate": "2001-03-27",
                }
            ]
        ),
    )
    monkeypatch.setattr(espn_live, "_get_json", lambda _: payload)
    frame = espn_live.fetch_active_rosters(
        {"24": "LAC"}, season=2026, week=16, rosters_df=reference
    )
    assert frame.player_id.tolist() == ["00-0041376"]
    assert frame.attrs["recovered_ids"] == {"4691889": "00-0041376"}
    assert frame.attrs["source_metadata"]["status"] == "available"


def test_explicit_weekly_espn_id_resolves_dev_conflict_despite_espn_dob_typo(monkeypatch):
    payload = {
        "season": {"year": 2026},
        "athletes": [
            {
                "position": "offense",
                "items": [
                    {
                        "id": "3047876",
                        "displayName": "KhaDarel Hodge",
                        "position": {"abbreviation": "WR"},
                        "dateOfBirth": "1995-01-03T08:00Z",
                    }
                ],
            }
        ],
    }
    reference = pd.DataFrame(
        [
            {
                "season": 2026,
                "week": 16,
                "team": "SF",
                "position": "WR",
                "player_id": "00-0034854",
                "espn_id": "3047876",
                "full_name": "KhaDarel Hodge",
                "birth_date": "1994-01-03",
                "status": "DEV",
            }
        ]
    )
    monkeypatch.setattr(espn_live, "_espn_to_gsis", {"3047876": "00-0034854"})
    monkeypatch.setattr(espn_live, "_espn_to_crosswalk_alias", {})
    monkeypatch.setattr(espn_live, "_get_json", lambda _: payload)
    evidence = {
        "player_id": "00-0034854",
        "team": "SF",
        "position": "WR",
        "status": "DEV",
    }
    verify = Mock(return_value=evidence)
    frame = espn_live.fetch_active_rosters(
        {"25": "SF"},
        season=2026,
        week=16,
        rosters_df=reference,
        official_roster_verifier=SimpleNamespace(verify_inactive_identity=verify),
    )
    assert frame.empty
    assert frame.attrs["source_metadata"]["unresolved_players"] == []
    assert frame.attrs["source_metadata"]["verified_exclusions"] == [evidence]
    verify.assert_called_once()
