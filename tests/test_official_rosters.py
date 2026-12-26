"""Inactive eligibility needs a current official table and corroborated identity."""

import copy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src.data import official_rosters as official
from src.data.espn_live import fetch_active_rosters

pytestmark = pytest.mark.unit

ROSTER_URL = "https://www.nfl.com/teams/chicago-bears/roster"
PROFILE_URL = "https://www.nfl.com/players/miller-moss/"


def roster_html(*, name="Miller Moss", position="QB", status="DEV", season=2026, link=None):
    # Reduced from the October 18 NFL roster's actual table/link structure.
    link = "/players/miller-moss/" if link is None else link
    header = "".join(f"<th>{column}</th>" for column in official._HEADERS)
    return (
        f"<title>Chicago Bears {season} Player Roster | NFL.com</title>"
        f"<table><thead><tr>{header}</tr></thead><tbody><tr>"
        '<td><div class="d3-o-media-object"><figure><img alt=""></figure>'
        f'<a class="nfl-o-roster__player-name nfl-o-cta--link" href="{link}">'
        f"{name}</a></div></td><td></td><td>{position}</td><td>{status}</td>"
        "<td>73</td><td>211</td><td>R</td><td>Louisville</td></tr></tbody></table>"
    )


def profile_document():
    # NFL profile JSON-LD uses startDate for debut, not the roster's season.
    return {
        "@type": "SportsTeam",
        "name": "Chicago Bears",
        "member": {
            "@type": "OrganizationRole",
            "startDate": "2026",
            "roleName": "QB",
            "member": {"@type": "Person", "name": "Miller Moss", "birthDate": "2002-03-19"},
        },
    }


def profile_html(document=None):
    return '<script type="application/ld+json">' + json.dumps(document) + "</script>"


def profile_header(name="Miller Moss", position="QB"):
    # The real Jack Stoll profile omits roleName but retains these header fields.
    return (
        f'<h1 class="nfl-c-player-header__title">{name}</h1>'
        '<div class="nfl-c-player-header__player-data nfl-u-hide-empty">'
        f'<span class="nfl-c-player-header__position"> {position} </span></div>'
    )


@pytest.fixture
def sources(monkeypatch):
    document = profile_document()
    source = SimpleNamespace(
        pages={ROSTER_URL: roster_html(), PROFILE_URL: profile_html(document)},
        calls=[],
        document=document,
        reference=pd.DataFrame(
            [
                {
                    "season": 2026,
                    "week": 6,
                    "team": "CHI",
                    "position": "QB",
                    "player_id": "00-0041172",
                    "full_name": "Miller Moss",
                    "birth_date": "2002-03-19",
                    "espn_id": None,
                    "status": "DEV",
                }
            ]
        ),
        espn={
            "espn_id": "4431580",
            "espn_name": "Miller Moss",
            "position": "QB",
            "recent_team": "CHI",
            "roster_birth_date": "2002-03-19T08:00Z",
        },
    )

    def read(url):
        source.calls.append(url)
        value = source.pages[url]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(official, "_read_html", read)
    monkeypatch.setattr(
        official.nfl_source,
        "teams",
        lambda: pd.DataFrame(
            {
                "team_abbr": ["CHI", "LAC", "SD", "LA", "STL", "SF"],
                "team_name": [
                    "Chicago Bears",
                    "Los Angeles Chargers",
                    "San Diego Chargers",
                    "Los Angeles Rams",
                    "St. Louis Rams",
                    "San Francisco 49ers",
                ],
            }
        ),
    )
    return source


def verify(source, *, verifier=None, espn=False):
    verifier = verifier or official.OfficialRosterVerifier(2026, 6)
    return verifier.verify_inactive_identity(
        "CHI", "QB", "Miller Moss", source.reference, espn_player=source.espn if espn else None
    )


def test_known_practice_squad_identity_has_attributed_source_receipt(sources):
    result = verify(sources, espn=True)
    assert result["player_id"] == "00-0041172"
    assert result["status"] == "DEV"
    assert (result["team"], result["position"]) == ("CHI", "QB")
    assert result["source_season"] == 2026
    assert result["effective_period"] == {"season": 2026, "week": 6}
    assert result["roster_url"] == ROSTER_URL
    assert result["profile_url"] == PROFILE_URL
    assert result["retrieved_at"].endswith("+00:00")
    for key in ("content_id", "roster_sha256", "profile_sha256"):
        assert len(result[key]) == 64
    assert result["value_kind"] == "official_roster_inactive_identity"
    assert sources.calls == [ROSTER_URL, PROFILE_URL]


@pytest.mark.parametrize("status", ["DEV", "CUT"])
def test_verified_persistent_official_statuses_establish_exclusion(sources, status):
    sources.pages[ROSTER_URL] = roster_html(status=status)
    assert verify(sources)["status"] == status


@pytest.mark.parametrize("status", ["RES", "INA"])
def test_temporary_exclusion_requires_same_week_confirmation_and_verified_id(sources, status):
    sources.pages[ROSTER_URL] = roster_html(status=status)
    sources.reference["status"] = status
    assert verify(sources, espn=True)["status"] == status
    sources.espn["roster_birth_date"] = "2001-03-19"
    assert verify(sources, espn=True) is None
    sources.reference["espn_id"] = "4431580"
    assert verify(sources, espn=True)["status"] == status
    sources.reference = pd.concat([sources.reference, sources.reference.assign(status="ACT")])
    assert verify(sources, espn=True) is None


def test_exempt_exclusion_requires_current_week_match_and_strict_birthday(sources):
    sources.pages[ROSTER_URL] = roster_html(status="EXE")
    sources.reference["status"] = "EXE"
    sources.reference["espn_id"] = "4431580"
    assert verify(sources, espn=True)["status"] == "EXE"
    sources.espn["roster_birth_date"] = "2001-03-19"
    assert verify(sources, espn=True) is None


def test_only_strict_concordant_identity_can_establish_activation(sources):
    verifier = official.OfficialRosterVerifier(2026, 6)
    sources.pages[ROSTER_URL] = roster_html(status="ACT")
    sources.reference["status"] = "ACT"
    assert verifier.verify_activation(sources.espn, sources.reference) is None
    sources.reference["espn_id"] = "4431580"
    result = verifier.verify_activation(sources.espn, sources.reference)
    assert result["status"] == "ACT"
    assert result["value_kind"] == "official_roster_activation"
    for mutation in (
        {"birth_date": "2001-03-19"},
        {"status": "RES"},
        {"espn_id": "123"},
        {"team": "GB"},
    ):
        conflict = pd.concat([sources.reference, sources.reference.assign(**mutation)])
        assert verifier.verify_activation(sources.espn, conflict) is None
    sources.espn["roster_birth_date"] = "2001-03-19"
    assert verifier.verify_activation(sources.espn, sources.reference) is None


@pytest.mark.parametrize("status", ["ACT", "CUT", "RES"])
def test_unlisted_cut_requires_crosswalk_and_profile_identity(sources, status):
    sources.pages[ROSTER_URL] = roster_html(status=status)
    current = sources.reference.assign(full_name="Teammate", player_id="00-0000001")
    verifier = official.OfficialRosterVerifier(2026, 6)
    alias = ("Miller Moss", "2002-03-19")

    def check(ref=current, bound=alias):
        return verifier.verify_unlisted_exclusion(sources.espn, "00-0041172", bound, ref)

    result = check()
    if status == "CUT":
        assert result["status"] == status
        assert result["identity_source"] == "primary_crosswalk_unlisted"
    else:
        assert result is None
    assert check(bound=None) is None
    assert check(bound=("Miller Moss", "2001-03-19")) is None
    assert check(bound=("Someone Else", "2002-03-19")) is None
    assert check(current.assign(full_name="Miller Moss")) is None
    assert check(current.assign(espn_id="4431580")) is None
    assert check(current.assign(player_id="00-0041172", team="LAC")) is None
    assert check(current.iloc[:0]) is None


@pytest.fixture
def retirement(monkeypatch):
    # Detroit, 2026 week 16. The fantasy crosswalk gives 1995, ESPN and
    # nflverse players give 1996. The last season's ACT is not the NGS status.
    data = SimpleNamespace(
        html=roster_html(name="Jahmyr Gibbs", position="RB", status="ACT").replace(
            "Chicago Bears", "Detroit Lions"
        ),
        weekly=pd.DataFrame(
            [
                dict(
                    team="DET",
                    position="RB",
                    status="ACT",
                    full_name="Jahmyr Gibbs",
                    season=2026,
                    week=16,
                    espn_id="4429795",
                    player_id="00-0039139",
                )
            ]
        ),
        players=pd.DataFrame(
            [
                dict(
                    display_name="Justin Jackson",
                    birth_date="1996-04-22",
                    latest_team="DET",
                    gsis_id="00-0034440",
                    espn_id="3116136",
                    esb_id="JAC283219",
                    position="RB",
                    last_season=2022,
                    status="ACT",
                    ngs_status="RET",
                    ngs_status_short_description="R/Retired",
                )
            ]
        ),
        move_season=2023,
        move=dict(
            date="2023-08-10",
            transaction_type="reserve-list",
            transaction_code="RE02",
            description="Reserve/Retired",
            full_name="Justin Jackson",
            gsis_id="00-0034440",
            esb_id="JAC283219",
            from_team="DET",
            to_team="DET",
        ),
        other_moves=[],
    )

    def moves(season):
        if season == data.move_season:
            return pd.DataFrame([data.move, *data.other_moves]).assign(season=season)
        return pd.DataFrame([data.move]).assign(
            season=season, date=f"{season}-08-10", gsis_id="other", esb_id="other"
        )

    monkeypatch.setattr(official, "_read_html", lambda url: data.html)
    monkeypatch.setattr(
        official.nfl_source,
        "teams",
        lambda: pd.DataFrame({"team_abbr": ["DET"], "team_name": ["Detroit Lions"]}),
    )
    monkeypatch.setattr(official.nfl_source, "player_metadata", lambda: data.players)
    monkeypatch.setattr(official.nfl_source, "transactions_release", moves)
    return data


def retirement_result(data):
    athlete = {
        "id": "3116136",
        "displayName": "Justin Jackson",
        "position": {"abbreviation": "RB"},
        "dateOfBirth": "1996-04-22T07:00Z",
    }
    roster = fetch_active_rosters(
        {"8": "DET"},
        season=2026,
        week=16,
        rosters_df=data.weekly,
        official_roster_verifier=official.OfficialRosterVerifier(2026, 16),
        id_maps=({"3116136": "00-0034440"}, {"3116136": ("Justin Jackson", "1995-04-22")}),
        payloads={
            "8": {
                "season": {"year": 2026},
                "athletes": [{"position": "offense", "items": [athlete]}],
            }
        },
    )
    assert roster.empty and not roster.attrs["recovered_ids"]
    return roster.attrs["source_metadata"]


def test_confirmed_retirement_is_audited_without_adding_a_projection(retirement):
    meta = retirement_result(retirement)
    assert meta["status"] == "available"
    assert meta["unresolved_players"] == []
    (evidence,) = meta["verified_exclusions"]
    assert evidence["status"] == "RET"
    assert evidence["transaction_date"] == "2023-08-10"
    assert evidence["transaction_seasons"] == [2022, 2023, 2024, 2025, 2026]
    assert evidence["roster_url"] == "https://www.nfl.com/teams/detroit-lions/roster"
    for key in ("content_id", "player_sha256", "transactions_sha256", "roster_sha256"):
        assert len(evidence[key]) == 64


@pytest.mark.parametrize("date", ["2025-12-20", "2026-01-12"])
def test_retirement_in_final_playing_season_uses_league_year(retirement, date):
    retirement.players["last_season"] = retirement.move_season = 2025
    retirement.move["date"] = date
    (evidence,) = retirement_result(retirement)["verified_exclusions"]
    assert evidence["transaction_seasons"] == [2025, 2026]
    assert evidence["transaction_season"] == 2025
    assert evidence["transaction_date"] == date


def test_current_league_year_retirement_preserves_weekly_warning(retirement):
    retirement.move_season = 2026
    retirement.move["date"] = "2026-08-10"
    meta = retirement_result(retirement)
    assert meta["verified_exclusions"] == []
    assert meta["unresolved_players"][0]["reason"] == "missing_weekly_identity"


@pytest.mark.parametrize(
    "change",
    [
        {"ngs_status": "ACT"},
        {"last_season": 2026},
        {"latest_team": "GB"},
        {"birth_date": "1995-04-22"},
        {"position": "WR"},
        {"espn_id": "99"},
        {"gsis_id": "other"},
        {"display_name": "Other Player"},
        {"esb_id": None},
    ],
)
def test_unlisted_retirement_requires_exact_ngs_identity(retirement, change):
    retirement.players = retirement.players.assign(**change)
    assert retirement_result(retirement)["status"] == "partial"


@pytest.mark.parametrize(
    "change", [{"espn_id": "3116136"}, {"player_id": "00-0034440"}, {"full_name": "Justin Jackson"}]
)
def test_retirement_cannot_override_a_possible_weekly_return_elsewhere(retirement, change):
    other = retirement.weekly.assign(team="GB", **change)
    retirement.weekly = pd.concat([retirement.weekly, other])
    assert retirement_result(retirement)["status"] == "partial"


@pytest.mark.parametrize(
    "case", ["active", "stale", "ambiguous", "not_retired", "same_day", "later", "outage"]
)
def test_conflicting_or_incomplete_retirement_evidence_preserves_warning(
    retirement, case, monkeypatch
):
    if case == "active":
        retirement.html = retirement.html.replace("Jahmyr Gibbs", "Justin Jackson")
    elif case == "stale":
        retirement.html = retirement.html.replace("2026", "2025")
    elif case == "ambiguous":
        retirement.players = pd.concat([retirement.players, retirement.players.assign(espn_id="9")])
    elif case == "not_retired":
        retirement.move["transaction_code"] = "RE03"
    elif case in {"same_day", "later"}:
        date = "2023-08-10" if case == "same_day" else "2023-10-10"
        retirement.other_moves.append(
            {**retirement.move, "gsis_id": None, "date": date, "transaction_code": "FA01"}
        )
    else:
        monkeypatch.setattr(
            official.nfl_source, "transactions_release", lambda year: pd.DataFrame()
        )
    meta = retirement_result(retirement)
    assert meta["verified_exclusions"] == []
    assert meta["unresolved_players"][0]["reason"] == "missing_weekly_identity"


@pytest.mark.parametrize(
    "status",
    ["ACT", "INA", "RES", "EXE", "RET", "SUS", "TRC", "TRD", "UNKNOWN", "", "active", "DEV ACT"],
)
def test_transient_unverified_or_unknown_status_does_not_establish_exclusion(sources, status):
    sources.pages[ROSTER_URL] = roster_html(status=status)
    assert verify(sources) is None
    assert sources.calls == [ROSTER_URL]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("season", 2025),
        ("week", 5),
        ("team", "LAC"),
        ("position", "WR"),
        ("full_name", "Other Quarterback"),
        ("birth_date", None),
        ("player_id", None),
    ],
)
def test_wrong_or_missing_weekly_context_does_not_establish_identity(sources, column, value):
    sources.reference.loc[0, column] = value
    assert verify(sources) is None
    assert not sources.calls


def test_missing_weekly_reference_cannot_resolve_from_name_alone(sources):
    sources.reference = None
    assert verify(sources) is None
    assert not sources.calls


def test_ambiguous_weekly_ids_and_conflicting_birthdays_remain_unresolved(sources):
    sources.reference = pd.concat(
        [sources.reference, sources.reference.assign(player_id="00-0041173")]
    )
    assert verify(sources) is None
    sources.reference.loc[:, "player_id"] = "00-0041172"
    sources.reference.iloc[1, sources.reference.columns.get_loc("birth_date")] = "2002-03-20"
    assert verify(sources) is None
    assert not sources.calls


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("espn_id", None),
        ("espn_name", "Other Quarterback"),
        ("roster_birth_date", "2002-03-20"),
        ("recent_team", "LAC"),
        ("position", "TE"),
    ],
)
def test_optional_espn_corroboration_must_agree(sources, field, value):
    sources.espn[field] = value
    assert verify(sources, espn=True) is None
    assert not sources.calls


def test_espn_id_conflict_in_weekly_reference_cannot_be_overridden(sources):
    sources.reference.loc[0, "espn_id"] = "123"
    assert verify(sources, espn=True) is None
    sources.reference.loc[0, "espn_id"] = "4431580.0"
    assert verify(sources, espn=True)["player_id"] == "00-0041172"


def test_conflicting_weekly_espn_ids_remain_unresolved_without_incoming_espn(sources):
    sources.reference = pd.concat(
        [sources.reference.assign(espn_id="123"), sources.reference.assign(espn_id="456")]
    )
    assert verify(sources) is None


@pytest.mark.parametrize("same_gsis", [True, False])
def test_dob_exception_requires_a_unique_weekly_id_mapping_in_both_directions(sources, same_gsis):
    sources.espn["roster_birth_date"] = "2001-03-19"
    sources.reference["espn_id"] = "4431580"
    duplicate = sources.reference.assign(
        team="LAC",
        espn_id="11111" if same_gsis else "4431580",
        player_id="00-0041172" if same_gsis else "00-9999999",
    )
    sources.reference = pd.concat([sources.reference, duplicate], ignore_index=True)
    assert verify(sources, espn=True) is None
    assert not sources.calls


@pytest.mark.parametrize("espn_id", ["invalid", "4431580.5", "-1"])
def test_malformed_nonmissing_weekly_espn_id_is_not_treated_as_absent(sources, espn_id):
    sources.reference.loc[0, "espn_id"] = espn_id
    assert verify(sources) is None
    assert not sources.calls


@pytest.mark.parametrize("change", ["season", "team", "headers", "name", "position", "duplicate"])
def test_wrong_or_ambiguous_official_roster_remains_unresolved(sources, change):
    html = roster_html()
    if change == "season":
        html = roster_html(season=2025)
    elif change == "team":
        html = html.replace("Chicago Bears", "Los Angeles Chargers")
    elif change == "headers":
        html = html.replace("<th>Status</th>", "<th>Eligibility</th>")
    elif change == "name":
        html = roster_html(name="Other Quarterback")
    elif change == "position":
        html = roster_html(position="TE")
    elif change == "duplicate":
        html += html
    sources.pages[ROSTER_URL] = html
    assert verify(sources) is None


@pytest.mark.parametrize(
    "link",
    [
        "https://other.example/players/miller-moss/",
        "http://www.nfl.com/players/miller-moss/",
        "/players/miller-moss/?season=2026",
        "/players/miller-moss/#info",
        "/news/miller-moss/",
        "",
    ],
)
def test_profile_must_be_an_unambiguous_official_player_link(sources, link):
    sources.pages[ROSTER_URL] = roster_html(link=link)
    assert verify(sources) is None
    assert sources.calls == [ROSTER_URL]


@pytest.mark.parametrize("change", ["team", "position", "name", "birthday", "missing", "duplicate"])
def test_conflicting_or_missing_profile_identity_remains_unresolved(sources, change):
    doc = sources.document
    if change == "team":
        doc["name"] = "Los Angeles Chargers"
    elif change == "position":
        doc["member"]["roleName"] = "TE"
    elif change == "name":
        doc["member"]["member"]["name"] = "Other Quarterback"
    elif change == "birthday":
        doc["member"]["member"]["birthDate"] = "2002-03-20"
    elif change == "missing":
        del doc["member"]["member"]["birthDate"]
    elif change == "duplicate":
        doc = [doc, copy.deepcopy(doc)]
    sources.pages[PROFILE_URL] = profile_html(doc)
    assert verify(sources) is None


def test_profile_badge_and_debut_year_do_not_override_current_roster(sources):
    sources.document["member"]["startDate"] = "2018"
    sources.reference.loc[0, "status"] = "ACT"
    sources.pages[ROSTER_URL] = roster_html(status="CUT")
    sources.pages[PROFILE_URL] = "<h3>active</h3>" + profile_html(sources.document)
    assert verify(sources)["status"] == "CUT"


def test_jsonld_graph_can_contain_profile_and_unrelated_metadata(sources):
    sources.pages[PROFILE_URL] = profile_html(
        {"@graph": [{"@type": "WebPage", "name": "Info"}, sources.document]}
    )
    assert verify(sources)["status"] == "DEV"


def test_missing_role_name_uses_verified_stoll_profile_header(sources):
    roster_url = "https://www.nfl.com/teams/san-francisco-49ers/roster"
    profile_url = "https://www.nfl.com/players/jack-stoll/"
    sources.reference.loc[
        0, ["team", "position", "full_name", "birth_date", "player_id", "espn_id"]
    ] = ["SF", "TE", "Jack Stoll", "1998-01-28", "00-0036741", "4034862"]
    sources.espn.update(
        espn_id="4034862",
        espn_name="Jack Stoll",
        position="TE",
        recent_team="SF",
        roster_birth_date="1998-01-28T08:00Z",
    )
    sources.pages[roster_url] = roster_html(
        name="Jack Stoll", position="TE", link="/players/jack-stoll/"
    ).replace("Chicago Bears", "San Francisco 49ers")
    sources.document["name"] = "San Francisco 49ers"
    sources.document["member"]["startDate"] = "2021"
    del sources.document["member"]["roleName"]
    sources.document["member"]["member"] = {
        "@type": "Person",
        "name": "Jack Stoll",
        "birthDate": "1998-01-28",
    }
    sources.pages[profile_url] = profile_html(sources.document) + profile_header("Jack Stoll", "TE")
    result = official.OfficialRosterVerifier(2026, 6).verify_inactive_identity(
        "SF", "TE", "Jack Stoll", sources.reference, espn_player=sources.espn
    )
    assert result["player_id"] == "00-0036741"
    assert result["status"] == "DEV"
    assert result["profile_url"] == profile_url


@pytest.mark.parametrize(
    "header",
    [
        "",
        '<h1 class="nfl-c-player-header__title">Miller Moss</h1>',
        '<span class="nfl-c-player-header__position">QB</span>',
        profile_header() + profile_header(),
        profile_header() + '<h1 class="nfl-c-player-header__title">Miller Moss</h1>',
        profile_header() + '<span class="nfl-c-player-header__position">QB</span>',
        profile_header(name="Other Quarterback"),
        profile_header(position="TE"),
        profile_header().replace("nfl-c-player-header__title", "page-title"),
        profile_header().replace("nfl-c-player-header__position", "position"),
        profile_header() + '<h1 class="nfl-c-player-header__title">Miller Moss',
        profile_header() + '<span class="nfl-c-player-header__position">QB',
    ],
)
def test_missing_role_name_requires_unique_matching_complete_official_headers(sources, header):
    del sources.document["member"]["roleName"]
    sources.pages[PROFILE_URL] = profile_html(sources.document) + header
    assert verify(sources) is None


@pytest.mark.parametrize("role_name", [None, "", "TE"])
def test_present_null_empty_or_conflicting_role_name_cannot_use_matching_header(sources, role_name):
    sources.document["member"]["roleName"] = role_name
    sources.pages[PROFILE_URL] = profile_html(sources.document) + profile_header()
    assert verify(sources) is None


@pytest.mark.parametrize("field", ["team", "name", "birthday"])
def test_missing_role_header_fallback_preserves_other_jsonld_identity_checks(sources, field):
    del sources.document["member"]["roleName"]
    if field == "team":
        sources.document["name"] = "San Francisco 49ers"
    elif field == "name":
        sources.document["member"]["member"]["name"] = "Other Quarterback"
    else:
        sources.document["member"]["member"]["birthDate"] = "2002-03-20"
    sources.pages[PROFILE_URL] = profile_html(sources.document) + profile_header()
    assert verify(sources) is None


@pytest.mark.parametrize("unclosed", [False, True])
def test_valid_profile_cannot_hide_malformed_competing_jsonld(sources, unclosed):
    malformed = '<script type="application/ld+json">{"@type":"SportsTeam",'
    if not unclosed:
        malformed += "</script>"
    sources.pages[PROFILE_URL] += malformed
    assert verify(sources) is None


@pytest.mark.parametrize("url", [ROSTER_URL, PROFILE_URL])
def test_source_failure_remains_unresolved_and_is_cached_only_for_this_build(sources, url):
    good = sources.pages[url]
    sources.pages[url] = OSError("upstream unavailable")
    verifier = official.OfficialRosterVerifier(2026, 6)
    assert verify(sources, verifier=verifier) is None
    sources.pages[url] = good
    assert verify(sources, verifier=verifier) is None
    assert sources.calls.count(url) == 1
    assert verifier.errors
    assert verify(sources)["status"] == "DEV"


def test_successful_pages_are_reused_without_bypassing_fresh_identity_checks(sources):
    verifier = official.OfficialRosterVerifier(2026, 6)
    first = verify(sources, verifier=verifier)
    second = verify(sources, verifier=verifier)
    assert first == second
    assert sources.calls == [ROSTER_URL, PROFILE_URL]
    sources.reference.loc[0, "birth_date"] = "2002-03-20"
    assert verify(sources, verifier=verifier) is None
    assert sources.calls == [ROSTER_URL, PROFILE_URL]


def test_directory_failure_and_ambiguous_current_name_leave_gap_unresolved(sources, monkeypatch):
    monkeypatch.setattr(official.nfl_source, "teams", lambda: pd.DataFrame())
    assert verify(sources) is None
    monkeypatch.setattr(
        official.nfl_source,
        "teams",
        lambda: pd.DataFrame(
            {"team_abbr": ["CHI", "CHI"], "team_name": ["Chicago Bears", "Other Bears"]}
        ),
    )
    assert verify(sources) is None
    assert not sources.calls


def test_historical_directory_entry_cannot_replace_current_chargers_name(sources):
    sources.reference.loc[0, ["team", "position", "full_name", "birth_date", "player_id"]] = [
        "LAC",
        "TE",
        "Patrick Herbert",
        "2000-10-18",
        "00-0040331",
    ]
    roster_url = "https://www.nfl.com/teams/los-angeles-chargers/roster"
    profile_url = "https://www.nfl.com/players/patrick-herbert/"
    sources.pages[roster_url] = roster_html(
        name="Patrick Herbert", position="TE", link="/players/patrick-herbert/"
    ).replace("Chicago Bears", "Los Angeles Chargers")
    sources.document["name"] = "Los Angeles Chargers"
    sources.document["member"]["startDate"] = "2025"
    sources.document["member"]["roleName"] = "TE"
    sources.document["member"]["member"] = {
        "@type": "Person",
        "name": "Patrick Herbert",
        "birthDate": "2000-10-18",
    }
    sources.pages[profile_url] = profile_html(sources.document)
    result = official.OfficialRosterVerifier(2026, 6).verify_inactive_identity(
        "LAC", "TE", "Patrick Herbert", sources.reference
    )
    assert result["player_id"] == "00-0040331"
    assert sources.calls == [roster_url, profile_url]


def test_input_reference_is_not_mutated(sources):
    before = sources.reference.copy(deep=True)
    verify(sources)
    pd.testing.assert_frame_equal(sources.reference, before)


def test_explicit_weekly_espn_id_allows_espn_dob_typo_when_nfl_sources_agree(sources):
    sources.reference.loc[
        0, ["team", "position", "full_name", "birth_date", "player_id", "espn_id"]
    ] = [
        "SF",
        "WR",
        "KhaDarel Hodge",
        "1994-01-03",
        "00-0034854",
        "3047876",
    ]
    sources.espn = {
        "espn_id": "3047876",
        "espn_name": "KhaDarel Hodge",
        "position": "WR",
        "recent_team": "SF",
        "roster_birth_date": "1995-01-03T08:00Z",
    }
    roster_url = "https://www.nfl.com/teams/san-francisco-49ers/roster"
    profile_url = "https://www.nfl.com/players/khadarel-hodge/"
    sources.pages[roster_url] = roster_html(
        name="KhaDarel Hodge", position="WR", status="DEV", link="/players/khadarel-hodge/"
    ).replace("Chicago Bears", "San Francisco 49ers")
    sources.document["name"] = "San Francisco 49ers"
    sources.document["member"]["roleName"] = "WR"
    sources.document["member"]["member"] = {
        "@type": "Person",
        "name": "KhaDarel Hodge",
        "birthDate": "1994-01-03",
    }
    sources.pages[profile_url] = profile_html(sources.document)
    result = official.OfficialRosterVerifier(2026, 6).verify_inactive_identity(
        "SF", "WR", "KhaDarel Hodge", sources.reference, espn_player=sources.espn
    )
    assert result["player_id"] == "00-0034854"
    assert result["status"] == "DEV"
    # Profile JSON-LD birthday must still agree with weekly reference.
    sources.document["member"]["member"]["birthDate"] = "1995-01-03"
    sources.pages[profile_url] = profile_html(sources.document)
    assert (
        official.OfficialRosterVerifier(2026, 6).verify_inactive_identity(
            "SF", "WR", "KhaDarel Hodge", sources.reference, espn_player=sources.espn
        )
        is None
    )


def test_verify_report_identity_accepts_official_active_status(sources):
    sources.reference.loc[0, "status"] = "ACT"
    sources.pages[ROSTER_URL] = roster_html(status="ACT")
    verifier = official.OfficialRosterVerifier(2026, 6)
    assert verifier.verify_inactive_identity("CHI", "QB", "Miller Moss", sources.reference) is None
    result = verifier.verify_report_identity("CHI", "QB", "Miller Moss", sources.reference)
    assert result["player_id"] == "00-0041172"
    assert result["status"] == "ACT"
    assert result["value_kind"] == "official_roster_report_identity"
