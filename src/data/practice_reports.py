"""Official current-week practice reports, joined to the live player roster.

Unlisted players are healthy only when their team's report was actually
published. Missing team reports remain unknown and are imputed to the fitted
training mean by serving, rather than advertised as full participation.
"""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html.parser import HTMLParser

import pandas as pd

from src.data import club_practice, nfl_source
from src.data.identity import schedule_team_code_normalization
from src.data.roster_identity import current_rosters, practice_alias_lookup
from src.data.roster_identity import name_key as _name
from src.data.source_result import SourceResult, SourceStatus
from src.features.practice_context import PRACTICE_STATUSES, normalize_descriptions, reason_features
from src.shared.evaluation_cohorts import regular_season_rows

_STATUS = PRACTICE_STATUSES
_HEADERS = ["Player", "Position", "Injuries", "Practice Status", "Game Status"]


class _PracticeParser(HTMLParser):
    """Read report tables and their team titles, without a DOM dependency."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.selected = set()
        self.option_path = None
        self.option_parts = []
        self.records = []
        self.covered = set()
        self.team = ""
        self.title_depth = 0
        self.title_parts = []
        self.in_table = False
        self.valid_table = False
        self.row = []
        self.cell = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "option" and "selected" in attrs:
            self.option_path = attrs.get("value", "")
            self.option_parts = []
        if tag == "div":
            if self.title_depth:
                self.title_depth += 1
            elif "nfl-t-stats__title" in attrs.get("class", "").split():
                self.title_depth = 1
                self.title_parts = []
        if tag == "table":
            self.in_table = True
            self.valid_table = False
        if self.in_table and tag == "tr":
            self.row = []
        if self.in_table and tag in ("td", "th"):
            self.cell = []

    def handle_data(self, data):
        if self.option_path is not None:
            self.option_parts.append(data)
        if self.title_depth:
            self.title_parts.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "option" and self.option_path is not None:
            # The year selector links to reg1 even on later-week pages. Only
            # the selected WEEK option proves which report we actually read.
            label = " ".join(" ".join(self.option_parts).split()).upper()
            if label.startswith("WEEK "):
                self.selected.add(self.option_path)
            self.option_path = None
        if tag == "div" and self.title_depth:
            self.title_depth -= 1
            if not self.title_depth:
                self.team = " ".join(" ".join(self.title_parts).split())
        if tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join(" ".join(self.cell).split()))
            self.cell = None
        if tag == "tr" and self.in_table:
            if self.row == _HEADERS and self.team:
                self.valid_table = True
                self.covered.add(self.team)
            elif self.valid_table and len(self.row) == 5:
                self.records.append(
                    {
                        "team_name": self.team,
                        "name": self.row[0],
                        "position": self.row[1],
                        "injuries": self.row[2],
                        "injury_descriptions": normalize_descriptions(self.row[2]),
                        "raw_practice_status": self.row[3],
                        "practice_status": _STATUS.get(self.row[3]),
                        "game_status": self.row[4],
                    }
                )
        if tag == "table":
            self.in_table = False


def parse_practice_report(html: str, season: int, week: int) -> _PracticeParser:
    parser = _PracticeParser()
    parser.feed(html)
    if f"/injuries/league/{season}/reg{week}" not in parser.selected:
        raise ValueError("NFL practice page returned a different season/week")
    if not parser.covered:
        raise ValueError("NFL practice page has no published report tables")
    return parser


def _fetch_official(season: int, week: int) -> _PracticeParser:
    url = f"https://www.nfl.com/injuries/league/{season}/reg{week}"
    with urllib.request.urlopen(url, timeout=25) as response:
        return parse_practice_report(response.read().decode("utf-8"), season, week)


@dataclass
class PracticeReport:
    values: dict[str, float]
    metadata: dict
    observations: list[dict] = field(default_factory=list)


def _reported_at(value) -> str | None:
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    return timestamp.isoformat() if pd.notna(timestamp) else None


def _club_absence(season, week, team, report, schedule_rows, teams):
    if schedule_rows is None or "team_name" not in teams:
        return None
    required = {"season", "week", "home_team", "away_team", "kickoff"}
    if not required.issubset(schedule_rows):
        return None
    games = schedule_rows.loc[
        schedule_rows["season"].eq(season)
        & schedule_rows["week"].eq(week)
        & (schedule_rows["home_team"].eq(team) | schedule_rows["away_team"].eq(team))
    ]
    if len(games) != 1:
        return None
    current_teams = teams.loc[~teams["team_abbr"].isin(schedule_team_code_normalization())]
    names = dict(
        zip(
            current_teams["team_abbr"],
            current_teams["team_name"],
            strict=True,
        )
    )
    return club_practice.verify_published_absence(
        season, week, team, games.iloc[0].to_dict(), names, report
    )


def fetch_practice_report(
    season: int,
    week: int,
    roster: pd.DataFrame,
    *,
    rosters_df: pd.DataFrame | None = None,
    identity_roster: pd.DataFrame | None = None,
    schedule_rows: pd.DataFrame | None = None,
    official_roster_verifier=None,
) -> PracticeReport:
    """Combine per-team coverage; current official tables override older feeds.

    ``roster`` defines the projected players whose participation is needed.
    ``identity_roster`` may retain validated players excluded as Out so their
    reports cannot make healthy teammates appear to have unresolved identities.
    """
    values = {}
    details = {}
    fallback_unknown = set()
    covered = set()
    errors = []
    roster_ids = set(roster["player_id"].astype(str))
    expected = set(roster["recent_team"])
    try:
        injuries = regular_season_rows(nfl_source.injuries([season]))
        injuries = injuries[injuries["season"].eq(season) & injuries["week"].eq(week)]
        for row in injuries.to_dict("records"):
            status = _STATUS.get(row.get("practice_status"))
            pid = row.get("gsis_id")
            if pd.notna(pid):
                pid = str(pid)
                if status is None:
                    fallback_unknown.add(pid)
                else:
                    values[pid] = min(status, values.get(pid, 2.0))
                detail = details.setdefault(
                    pid,
                    {"source": "nflverse", "coverage": "reported", "injury_descriptions": []},
                )
                detail["injury_descriptions"] = normalize_descriptions(
                    [
                        *detail["injury_descriptions"],
                        row.get("practice_primary_injury"),
                        row.get("practice_secondary_injury"),
                    ]
                )
                detail["reported_at"] = max(
                    filter(
                        None, [detail.get("reported_at"), _reported_at(row.get("date_modified"))]
                    ),
                    default=None,
                )
                game_status = row.get("report_status")
                detail["game_status"] = game_status if isinstance(game_status, str) else None
                if status is not None:
                    team = str(row["team"])
                    covered.add(schedule_team_code_normalization().get(team, team))
    except Exception as exc:  # real upstream boundary; preserve other source coverage
        errors.append(f"nflverse: {exc!r}")

    official_teams = set()
    unmatched = []
    published_absence_evidence = []
    inactive_report_identities = []
    try:
        official = _fetch_official(season, week)
        teams = nfl_source.teams()
        # The team directory also contains historical OAK/SD/STL entries with
        # the same nicknames. Canonicalize before last-value deduplication.
        names = dict(
            zip(
                teams["team_nick"],
                teams["team_abbr"].replace(schedule_team_code_normalization()),
                strict=True,
            )
        )
        official_teams = {names[name] for name in official.covered if name in names}
        identity = roster if identity_roster is None else identity_roster
        reference = current_rosters(rosters_df, season, week)
        identity_ids = set(identity["player_id"].astype(str))
        lookup = practice_alias_lookup(
            identity,
            reference,
            include_inactive=True,
        )
        reported = {}
        official_details = {}
        unknown = set()
        unresolved_groups = set()
        for row in official.records:
            key = (names.get(row["team_name"]), row["position"], _name(row["name"]))
            if key[0] not in expected:
                continue  # Completed games and bye teams are outside this slate.
            matches = lookup.get(key, set())
            if not matches and official_roster_verifier is not None:
                # A released player can remain on the practice report while
                # the weekly reference still says ACT. Corroborate that
                # inactive identity, without admitting him to projections or
                # overriding any validated identity in another context.
                try:
                    verify_fn = getattr(
                        official_roster_verifier,
                        "verify_report_identity",
                        official_roster_verifier.verify_inactive_identity,
                    )
                    evidence = verify_fn(key[0], key[1], row["name"], reference)
                    if evidence:
                        candidate = str(evidence["player_id"])
                        context = reference.loc[
                            reference["player_id"].eq(candidate)
                            & reference["team"].eq(key[0])
                            & reference["position"].eq(key[1])
                        ]
                        if candidate not in identity_ids and not context.empty:
                            matches = {candidate}
                            inactive_report_identities.append(evidence)
                except Exception as exc:  # optional official-source boundary
                    errors.append(f"Official inactive identity: {exc!r}")
            if len(matches) != 1:
                unknown.update(matches)
                unresolved_groups.add(key[:2])
                if row["position"] in {"QB", "RB", "WR", "TE"}:
                    unmatched.append(row["name"])
                continue
            pid = next(iter(matches))
            if pid not in roster_ids:
                continue  # A verified Out/reserve report is irrelevant to projected teammates.
            detail = official_details.setdefault(
                pid,
                {
                    "source": "NFL.com",
                    "coverage": "reported",
                    "reported_at": None,  # the summary table supplies no report time
                    "injury_descriptions": [],
                    "game_status": row["game_status"] or None,
                },
            )
            detail["injury_descriptions"] = normalize_descriptions(
                [*detail["injury_descriptions"], *row["injury_descriptions"]]
            )
            if row["practice_status"] is None:
                evidence = None
                if row.get("raw_practice_status") == "":
                    try:
                        evidence = _club_absence(season, week, key[0], row, schedule_rows, teams)
                    except Exception as exc:  # missing club evidence remains unknown
                        errors.append(f"Official club practice: {exc!r}")
                if evidence:
                    reported[pid] = evidence["value"]
                    detail.update(
                        source=evidence["provider"],
                        reported_at=evidence.get("published_at"),
                        coverage="published_absence",
                    )
                    published_absence_evidence.append({"player_id": pid, **evidence})
                else:
                    unknown.add(pid)  # unknown is never silently treated as full
            else:
                reported[pid] = row["practice_status"]
        for row in roster.to_dict("records"):
            pid = str(row["player_id"])
            if pid in unknown:
                values.pop(pid, None)
                details.pop(pid, None)
                if pid in official_details:
                    # A resolved player can have a known injury description
                    # even when the participation field is unrecognized.
                    details[pid] = official_details[pid]
            elif pid in reported:
                values[pid] = reported[pid]
                details[pid] = official_details[pid]
            elif (
                row["recent_team"] in official_teams
                and (row["recent_team"], row["position"]) not in unresolved_groups
            ):
                values[pid] = 2.0  # demonstrably absent from a published report
                details[pid] = {
                    "source": "NFL.com",
                    "coverage": "published_absence",
                    "reported_at": None,
                    "injury_descriptions": [],
                }
            # An unmatched name may be a roster alias (Andrew vs Drew). Keep
            # an ID-matched fallback, or unknown, until that group is resolved.
        covered.update(official_teams)
    except Exception as exc:
        errors.append(f"NFL.com: {exc!r}")

    # For nflverse-only teams, unlisted players may also be healthy. A team
    # with no report in either source gets no synthetic healthy values.
    for row in roster.to_dict("records"):
        if row["recent_team"] in covered - official_teams:
            pid = str(row["player_id"])
            if pid not in fallback_unknown:
                values.setdefault(pid, 2.0)
            details.setdefault(
                pid,
                {
                    "source": "nflverse",
                    "coverage": "published_absence",
                    "reported_at": None,
                    "injury_descriptions": [],
                },
            )
    values = {pid: value for pid, value in values.items() if pid in roster_ids}
    observed_at = datetime.now(UTC).isoformat()
    observations = [
        {
            "player_id": str(row["player_id"]),
            "season": int(season),
            "week": int(week),
            "team": row["recent_team"],
            "practice_status": values.get(str(row["player_id"])),
            "observed_at": observed_at,
            **details.get(
                str(row["player_id"]),
                {
                    "source": None,
                    "coverage": "unknown",
                    "reported_at": None,
                    "injury_descriptions": [],
                },
            ),
        }
        for row in roster.to_dict("records")
    ]
    metadata = {
        "provider": (
            "NFL.com official injury reports; official club practice reports; nflverse fallback"
            if published_absence_evidence
            else "NFL.com official injury reports; nflverse fallback"
        ),
        "url": f"https://www.nfl.com/injuries/league/{season}/reg{week}",
        "fetched_at": observed_at,
        "covered_teams": sorted(expected & covered),
        "missing_teams": sorted(expected - covered),
        "known_players": len(values),
        "unknown_players": len(roster_ids - set(values)),
        "unknown_reason_players": sum(
            int(
                reason_features(row["injury_descriptions"], coverage=row["coverage"])[
                    "practice_reason_unknown"
                ]
            )
            for row in observations
        ),
        "unmatched_report_names": sorted(set(unmatched)),
        "derived_published_absence_players": len(published_absence_evidence),
        "published_absence_evidence": published_absence_evidence,
        "inactive_report_identities": inactive_report_identities,
        "errors": errors,
    }
    state = (
        SourceStatus.EMPTY
        if not roster_ids
        else SourceStatus.UNAVAILABLE
        if not values
        else SourceStatus.PARTIAL
        if metadata["unknown_players"] or metadata["missing_teams"]
        else SourceStatus.AVAILABLE
    )
    metadata["source_result"] = SourceResult.capture(
        {
            "values": values,
            # Poll time changes freshness, not the feature-input fingerprint.
            "observations": [
                {key: value for key, value in row.items() if key != "observed_at"}
                for row in sorted(observations, key=lambda row: row["player_id"])
            ],
        },
        provider=metadata["provider"],
        status=state,
        retrieved_at=metadata["fetched_at"],
        effective_period={"season": season, "week": week},
        coverage={
            "known_players": len(values),
            "unknown_players": metadata["unknown_players"],
            "covered_teams": len(expected & covered),
            "missing_teams": len(expected - covered),
            "derived_published_absence_players": len(published_absence_evidence),
        },
        errors=errors,
        value_kind="reported_or_published_absence",
    ).metadata()
    return PracticeReport(values, metadata, observations)
