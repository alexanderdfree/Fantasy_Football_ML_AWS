"""Official NFL.com 90-minute gameday inactives for upcoming-week projections.

Training uses weekly ``INA`` statuses to exclude nonparticipants and size
teammate role-inheritance vacancies. ESPN's injury endpoint only reports
Out/IR/Doubtful injury designations, missing healthy scratches and game-time
decisions ruled inactive 90 minutes before kickoff.

This module discovers dated NFL.com ``Week {week}`` inactives articles from
``https://www.nfl.com/inactives/``, validates official host, week headline and
publication timestamp bounds, and joins listed skill/kicker players through
the current-week GSIS identity lookup. Outside the gameday kickoff window it
performs no network requests; any network or schema failure degrades cleanly
without blocking publication.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import pandas as pd

from src.data import nfl_source
from src.data.identity import schedule_team_code_normalization
from src.data.roster_identity import current_rosters, name_key, practice_alias_lookup
from src.data.source_result import SourceResult, SourceStatus

INACTIVES_INDEX_URL = "https://www.nfl.com/inactives/"
INACTIVE_COLUMNS = ["player_id", "position", "team", "season", "week", "status"]
MODELED_POSITIONS = frozenset({"QB", "RB", "WR", "TE", "K"})
_POS_NORMALIZATION = {"PK": "K", "HB": "RB", "FB": "RB"}
# Only actual position labels establish coverage. Official lists can consist
# entirely of unmodeled players, including linemen or special teams.
_LIST_POSITIONS = (
    MODELED_POSITIONS
    | {"C", "G", "LG", "RG", "T", "LT", "RT", "OG", "OT", "OL", "IOL"}
    | {"DL", "DT", "NT", "DE", "EDGE", "LB", "ILB", "OLB", "MLB"}
    | {"DB", "CB", "S", "SS", "FS", "SAF", "P", "LS", "KR", "PR"}
)
_PRE_KICKOFF_WINDOW = pd.Timedelta(hours=6)
_POST_KICKOFF_WINDOW = pd.Timedelta(hours=-12)


@dataclass
class InactivesReport:
    inactive_ids: set[str]
    rows: pd.DataFrame
    metadata: dict


class _IndexParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self.hrefs.append(href)


class _ArticleParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.documents: list = []
        self.invalid_jsonld = False
        self._script: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "script" and dict(attrs).get("type") == "application/ld+json":
            self._script = []

    def handle_data(self, data):
        if self._script is not None:
            self._script.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self._script is not None:
            try:
                self.documents.append(json.loads("".join(self._script)))
            except ValueError:
                self.invalid_jsonld = True
            self._script = None


def _news_articles(value):
    if isinstance(value, list):
        for item in value:
            yield from _news_articles(item)
    elif isinstance(value, dict):
        kind = value.get("@type")
        kinds = kind if isinstance(kind, list) else [kind]
        if any(k in {"NewsArticle", "Article"} for k in kinds) and "articleBody" in value:
            yield value
        if "@graph" in value:
            yield from _news_articles(value["@graph"])


def _read_html(url: str) -> tuple[str, str]:
    with urllib.request.urlopen(url, timeout=20) as response:
        final = urlsplit(response.geturl())
        if final.scheme != "https" or final.netloc != "www.nfl.com":
            raise ValueError("Official inactives source redirected outside its official host")
        body = response.read().decode("utf-8")
    return body, hashlib.sha256(body.encode("utf-8")).hexdigest()


def discover_inactives_urls(index_html: str, week: int) -> list[str]:
    """Return sorted official NFL.com article URLs for ``week`` inactives."""
    parser = _IndexParser()
    parser.feed(index_html)
    pattern = re.compile(rf"/news/week-{int(week)}-[a-z0-9-]*inactives[a-z0-9-]*/?$", re.IGNORECASE)
    urls: set[str] = set()
    for href in parser.hrefs:
        resolved = urljoin(INACTIVES_INDEX_URL, href)
        parts = urlsplit(resolved)
        if (
            parts.scheme == "https"
            and parts.netloc == "www.nfl.com"
            and not parts.query
            and not parts.fragment
            and pattern.fullmatch(parts.path)
        ):
            urls.add(resolved)
    return sorted(urls)


def _team_nick_map(teams: pd.DataFrame) -> dict[str, str]:
    if teams is None or teams.empty or not {"team_abbr", "team_nick"}.issubset(teams):
        return {}
    norm = schedule_team_code_normalization()
    current = teams.loc[~teams["team_abbr"].isin(norm)]
    out: dict[str, str] = {}
    for nick, abbr in zip(current["team_nick"], current["team_abbr"], strict=False):
        if pd.isna(nick) or pd.isna(abbr):
            continue
        nick_key = str(nick).strip().upper()
        code = norm.get(str(abbr).strip(), str(abbr).strip())
        if nick_key and code:
            out[nick_key] = code
    return out


def parse_inactives_article(
    article_html: str,
    *,
    season: int,
    week: int,
    team_nicks: dict[str, str],
    retrieved_at: datetime,
    valid_date_window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> dict | None:
    """Validate and parse one NFL.com weekly inactives NewsArticle JSON-LD."""
    parser = _ArticleParser()
    parser.feed(article_html)
    if parser.invalid_jsonld or parser._script is not None:
        return None
    week_re = re.compile(rf"\bWeek\s+{int(week)}\b", re.IGNORECASE)
    inactives_re = re.compile(r"\binactives\b", re.IGNORECASE)
    matching = [
        doc
        for doc in _news_articles(parser.documents)
        if isinstance(doc.get("headline"), str)
        and isinstance(doc.get("articleBody"), str)
        and week_re.search(doc["headline"])
        and inactives_re.search(doc["headline"])
    ]
    if len(matching) != 1:
        return None
    article = matching[0]
    raw_published = article.get("datePublished")
    if not raw_published:
        return None
    published = pd.to_datetime(raw_published, errors="coerce")
    if pd.isna(published) or published.tzinfo is None:
        return None
    published_utc = published.tz_convert("UTC")
    retrieved_utc = pd.Timestamp(retrieved_at)
    if retrieved_utc.tzinfo is None:
        retrieved_utc = retrieved_utc.tz_localize("UTC")
    else:
        retrieved_utc = retrieved_utc.tz_convert("UTC")
    if published_utc > retrieved_utc + pd.Timedelta(minutes=5):
        return None
    if valid_date_window is not None:
        lo, hi = valid_date_window
        if not (lo <= published_utc <= hi):
            return None
    elif published_utc.year not in {int(season), int(season) + 1}:
        return None

    body = html_lib.unescape(article["articleBody"]).replace("\xa0", " ")
    current_team: str | None = None
    listed_teams: set[str] = set()
    records: list[dict] = []
    for raw_line in body.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        header_key = re.sub(r"\s+INACTIVES$", "", line.rstrip(":").strip().upper())
        if header_key in team_nicks:
            current_team = team_nicks[header_key]
            continue
        if current_team is None:
            continue
        cleaned = re.sub(r"\s*\([^)]*\)\s*$", "", line).strip()
        match = re.match(r"^([A-Z]{1,4})\s+(.+)$", cleaned)
        if not match:
            continue
        raw_pos, player_name = match.group(1), match.group(2).strip()
        norm_pos = _POS_NORMALIZATION.get(raw_pos, raw_pos)
        if norm_pos not in _LIST_POSITIONS or not player_name:
            continue
        listed_teams.add(current_team)
        if norm_pos not in MODELED_POSITIONS:
            continue
        records.append(
            {
                "team": current_team,
                "position": norm_pos,
                "raw_position": raw_pos,
                "name": player_name,
            }
        )
    return {
        "headline": article["headline"],
        "published_at": published_utc.isoformat(),
        "listed_teams": sorted(listed_teams),
        "records": records,
    }


def _empty_report(
    season: int,
    week: int,
    *,
    now: datetime,
    status: str,
    source_status: SourceStatus,
    value_kind: str,
    reason: str | None = None,
    errors: list[str] | None = None,
) -> InactivesReport:
    empty = pd.DataFrame(columns=INACTIVE_COLUMNS)
    err_list = list(errors or [])
    fetched_at = now.isoformat()
    metadata = {
        "provider": "NFL.com official gameday inactives",
        "url": INACTIVES_INDEX_URL,
        "status": status,
        "fetched_at": fetched_at,
        "articles": [],
        "covered_teams": [],
        "inactive_players": 0,
        "unmatched_names": [],
        "errors": err_list,
    }
    if reason is not None:
        metadata["reason"] = reason
    metadata["source_result"] = SourceResult.capture(
        empty,
        provider=metadata["provider"],
        status=source_status,
        retrieved_at=fetched_at,
        effective_period={"season": int(season), "week": int(week)},
        coverage={
            "articles": 0,
            "covered_teams": 0,
            "inactive_players": 0,
            "unmatched_names": 0,
        },
        errors=err_list,
        value_kind=value_kind,
    ).metadata()
    return InactivesReport(inactive_ids=set(), rows=empty, metadata=metadata)


def fetch_official_inactives(
    season: int,
    week: int,
    identity_roster: pd.DataFrame,
    *,
    scheduled_teams: set[str],
    rosters_df: pd.DataFrame | None = None,
    schedule_rows: pd.DataFrame | None = None,
    now: datetime | None = None,
) -> InactivesReport:
    """Fetch official NFL.com 90-minute gameday inactives for scheduled teams.

    Skips all network requests outside the gameday kickoff window (or when no
    kickoff timestamps are provided). Any network or schema error degrades to
    an empty result with explicit error metadata rather than failing the build.
    """
    live = now is None
    now = now or datetime.now(UTC)
    now_ts = pd.to_datetime(now, utc=True)

    if schedule_rows is None or schedule_rows.empty or "kickoff" not in schedule_rows.columns:
        return _empty_report(
            season,
            week,
            now=now,
            status="not_needed",
            source_status=SourceStatus.EMPTY,
            value_kind="before_inactive_window",
            reason="no_kickoff_window",
        )
    kickoffs = pd.to_datetime(schedule_rows["kickoff"], utc=True, errors="coerce")
    until_kickoff = kickoffs - now_ts
    if not until_kickoff.between(_POST_KICKOFF_WINDOW, _PRE_KICKOFF_WINDOW).any():
        return _empty_report(
            season,
            week,
            now=now,
            status="not_needed",
            source_status=SourceStatus.EMPTY,
            value_kind="before_inactive_window",
            reason="outside_kickoff_window",
        )
    valid_date_window = (
        kickoffs.min() - pd.Timedelta(days=7),
        kickoffs.max() + pd.Timedelta(days=2),
    )
    errors: list[str] = []
    articles_meta: list[dict] = []
    covered_teams: set[str] = set()
    inactive_ids: set[str] = set()
    matched_rows: list[dict] = []
    unmatched_names: list[str] = []

    try:
        team_nicks = _team_nick_map(nfl_source.teams())
        reference = current_rosters(rosters_df, season, week)
        lookup = practice_alias_lookup(identity_roster, reference, include_inactive=True)
        index_html, _ = _read_html(INACTIVES_INDEX_URL)
        urls = discover_inactives_urls(index_html, week)
        for url in urls:
            try:
                article_html, sha256 = _read_html(url)
                retrieved_at = datetime.now(UTC)
                parsed = parse_inactives_article(
                    article_html,
                    season=season,
                    week=week,
                    team_nicks=team_nicks,
                    # Live lists can be published while requests are in flight.
                    # Explicit observation times stay fixed for replay.
                    retrieved_at=retrieved_at if live else now_ts,
                    valid_date_window=valid_date_window,
                )
            except Exception as exc:  # noqa: BLE001 - optional gameday boundary
                errors.append(f"{url}: {exc!r}")
                continue
            if parsed is None:
                continue
            article_teams = sorted(scheduled_teams.intersection(parsed["listed_teams"]))
            if not article_teams:
                continue
            covered_teams.update(article_teams)
            articles_meta.append(
                {
                    "url": url,
                    "headline": parsed["headline"],
                    "published_at": parsed["published_at"],
                    "retrieved_at": retrieved_at.isoformat(),
                    "sha256": sha256,
                    "scheduled_teams": article_teams,
                }
            )
            for rec in parsed["records"]:
                if rec["team"] not in scheduled_teams:
                    continue
                key = (rec["team"], rec["position"], name_key(rec["name"]))
                matches = lookup.get(key, set())
                if len(matches) == 1:
                    pid = next(iter(matches))
                    if pid not in inactive_ids:
                        inactive_ids.add(pid)
                        matched_rows.append(
                            {
                                "player_id": pid,
                                "position": rec["position"],
                                "team": rec["team"],
                                "season": int(season),
                                "week": int(week),
                                "status": "INA",
                            }
                        )
                else:
                    unmatched_names.append(f"{rec['team']} {rec['position']} {rec['name']}")
    except Exception as exc:  # noqa: BLE001 - optional gameday boundary
        errors.append(f"{INACTIVES_INDEX_URL}: {exc!r}")
        return _empty_report(
            season,
            week,
            now=now,
            status="unavailable",
            source_status=SourceStatus.UNAVAILABLE,
            value_kind="official_gameday_inactives",
            errors=errors,
        )

    rows = (
        pd.DataFrame(matched_rows, columns=INACTIVE_COLUMNS)
        if matched_rows
        else pd.DataFrame(columns=INACTIVE_COLUMNS)
    )
    finished = datetime.now(UTC)
    fetched_at = finished.isoformat()
    # A slow fetch can cross a team's reporting deadline. Only require
    # coverage for games in their own window at the time of observation.
    observed = finished if live else now_ts
    due = (kickoffs - observed).between(_POST_KICKOFF_WINDOW, pd.Timedelta(minutes=90))
    expected_teams = {
        team
        for side in ("home_team", "away_team")
        if side in schedule_rows
        for team in schedule_rows.loc[due, side]
        if team in scheduled_teams
    }
    missing_teams = sorted(expected_teams - covered_teams)
    if articles_meta:
        incomplete = errors or unmatched_names or missing_teams
        status = "partial" if incomplete else "available"
        src_status = SourceStatus.PARTIAL if incomplete else SourceStatus.AVAILABLE
    elif errors:
        status = "unavailable"
        src_status = SourceStatus.UNAVAILABLE
    else:
        status = "not_posted"
        src_status = SourceStatus.EMPTY
    metadata = {
        "provider": "NFL.com official gameday inactives",
        "url": INACTIVES_INDEX_URL,
        "status": status,
        "fetched_at": fetched_at,
        "articles": articles_meta,
        "covered_teams": sorted(covered_teams),
        "missing_teams": missing_teams,
        "inactive_players": len(inactive_ids),
        "unmatched_names": sorted(set(unmatched_names)),
        "errors": errors,
    }
    metadata["source_result"] = SourceResult.capture(
        rows,
        provider=metadata["provider"],
        status=src_status,
        retrieved_at=fetched_at,
        effective_period={"season": int(season), "week": int(week)},
        coverage={
            "articles": len(articles_meta),
            "covered_teams": len(covered_teams),
            "missing_teams": len(missing_teams),
            "inactive_players": len(inactive_ids),
            "unmatched_names": len(metadata["unmatched_names"]),
        },
        errors=errors,
        value_kind="official_gameday_inactives",
    ).metadata()
    return InactivesReport(inactive_ids=inactive_ids, rows=rows, metadata=metadata)
