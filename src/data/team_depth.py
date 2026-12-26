"""Read the NFL clubs' unofficial depth charts for live projections only."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser

import pandas as pd

# Club directory links on NFL.com. Only contact known club sites using the
# standard NFL template. An unsupported page must leave the role unresolved.
_CLUBS = {
    "ARI": ("azcardinals", "Arizona Cardinals"),
    "ATL": ("atlantafalcons", "Atlanta Falcons"),
    "BAL": ("baltimoreravens", "Baltimore Ravens"),
    "BUF": ("buffalobills", "Buffalo Bills"),
    "CAR": ("panthers", "Carolina Panthers"),
    "CHI": ("chicagobears", "Chicago Bears"),
    "CIN": ("bengals", "Cincinnati Bengals"),
    "CLE": ("clevelandbrowns", "Cleveland Browns"),
    "DAL": ("dallascowboys", "Dallas Cowboys"),
    "DEN": ("denverbroncos", "Denver Broncos"),
    "DET": ("detroitlions", "Detroit Lions"),
    "GB": ("packers", "Green Bay Packers"),
    "HOU": ("houstontexans", "Houston Texans"),
    "IND": ("colts", "Indianapolis Colts"),
    "JAX": ("jaguars", "Jacksonville Jaguars"),
    "KC": ("chiefs", "Kansas City Chiefs"),
    "LA": ("therams", "Los Angeles Rams"),
    "LAC": ("chargers", "Los Angeles Chargers"),
    "LV": ("raiders", "Las Vegas Raiders"),
    "MIA": ("miamidolphins", "Miami Dolphins"),
    "MIN": ("vikings", "Minnesota Vikings"),
    "NE": ("patriots", "New England Patriots"),
    "NO": ("neworleanssaints", "New Orleans Saints"),
    "NYG": ("giants", "New York Giants"),
    "NYJ": ("newyorkjets", "New York Jets"),
    "PHI": ("philadelphiaeagles", "Philadelphia Eagles"),
    "PIT": ("steelers", "Pittsburgh Steelers"),
    "SEA": ("seahawks", "Seattle Seahawks"),
    "SF": ("49ers", "San Francisco 49ers"),
    "TB": ("buccaneers", "Tampa Bay Buccaneers"),
    "TEN": ("tennesseetitans", "Tennessee Titans"),
    "WAS": ("commanders", "Washington Commanders"),
}
_MAX_BYTES = 2_000_000
_POSITIONS = {"offense": {"QB", "RB", "WR", "TE"}, "special teams": {"K", "PK"}}
_HEADERS = ["position", "first", "second", "third", "fourth", "fifth", "sixth"]
_NON_CHART = {"a", "article", "aside", "nav", "script", "style", "template"}
_PERIOD_HEADING = re.compile(
    r"(?:(?:20\d\d|nfl|regular|season|week\s+\d{1,2}|offense|defense|special teams)[\s:|,./–—-]*)+",
    re.I,
)
_SECTION_NAME = re.compile(r"\b(?:offense|defense|special teams)\b", re.I)


@dataclass(frozen=True)
class TeamDepthChart:
    """One-based (column, name) pairs. Multiple WR slots can share a rank.

    Only an explicit season on the chart sets chart_season. An upcoming game
    embedded elsewhere on the page establishes retrieval context only.
    """

    source_url: str
    retrieved_at: str
    ranks: dict[str, list[tuple[int, str]]]
    evidence: str
    chart_season: int | None = None


class _DepthParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.heading = []
        self.canonical = []
        self.in_main = False
        self.non_chart = 0
        self.intro_tag = None
        self.intro = []
        self.table_intros = {}
        self.section = None
        self.tables = {}
        self.cell = None
        self.row = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonical.append(attrs.get("href", "").rstrip("/"))
        if tag == "main":
            self.in_main = True
        if not self.in_main:
            return
        # Date the chart from introductory text, including nested formatting.
        # Discard paragraphs containing scripts or linked headlines.
        if tag in _NON_CHART:
            self.non_chart += 1
            self.intro_tag = None
        elif (
            not self.non_chart
            and not self.section
            and tag in {"p", "h1", "h2", "h3", "h4", "h5", "h6"}
        ):
            self.intro_tag = tag
            self.intro_text = []
        elif tag not in {"span", "b", "strong", "i", "em", "br"}:
            self.intro_tag = None
        if self.non_chart and not self.section:
            return
        if tag == "table" and self.section:
            raise ValueError("nested club depth table")
        if tag == "table" and "d3-o-depthchart" in attrs.get("class", "").split():
            section = attrs.get("summary", "").lower()
            if section in _POSITIONS:
                if section in self.tables:
                    raise ValueError("ambiguous club depth table")
                self.table_intros[section] = self.intro
                self.intro = []
                self.section = section
                self.tables[section] = []
        if not self.section:
            return
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            if "colspan" in attrs or "rowspan" in attrs:
                raise ValueError("ambiguous club depth columns")
            self.cell = []
            self.links = []
        if tag == "a" and self.cell is not None:
            self.links.append(attrs.get("href", ""))

    def handle_data(self, data):
        if self.intro_tag:
            self.intro_text.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in _NON_CHART and self.non_chart:
            self.non_chart -= 1
        if tag == self.intro_tag:
            text = " ".join(" ".join(self.intro_text).split())
            # Clubs can put the period in its own heading next to the title.
            # A headline about that week's news does not date the chart.
            if "depth chart" in text.lower() or (tag != "p" and _PERIOD_HEADING.fullmatch(text)):
                self.intro.append(text)
            if tag == "h1" and not self.tables:
                self.heading.append(text)
            self.intro_tag = None
        if tag == "main":
            self.in_main = False
        if not self.section:
            return
        if tag in ("td", "th") and self.cell is not None:
            self.row.append((" ".join(" ".join(self.cell).split()), self.links))
            self.cell = None
        if tag == "tr":
            self.tables[self.section].append(self.row)
        if tag == "table":
            self.section = None

    def dated(self, season: int, week: int) -> bool:
        """A standalone period can contradict a chart, but cannot date one.

        Only a chart-wide statement before the first table or an explicit
        season on each section can establish the year for all returned ranks.
        """
        dated_sections = set()
        for section, intro in self.table_intros.items():
            for text in intro:
                years = set(re.findall(r"\b20\d\d\b", text))
                weeks = set(re.findall(r"\bweek\s+(\d+)\b", text, re.I))
                if years - {str(season)} or weeks - {str(week)}:
                    raise ValueError("conflicting club depth chart period")
                if not years or "depth chart" not in text.lower():
                    continue
                label = _SECTION_NAME.search(text)
                if not label and section == next(iter(self.table_intros)):
                    dated_sections.update(self.table_intros)
                elif not label or label[0].lower() == section:
                    dated_sections.add(section)
        return dated_sections == self.table_intros.keys()

    def ranks(self):
        ranks = {}
        for section, rows in self.tables.items():
            headers = [name.lower() for name, _ in rows[0]]
            if not 2 <= len(headers) <= len(_HEADERS) or headers != _HEADERS[: len(headers)]:
                raise ValueError("unexpected depth chart headers")
            for row in rows[1:]:
                pos = row[0][0].upper()
                if pos not in _POSITIONS[section]:
                    continue
                if len(row) != len(headers):
                    raise ValueError("misaligned depth columns")
                for rank, (name, links) in enumerate(row[1:], 1):
                    if not name and not links:
                        continue
                    if (
                        len(links) != 1
                        or not links[0].startswith("/team/players-roster/")
                        or not name
                    ):
                        raise ValueError("ambiguous club player")
                    ranks.setdefault("K" if pos == "PK" else pos, []).append((rank, name))
        return ranks


def _upcoming_game(
    html: str, team: str, season: int, week: int, now: datetime, schedule_rows: pd.DataFrame | None
) -> bool:
    # NFL club templates embed national and regional broadcast schedules. These
    # can confirm current page context even when the chart itself is undated.
    if schedule_rows is None:
        return False
    rows = schedule_rows.loc[
        schedule_rows["season"].eq(season)
        & schedule_rows["week"].eq(week)
        & schedule_rows["game_type"].eq("REG")
        & (schedule_rows["home_team"].eq(team) | schedule_rows["away_team"].eq(team))
    ]
    if len(rows) != 1:
        return False
    game_row = rows.iloc[0]
    away, home = game_row["away_team"], game_row["home_team"]
    if away == home or away not in _CLUBS or home not in _CLUBS:
        return False
    title = f"{_CLUBS[away][1]} at {_CLUBS[home][1]}"
    kickoff = datetime.fromisoformat(str(game_row["kickoff"]))
    if kickoff.tzinfo is None or not now < kickoff <= now + timedelta(days=8):
        return False
    for match in re.finditer(r"\bvar\s+(?:regional|national)Games\s*=\s*", html):
        games, _ = json.JSONDecoder().raw_decode(html, match.end())
        for game in games:
            if (
                game.get("Title") == title
                and str(game.get("NflSeason")) == str(season)
                and str(game.get("Week")) == str(week)
                and datetime.fromisoformat(game["StartTime"]) == kickoff
            ):
                return True
    return False


def fetch_team_depth(
    team: str, *, season: int, week: int, schedule_rows: pd.DataFrame | None = None
) -> TeamDepthChart | None:
    """Load a club chart for a live, eligible roster. Fail closed on any source drift."""
    if team not in _CLUBS:
        return None
    domain, club = _CLUBS[team]
    url = f"https://www.{domain}.com/team/depth-chart"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            if response.url.rstrip("/") != url:
                return None
            body = response.read(_MAX_BYTES + 1)
        if len(body) > _MAX_BYTES:
            return None
        now = datetime.now(UTC)
        html = body.decode("utf-8")
        parser = _DepthParser()
        parser.feed(html)
        parser.close()
        heading = " ".join(" ".join(parser.heading).split()).lower()
        if parser.canonical != [url] or club.lower() not in heading or "depth chart" not in heading:
            return None
        ranks = parser.ranks()
        if parser.section or not ranks:
            return None
        dated = parser.dated(season, week)
        if dated:
            evidence = f"{season} depth chart"
        elif _upcoming_game(html, team, season, week, now, schedule_rows):
            evidence = f"Undated chart on a page listing {club} in {season} Week {week}"
        else:
            return None
        return TeamDepthChart(url, now.isoformat(), ranks, evidence, season if dated else None)
    except Exception as exc:  # Network and schema failures preserve the original coverage gap.
        print(f"[team_depth] {team} chart unavailable: {exc!r}")
        return None
