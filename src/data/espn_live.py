"""Live NFL data from ESPN's public (unofficial) API, for the upcoming-week
predictions homepage.

Historical stats stay on nflverse (stable, 10+ years, cached in ``data/raw``);
only the **forward-looking** inputs — schedule, Vegas lines, injuries, active
rosters — come from here, so they're fresh and not gated on nflverse's release
cadence (its schedules carry only the *closing* line post-hoc, and roster /
injury feeds lag).

ESPN's endpoints are undocumented and can change without notice, so:
  * every network call goes through ``_get_json`` (timeout + a few retries);
  * parsing is isolated in pure ``_parse_*`` functions that are fixture-tested,
    so a schema drift fails *this* module with a clear error instead of
    silently zero-filling a feature;
  * injury publication requires one validated league-wide report. Optional
    feeds can degrade independently. The scoreboard scan in
    :func:`next_unplayed_week` raises :class:`EspnUnreachableError`
    when ESPN can't be reached at all: the CI artifact builder must
    distinguish a *verified* offseason (ESPN answered: nothing scheduled)
    from an outage — in 2026-08 a scoreboard 403 block read as "offseason",
    the builder exited green without uploading, and serving froze on a
    20-day-old artifact.

Player identity is bridged ESPN ``athlete.id`` -> ``espn_id`` -> ``gsis_id``
(our ``player_id``) via the stable nflverse crosswalk
(:func:`src.data.nfl_source.player_ids`).
"""

from __future__ import annotations

import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from src.data import nfl_source, roster_identity

_ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
# Depth charts live on the separate "core" host (the site API doesn't expose
# them); fetched through the same _get_json timeout/retry treatment.
_CORE_BASE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
# ESPN's fantasy API (weekly point projections) lives on a third host; the
# public "leaguedefaults/3" league is ESPN's stock PPR league, whose
# kona_player_info view carries every player's weekly projection.
_FANTASY_BASE = "https://lm-api-reads.fantasy.espn.com/apis/v3/games/ffl"
_TIMEOUT_S = 15
_RETRIES = 3
_RETRY_BACKOFF_S = 1.5
_MAX_REG_WEEK = 18
# Abort the next_unplayed_week scan after this many consecutive failed
# scoreboard probes (each probe already carries _get_json's own _RETRIES): a
# hard outage/WAF block fails every week identically, so grinding through all
# 2x18 weekly probes only wastes ~3 min of CI and hammers a blocking host.
_CONSECUTIVE_FAILURE_ABORT = 3


class EspnUnreachableError(RuntimeError):
    """ESPN could not be reached at all (distinct from a verified empty slate).

    Raised by :func:`next_unplayed_week` when scoreboard probes error and no
    scheduled week was found — callers must NOT treat that as "offseason".
    """


SKILL_POSITIONS = ("QB", "RB", "WR", "TE")
_SKILL_POSITION_SET = set(SKILL_POSITIONS)

# ESPN team abbreviation -> nflverse code. Verified against our data's
# ``recent_team`` set: only the Rams (LAR->LA) and Washington (WSH->WAS) differ;
# the other 30 abbreviations match exactly.
_ESPN_TEAM_CODE_MAP = {"LAR": "LA", "WSH": "WAS"}

# ESPN roster groups whose players are NOT active for the upcoming game.
_INACTIVE_ROSTER_GROUPS = {"injuredReserveOrOut", "suspended", "practiceSquad"}

# (role-inheritance vacancy, numeric game status). Questionable players
# remain eligible. Suspensions create a vacancy without a medical status.
_INJURY_STATUS = {
    "out": ("Out", 0.0),
    "injured reserve": ("Out", 0.0),
    "ir": ("Out", 0.0),
    "suspension": ("Out", None),
    "doubtful": ("Doubtful", 0.1),
    "questionable": (None, 0.5),
    "active": (None, None),
}

# nflverse depth_chart_rank is capped at 3 (the training distribution is
# {-1, 1, 2, 3} for every skill position), so ESPN's per-slot depth ORDER is
# clamped to [1, 3] to stay on the scale the models trained on.
_MAX_DEPTH_RANK = 3
# ESPN depthchart position keys -> our skill position. Some teams split WR into
# lwr/rwr/swr slots; their starters each retain depth 1 within the WR position.
_DEPTHCHART_POS_KEYS = {"qb": "QB", "rb": "RB", "hb": "RB", "wr": "WR", "te": "TE"}

# Module-cached espn_id -> gsis_id crosswalk (built once; nflverse is stable).
_espn_to_gsis: dict[str, str] | None = None
_espn_to_crosswalk_alias: dict[str, tuple[str, str | None]] | None = None
_crosswalk_lock = threading.Lock()


# --------------------------------------------------------------------------
# Mapping helpers
# --------------------------------------------------------------------------
def espn_to_nflverse_team(abbr: str | None) -> str | None:
    """Map an ESPN team abbreviation to our nflverse ``recent_team`` code."""
    if abbr is None:
        return None
    return _ESPN_TEAM_CODE_MAP.get(abbr, abbr)


def _norm_espn_id(value) -> str | None:
    """Normalize an ESPN athlete id to a bare string of digits.

    ESPN serves ids as strings (``"4678006"``); the nflverse crosswalk stores
    ``espn_id`` as a float/int/str depending on season. Coerce both to a plain
    integer-string so the lookup keys line up (``4678006.0`` -> ``"4678006"``).
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s or s.lower() in ("nan", "none", "<na>"):
        return None
    if s.endswith(".0"):
        s = s[:-2]
    return s or None


def _extract_espn_id(athlete: dict) -> str | None:
    """Pull the ESPN athlete id from a headshot/link href.

    The injuries endpoint's ``athlete`` object omits a bare ``id`` field, but the
    id appears in the headshot URL (``.../full/2578570.png``) and the player link
    (``.../id/2578570/...``).
    """
    href = (athlete.get("headshot") or {}).get("href") or ""
    m = re.search(r"/(\d+)\.png", href)
    if m:
        return m.group(1)
    for link in athlete.get("links") or []:
        m = re.search(r"/id/(\d+)", link.get("href") or "")
        if m:
            return m.group(1)
    return None


def espn_crosswalk_aliases() -> dict[str, tuple[str, str | None]]:
    """Return cached ``{espn_id: (canonical_name, birthdate)}`` aliases from ff_playerids."""
    return _espn_to_crosswalk_alias or {}


def player_id_maps(ids: pd.DataFrame) -> tuple[dict[str, str], dict[str, tuple[str, str | None]]]:
    """Resolve one captured crosswalk without reading or mutating the process cache."""
    mapping: dict[str, str] = {}
    aliases: dict[str, tuple[str, str | None]] = {}
    espn_col = ids.get("espn_id", [])
    gsis_col = ids.get("gsis_id", [])
    name_col = ids.get("name", [])
    dob_col = ids.get("birthdate", [])
    for espn_id, gsis_id in zip(espn_col, gsis_col, strict=False):
        key = _norm_espn_id(espn_id)
        gsis = None if gsis_id is None else str(gsis_id).strip()
        if key and gsis and gsis.lower() not in ("nan", "none", "<na>"):
            mapping[key] = gsis
    if len(name_col):
        dob_iter = dob_col if len(dob_col) == len(espn_col) else [None] * len(espn_col)
        for espn_id, raw_name, raw_dob in zip(espn_col, name_col, dob_iter, strict=False):
            key = _norm_espn_id(espn_id)
            name_str = None if raw_name is None else str(raw_name).strip()
            if not key or not name_str or name_str.lower() in ("nan", "none", "<na>"):
                continue
            dob_val = roster_identity._birth_date(raw_dob)
            aliases[key] = (name_str, dob_val.isoformat() if dob_val is not None else None)
    return mapping, aliases


def espn_to_gsis_map() -> dict[str, str]:
    """Build (once) the ESPN-athlete-id -> nflverse ``player_id`` (gsis) map.

    Sourced from :func:`src.data.nfl_source.player_ids` (the ff_playerids
    crosswalk). Cached module-level — the crosswalk is stable, so a single
    build serves every poll. A failed fetch returns an empty mapping and
    leaves the next build free to retry.
    """
    global _espn_to_gsis, _espn_to_crosswalk_alias
    if _espn_to_gsis is not None:
        return _espn_to_gsis
    with _crosswalk_lock:
        if _espn_to_gsis is not None:
            return _espn_to_gsis
        try:
            mapping, aliases = player_id_maps(nfl_source.player_ids())
        except Exception as e:  # noqa: BLE001 - network/data boundary
            print(f"[espn_live] player-id crosswalk build failed: {e!r}")
            return {}
        if not mapping:
            _espn_to_crosswalk_alias = aliases
            return {}
        _espn_to_gsis = mapping
        _espn_to_crosswalk_alias = aliases
        return _espn_to_gsis


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------
def _get_json(url: str, headers: dict[str, str] | None = None) -> dict:
    """GET ``url`` and parse JSON, with timeout + retries. Raises on final fail.

    Deliberately sends NO custom ``User-Agent`` (urllib's honest default,
    ``Python-urllib/3.x``, goes out instead). ESPN's WAF started 403-ing both
    the old custom UA (``ff-predictor/1.0``) and spoofed-browser UAs from
    non-browser clients in 2026-08 — every scheduled CI build silently served
    a frozen artifact for 20 days — while honest tool UAs (``Python-urllib``,
    ``curl``, ``python-requests``) pass. Don't "improve" this back to a
    custom or browser UA. ``headers`` is for endpoint-specific extras (the
    fantasy API's ``X-Fantasy-Filter``) and must never smuggle a User-Agent in.
    """
    last_err: Exception | None = None
    for attempt in range(_RETRIES):
        try:
            req = urllib.request.Request(url, headers=headers or {})
            with urllib.request.urlopen(req, timeout=_TIMEOUT_S) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
            last_err = e
            if attempt < _RETRIES - 1:
                time.sleep(_RETRY_BACKOFF_S * (attempt + 1))
    raise RuntimeError(f"ESPN GET failed after {_RETRIES} tries: {url} ({last_err!r})")


def _scoreboard_url(season: int, week: int) -> str:
    return f"{_ESPN_BASE}/scoreboard?dates={season}&seasontype=2&week={week}"


# --------------------------------------------------------------------------
# Pure parsers (fixture-tested, no network)
# --------------------------------------------------------------------------
def _parse_scoreboard_games(payload: dict) -> list[dict]:
    """Normalize a scoreboard payload into per-game dicts.

    Team codes are mapped to nflverse space and ``spread_line`` is converted to
    nflverse convention (**positive = home favored**; ESPN's ``odds.spread`` is
    the opposite). ``home_score``/``away_score`` are left ``None`` for unplayed
    games.
    """
    season = (payload.get("season") or {}).get("year")
    week = (payload.get("week") or {}).get("number")
    games: list[dict] = []
    for ev in payload.get("events", []):
        comps = ev.get("competitions") or []
        if not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors") or []
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        status = ((comp.get("status") or {}).get("type") or {}).get("name", "")
        odds_list = comp.get("odds") or []
        odds = odds_list[0] if odds_list else {}
        espn_spread = odds.get("spread")
        total_line = odds.get("overUnder")
        venue = comp.get("venue") or {}
        games.append(
            {
                "game_id": ev.get("id"),
                "season": season,
                "week": week,
                "home_team": espn_to_nflverse_team(home["team"].get("abbreviation")),
                "away_team": espn_to_nflverse_team(away["team"].get("abbreviation")),
                "home_team_id": str(home["team"].get("id")) if home["team"].get("id") else None,
                "away_team_id": str(away["team"].get("id")) if away["team"].get("id") else None,
                "is_scheduled": status == "STATUS_SCHEDULED",
                "kickoff": comp.get("date") or ev.get("date"),
                "venue_name": venue.get("fullName"),
                "venue_indoor": venue.get("indoor"),
                "neutral_site": bool(comp.get("neutralSite")),
                "venue": venue,
                "forecast_temp": (ev.get("weather") or {}).get("temperature"),
                # ESPN spread is negative = home favored; flip to nflverse sign.
                "spread_line": (-espn_spread if espn_spread is not None else None),
                "total_line": total_line,
            }
        )
    return games


def _parse_roster_players(
    payload: dict, team_code: str, *, include_kickers: bool = False, include_ir: bool = False
) -> list[dict]:
    """Normalize a team-roster payload into active skill-player dicts.

    IR candidates can be retained for explicit reinstatement checks only.
    Always skips suspended players and practice squads. ``id`` is the ESPN
    athlete id (still a string); the gsis mapping is applied by the caller.
    Display-only metadata keeps a ``roster_`` prefix so it cannot overwrite
    training features, and retains the source season for safe rookie matching.
    """
    players: list[dict] = []
    for group in payload.get("athletes", []) or []:
        ir = group.get("position") == "injuredReserveOrOut"
        if group.get("position") in _INACTIVE_ROSTER_GROUPS and not (include_ir and ir):
            continue
        for item in group.get("items", []) or []:
            pos = (item.get("position") or {}).get("abbreviation")
            if include_kickers and pos == "PK":
                pos = "K"
            if pos not in _SKILL_POSITION_SET and not (include_kickers and pos == "K"):
                continue
            espn_id = _norm_espn_id(item.get("id"))
            if not espn_id:
                continue
            players.append(
                {
                    "espn_id": espn_id,
                    "espn_name": item.get("displayName"),
                    "position": pos,
                    "recent_team": team_code,
                    "roster_birth_date": item.get("dateOfBirth"),
                    "roster_debut_year": item.get("debutYear"),
                    "roster_experience_years": (item.get("experience") or {}).get("years"),
                    "roster_season": (payload.get("season") or {}).get("year"),
                    "ir_candidate": ir,
                }
            )
    return players


def _parse_injuries(payload: dict) -> list[dict]:
    """Normalize the league injuries payload into per-player status dicts.

    The athlete object carries ``position`` + ``team`` directly but omits a bare
    id, so it's pulled from the headshot/link href (:func:`_extract_espn_id`).
    """
    out: list[dict] = []
    for team_block in payload.get("injuries", []) or []:
        for item in team_block.get("injuries", []) or []:
            athlete = item.get("athlete") or {}
            team = athlete.get("team") or {}
            out.append(
                {
                    "espn_id": _extract_espn_id(athlete),
                    "espn_name": athlete.get("displayName"),
                    "position": (athlete.get("position") or {}).get("abbreviation"),
                    "team": espn_to_nflverse_team(team.get("abbreviation")),
                    "status": (item.get("status") or "").strip(),
                }
            )
    return out


def _norm_depth_pos(key: str | None) -> str | None:
    """Map an ESPN depthchart position key to our skill position (or ``None``).

    Handles the consolidated ``wr`` key and split ``lwr``/``rwr``/``swr`` slots
    (all -> WR), plus ``hb`` -> RB.
    """
    k = (key or "").lower()
    if k in _DEPTHCHART_POS_KEYS:
        return _DEPTHCHART_POS_KEYS[k]
    if k.endswith("wr"):
        return "WR"
    return None


def _parse_depthchart(payload: dict) -> list[dict]:
    """Normalize an ESPN core ``/depthcharts`` payload into ordered skill entries:
    ``[{espn_id, position, order}]`` where ``order`` is depth within a formation
    slot (1 = starter), matching the historical ESPN normalization.

    ESPN's raw per-athlete ``rank`` is grid-numbered (WRs come back 1, 4, 7, 10),
    so multi-slot positions are ranked separately by athlete ``slot``. Older
    payloads with split lwr/rwr/swr keys use each key as a slot. Assign depth
    before dropping missing identities so an unidentified starter cannot promote
    a backup. A player listed in multiple slots/formations keeps the best depth.
    The caller clamps to [1, 3] and maps ESPN identities to GSIS.
    """
    best: dict[tuple[str, str], float] = {}
    for group in payload.get("items", []) or []:
        positions: dict[str, dict[tuple[str, str], list[tuple[float, str | None]]]] = {}
        for key, pos_obj in (group.get("positions") or {}).items():
            pos = _norm_depth_pos(key)
            if pos is None:
                continue
            for a in pos_obj.get("athletes") or []:
                ref = (a.get("athlete") or {}).get("$ref") or ""
                m = re.search(r"/athletes/(\d+)", ref)
                rank = a.get("rank")
                slot = (
                    ("slot", str(a["slot"])) if a.get("slot") is not None else ("key", key.lower())
                )
                positions.setdefault(pos, {}).setdefault(slot, []).append(
                    (float(rank) if rank is not None else float("inf"), m.group(1) if m else None)
                )
        for pos, slots in positions.items():
            for slot, entries in slots.items():
                levels = {
                    rank: n
                    for n, rank in enumerate(sorted({r for r, _ in entries if math.isfinite(r)}), 1)
                }
                for rank, espn_id in entries:
                    if espn_id is None or not math.isfinite(rank):
                        continue
                    # The archived loader preserves raw ranks for a single
                    # explicit slot. Legacy payloads lacking slot metadata keep
                    # their existing within-key ordering (e.g. WR ranks 1,4,7).
                    order = levels[rank] if len(slots) > 1 or slot[0] == "key" else rank
                    identity = (pos, espn_id)
                    best[identity] = min(best.get(identity, order), order)
    return [
        {"espn_id": espn_id, "position": pos, "order": order}
        for (pos, espn_id), order in best.items()
    ]


# --------------------------------------------------------------------------
# Public fetchers
# --------------------------------------------------------------------------
def fetch_games(season: int, week: int, *, raise_on_error: bool = False) -> list[dict]:
    """Fetch + parse the scoreboard for one (season, week).

    Default: ``[]`` on failure (the legacy defensive contract). With
    ``raise_on_error=True`` a network/parse failure raises instead, so callers
    can distinguish "ESPN answered: no games" from "ESPN unreachable".
    """
    try:
        payload = _get_json(_scoreboard_url(season, week))
        if not isinstance(payload, dict) or not isinstance(payload.get("events"), list):
            raise ValueError("ESPN scoreboard has no valid events list")
        games = _parse_scoreboard_games(payload)
        if len(games) != len(payload["events"]):
            raise ValueError("ESPN scoreboard contains an incomplete game")
        for game, event in zip(games, payload["events"], strict=True):
            status = ((event["competitions"][0].get("status") or {}).get("type") or {}).get("name")
            if not isinstance(status, str) or not status:
                raise ValueError("ESPN scoreboard game has no status")
            if not all(
                game[key]
                for key in ("game_id", "home_team", "away_team", "home_team_id", "away_team_id")
            ):
                raise ValueError("ESPN scoreboard game has incomplete identity")
            if game["season"] != season or game["week"] != week:
                raise ValueError("ESPN scoreboard returned a different season/week")
        return games
    except Exception as e:  # noqa: BLE001 - network boundary
        if raise_on_error:
            raise
        print(f"[espn_live] fetch_games({season}, {week}) failed: {e!r}")
        return []


def next_unplayed_week(season: int, lookahead_seasons: int = 1) -> tuple[int, int] | None:
    """Auto-detect the next unplayed REG week.

    Returns ``(season, week)`` for the smallest week that still has a
    ``STATUS_SCHEDULED`` game, rolling into ``season + 1`` if the requested
    season is fully played, up to ``lookahead_seasons`` ahead. Returns ``None``
    only for a VERIFIED offseason: every scoreboard probe answered and none had
    a scheduled game (true offseason / schedule not yet posted).

    Raises :class:`EspnUnreachableError` when probes errored and no scheduled
    week was found — either early (``_CONSECUTIVE_FAILURE_ABORT`` consecutive
    failures = a hard outage/WAF block) or at scan end (any failures at all:
    an unverifiable week can't be ruled out, so "offseason" would be a guess).
    The 2026-08 incident this guards: a scoreboard 403 block made every probe
    return empty, the CI builder wrote "offseason" and exited green, and the
    served artifact silently froze for 20 days.
    """
    failures = 0
    consecutive = 0
    last_err: Exception | None = None
    for s in range(season, season + lookahead_seasons + 1):
        for w in range(1, _MAX_REG_WEEK + 1):
            try:
                games = fetch_games(s, w, raise_on_error=True)
            except Exception as e:  # noqa: BLE001 - network boundary
                failures += 1
                consecutive += 1
                last_err = e
                print(f"[espn_live] fetch_games({s}, {w}) failed: {e!r}")
                if consecutive >= _CONSECUTIVE_FAILURE_ABORT:
                    raise EspnUnreachableError(
                        f"aborting week scan at {s} W{w}: {consecutive} consecutive "
                        f"scoreboard failures (last: {e!r})"
                    ) from e
                continue
            consecutive = 0
            if games and any(g["is_scheduled"] for g in games):
                return (s, w)
    if failures:
        raise EspnUnreachableError(
            f"no scheduled week found and {failures} scoreboard probe(s) failed "
            f"(last: {last_err!r}); cannot distinguish offseason from an ESPN outage"
        ) from last_err
    return None


def fetch_slate(season: int, week: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``(team_rows, schedule_rows)`` for one upcoming (season, week).

    * ``team_rows``: one row per team with ``recent_team``, ``opponent_team``,
      ``is_home``, ``spread_line``, ``total_line`` (for the synthetic player
      skeleton join).
    * ``schedule_rows``: nflverse-schema game rows (``game_id``, ``season``,
      ``week``, ``game_type='REG'``, ``home_team``, ``away_team``,
      ``home_score``/``away_score``=NA, ``spread_line``, ``total_line``) for the
      schedules-parquet augmentation (so ``implied_team_total`` computes).

    Both empty on failure.
    """
    games = fetch_games(season, week)
    team_rows: list[dict] = []
    sched_rows: list[dict] = []
    for g in games:
        # Completed / in-progress games must not reappear as unplayed rows with
        # null actuals when a refresh runs partway through the week.
        if not g["is_scheduled"]:
            continue
        sched_rows.append(
            {
                "game_id": g["game_id"],
                "season": g["season"],
                "week": g["week"],
                "game_type": "REG",
                "home_team": g["home_team"],
                "away_team": g["away_team"],
                "home_score": pd.NA,
                "away_score": pd.NA,
                "spread_line": g["spread_line"],
                "total_line": g["total_line"],
                "kickoff": g.get("kickoff"),
                "venue_name": g.get("venue_name"),
                "venue_indoor": g.get("venue_indoor"),
                "neutral_site": g.get("neutral_site", False),
                "venue": g.get("venue", {}),
                "forecast_temp": g.get("forecast_temp"),
            }
        )
        for side, team, opp in (
            ("home", g["home_team"], g["away_team"]),
            ("away", g["away_team"], g["home_team"]),
        ):
            team_rows.append(
                {
                    "recent_team": team,
                    "opponent_team": opp,
                    "game_id": g["game_id"],
                    "kickoff": g.get("kickoff"),
                    "is_home": 1 if side == "home" else 0,
                    # spread_line is home-perspective from ESPN; negate for the
                    # away team so each row carries its own team's spread, matching
                    # the per-team convention in weather_features.py / dst/data.py.
                    # Odds can be off-board (spread_line=None from the parser) —
                    # keep None rather than TypeError-ing the whole slate (#1400).
                    "spread_line": g["spread_line"]
                    if side == "home" or g["spread_line"] is None
                    else -g["spread_line"],
                    "total_line": g["total_line"],
                    "team_id": g["home_team_id"] if side == "home" else g["away_team_id"],
                }
            )
    return pd.DataFrame(team_rows), pd.DataFrame(sched_rows)


def _fetch_teams(team_id_to_code: dict[str, str], fetch):
    """Overlap independent ESPN requests, preserving slate order for duplicate players."""
    with ThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(fetch, (team_id for team_id in team_id_to_code if team_id)))


def _resolve_roster_candidate(player, primary, alias, reference, weekly_ids, verifier):
    """Return the admitted ID, omission reason and any independent official evidence.

    A wholly unavailable weekly feed preserves the primary crosswalk fallback.
    A *missing player* in an otherwise published week is a different case.
    """
    ir = player["ir_candidate"]
    eid, team, position = player["espn_id"], player["recent_team"], player["position"]
    birthday = roster_identity._birth_date(player.get("roster_birth_date"))
    if alias and birthday and alias[1] == birthday.isoformat():
        player = {**player, "crosswalk_name": alias[0]}
    scoped = reference
    if ir and not primary and not weekly_ids.get(eid):
        return None, None, None
    if (primary or ir) and not reference.empty:
        scoped = reference.loc[
            reference["player_id"].isin({primary} if primary else weekly_ids[eid])
        ]
        if scoped.empty:
            if ir:
                return None, None, None  # no affirmative evidence for reinstatement
            exclusion = None
            if verifier and alias and not weekly_ids.get(eid):
                evidence = verifier.verify_unlisted_exclusion(player, primary, alias, reference)
                if (
                    evidence
                    and evidence.get("player_id") == primary
                    and evidence.get("status") in {"CUT", "RET"}
                ):
                    exclusion = evidence
            return None, "missing_weekly_identity", exclusion
        if not (scoped["team"].eq(team) & scoped["position"].eq(position)).fillna(False).all():
            return None, "conflicting_weekly_affiliation", None
        if "espn_id" in scoped:
            bound = set(scoped["espn_id"].map(_norm_espn_id)) - {None}
            if bound - {eid} or (primary and weekly_ids.get(eid, set()) - {primary}):
                return None, "conflicting_espn_identity", None
        statuses = set(scoped["status"].astype(str)) if "status" in scoped else {"UNKNOWN"}
        if ir and "ACT" not in statuses:
            return None, None, None
        if not ir and statuses == {"ACT"}:
            return primary, None, None
    elif primary and not ir:
        return primary, None, None

    pid, reason = roster_identity.resolve_player(player, scoped)
    if ir:
        # ESPN groups reserves together with players ruled out. Only an
        # independently verified return can enter the normal injury and
        # gameday filters. Never promote a suspended/practice-squad athlete.
        if not pid:
            return None, reason, None
        evidence = verifier.verify_activation(player, reference)
        if evidence and evidence["player_id"] == pid and evidence["status"] == "ACT":
            return pid, None, evidence
        return None, "activation_unconfirmed", None
    if pid:
        if weekly_ids.get(eid, set()) - {pid}:
            return None, "conflicting_espn_identity", None
        return pid, None, None
    if verifier and reason.startswith("eligibility_unconfirmed:"):
        exclusion = verifier.verify_inactive_identity(
            team,
            position,
            player["espn_name"],
            reference,
            espn_player=player,
        )
        if exclusion and (primary is None or exclusion.get("player_id") == primary):
            return None, reason, exclusion
    return None, reason, None


def fetch_active_rosters(
    team_id_to_code: dict[str, str],
    *,
    include_kickers: bool = False,
    season: int | None = None,
    week: int | None = None,
    rosters_df: pd.DataFrame | None = None,
    official_roster_verifier=None,
    payloads: dict[str, dict] | None = None,
    id_maps: tuple[dict[str, str], dict[str, tuple[str, str | None]]] | None = None,
) -> pd.DataFrame:
    """Fetch active skill-position rosters for the given teams.

    ``team_id_to_code`` maps each ESPN team id to its nflverse ``recent_team``
    code (built from the slate). Returns a DataFrame with ``player_id`` (gsis),
    ``position``, ``recent_team``. Missing crosswalk entries can use a verified
    current-week name/DOB match. A crosswalk establishes identity, not active
    eligibility: with an official verifier, a conflicting current-week inactive
    reference must also be resolved. Unresolved identities and eligibility are
    recorded in ``attrs['source_metadata']``, never silently treated as complete.
    """
    crosswalk, crosswalk_aliases = (
        id_maps if id_maps is not None else (espn_to_gsis_map(), espn_crosswalk_aliases())
    )
    reference = roster_identity.current_rosters(rosters_df, season, week)
    weekly_ids: dict[str, set[str]] = {}
    if "espn_id" in reference:
        for espn_id, pid in zip(reference["espn_id"], reference["player_id"], strict=True):
            if eid := _norm_espn_id(espn_id):
                weekly_ids.setdefault(eid, set()).add(pid)
    rows: list[dict] = []
    unresolved = []
    verified_exclusions = []
    verified_activations = []
    recovered = {}
    parsed = 0
    failed_teams = []

    def fetch_roster(team_id):
        team_code = team_id_to_code[team_id]
        try:
            payload = (
                payloads[team_id]
                if payloads is not None
                else _get_json(f"{_ESPN_BASE}/teams/{team_id}/roster")
            )
        except Exception as e:  # noqa: BLE001 - network boundary
            print(f"[espn_live] roster fetch failed for team {team_id}: {e!r}")
            return team_code, None
        if season is not None and (payload.get("season") or {}).get("year") != season:
            raise ValueError(f"ESPN roster for {team_code} did not confirm season {season}")
        return team_code, _parse_roster_players(
            payload,
            team_code=team_code,
            include_kickers=include_kickers,
            include_ir=official_roster_verifier is not None and not reference.empty,
        )

    # Only the HTTP requests and pure parsing run in parallel. Keep the shared
    # official verifier, identity reconciliation and coverage on the caller.
    for team_code, players in _fetch_teams(team_id_to_code, fetch_roster):
        if players is None:
            failed_teams.append(team_code)
            continue
        for p in players:
            primary = roster_identity.player_id(crosswalk.get(p["espn_id"]))
            gsis, reason, evidence = _resolve_roster_candidate(
                p,
                primary,
                crosswalk_aliases.get(p["espn_id"]),
                reference,
                weekly_ids,
                official_roster_verifier,
            )
            if not gsis and not reason:
                continue
            parsed += 1
            if not gsis:
                if evidence:
                    verified_exclusions.append(evidence)
                else:
                    unresolved.append(
                        {k: p[k] for k in ("espn_id", "espn_name", "position", "recent_team")}
                        | {"reason": reason}
                    )
                continue
            if evidence:
                verified_activations.append(evidence)
            if primary is None:
                recovered[p["espn_id"]] = gsis
            rows.append(
                {
                    "player_id": gsis,
                    "position": p["position"],
                    "recent_team": team_code,
                    "espn_name": p["espn_name"],
                    "espn_id": p["espn_id"],
                    "roster_birth_date": p["roster_birth_date"],
                    "roster_debut_year": p["roster_debut_year"],
                    "roster_experience_years": p["roster_experience_years"],
                    "roster_season": p["roster_season"],
                }
            )
    if unresolved:
        print(f"[espn_live] unresolved roster identities/eligibility: {len(unresolved)}")
    # A player can appear on two ESPN rosters mid-offseason churn; keep the last.
    result = pd.DataFrame(rows)
    if rows:
        result = result.drop_duplicates(subset="player_id", keep="last")
    # Share only with this build's consumers. Promoting these into the cached
    # primary crosswalk would skip eligibility checks on the next refresh.
    result.attrs["recovered_ids"] = recovered
    result.attrs["source_metadata"] = {
        "status": "partial" if unresolved or failed_teams else "available",
        "fetched_at": datetime.now(UTC).isoformat(),
        "parsed_players": parsed,
        "mapped_players": len(result),
        "recovered_players": len(recovered),
        "identity_reference_rows": len(reference),
        "unresolved_players": unresolved,
        "verified_exclusions": verified_exclusions,
        "verified_activations": verified_activations,
        "failed_teams": sorted(failed_teams),
    }
    return result


def fetch_depth_charts(season: int, team_id_to_code: dict[str, str]) -> dict:
    """Capture each current-season chart and its source document together."""

    def fetch_chart(team_id):
        try:
            payload = _get_json(f"{_CORE_BASE}/seasons/{season}/teams/{team_id}/depthcharts")
            entries = [e for e in _parse_depthchart(payload) if e["order"] >= 1]
            return team_id, (season, payload, entries)
        except Exception as e:  # noqa: BLE001 - network/data boundary
            print(f"[espn_live] depthchart fetch failed for team {team_id} ({season}): {e!r}")
            return team_id, (None, None, [])

    return dict(_fetch_teams(team_id_to_code, fetch_chart))


def capture_depth_charts(
    season: int,
    team_id_to_code: dict[str, str],
    *,
    week: int | None,
    roster: pd.DataFrame | None,
    rosters_df: pd.DataFrame | None,
    id_map: dict[str, str],
) -> tuple[dict, list[dict]]:
    """Capture role gaps from season-labelled club charts alongside ESPN.

    Some players have a different formation role on ESPN (e.g. FB for a TE).
    Never borrow that rank. A club chart supplies names only, so require a
    unique active weekly identity, both IDs, DOB and the same roster role.
    Preserve the original ESPN document and the club's uncapped source rank.
    """
    from src.data import team_depth

    charts = fetch_depth_charts(season, team_id_to_code)
    weekly = roster_identity.current_rosters(rosters_df, season, week)
    if (
        roster is None
        or week is None
        or weekly.empty
        or not {"espn_id", "full_name", "game_type"}.issubset(weekly)
        or not {"espn_id", "espn_name", "roster_season"}.issubset(roster)
    ):
        return charts, []
    weekly_ids = weekly["espn_id"].map(_norm_espn_id)
    # Known QB ranks restrict the top-available role to ranked quarterbacks.
    # Adding only a backup could displace an unranked starter, including
    # after injury exclusions. Preserve the ESPN/prior-role path for all QBs.
    active = roster.loc[
        roster["position"].isin(("RB", "WR", "TE")) & roster["roster_season"].eq(season)
    ].drop_duplicates(["recent_team", "position", "espn_name"], keep=False)
    evidence = []
    for tid, (year, _, entries) in charts.items():
        if year != season or not entries:
            continue
        team = team_id_to_code[tid]
        covered = {(e["position"], id_map.get(e["espn_id"])) for e in entries}
        chart = None
        for player in active.loc[active["recent_team"].eq(team)].to_dict("records"):
            pos, pid = player["position"], player["player_id"]
            eid, name = player["espn_id"], player["espn_name"]
            if (pos, pid) in covered or id_map.get(eid) != pid or not isinstance(name, str):
                continue
            # Reject a competing name, ID or weekly assignment, including
            # namesakes with different birthdays that the club can't distinguish.
            named = (
                weekly["team"].eq(team) & weekly["position"].eq(pos) & weekly["full_name"].eq(name)
            )
            related = named | weekly_ids.eq(eid) | weekly["player_id"].eq(pid)
            if (
                related.sum() != 1
                or not (named & weekly_ids.eq(eid) & weekly["game_type"].eq("REG")).any()
                or roster_identity.resolve_player(player, weekly)[0] != pid
            ):
                continue
            if chart is None:
                chart = team_depth.fetch_team_depth(team, season=season, week=week)
                if chart is None or chart.chart_season != season:
                    break
            ranks = [rank for rank, label in chart.ranks.get(pos, []) if label == name]
            # A supplementary club listing must never add a starter to
            # the archived weekly_depth_starters comparison cohort.
            if len(ranks) != 1 or ranks[0] <= 1:
                continue
            entries.append({"espn_id": eid, "position": pos, "order": ranks[0]})
            evidence.append(
                {
                    "team": team,
                    "position": pos,
                    "name": name,
                    "player_id": pid,
                    "espn_id": eid,
                    "rank": ranks[0],
                    "season": season,
                    "week": week,
                    "source_url": chart.source_url,
                    "retrieved_at": chart.retrieved_at,
                    "evidence": chart.evidence,
                }
            )
    return charts, evidence


def fetch_depth_chart_ranks(
    season: int,
    team_id_to_code: dict[str, str],
    *,
    id_map: dict[str, str] | None = None,
    observed: dict[tuple[str, str, str], float] | None = None,
    roster: pd.DataFrame | None = None,
    week: int | None = None,
    rosters_df: pd.DataFrame | None = None,
    metadata: dict | None = None,
) -> dict[str, float]:
    """``{player_id: depth_chart_rank}`` from live ESPN and corroborated club charts.

    For each team, GET the core ``/depthcharts`` endpoint, rank each formation
    slot by depth (1 = starter), clamp to nflverse's [1, 3] scale, and map
    espn_id -> gsis. A stale chart for a former team or season cannot establish
    current roles. Record current ranks for the full chart before
    eligibility filtering. Only projected skill players count toward coverage.
    """
    crosswalk = id_map if id_map is not None else espn_to_gsis_map()
    chart: dict[tuple[str, str, str], float] = {}
    charts, evidence = capture_depth_charts(
        season, team_id_to_code, week=week, roster=roster, rosters_df=rosters_df, id_map=crosswalk
    )
    for team_id, (year, _, entries) in charts.items():
        if year != season:
            continue
        for entry in entries:
            gsis = crosswalk.get(entry["espn_id"])
            if not gsis:
                continue
            key = (team_id_to_code[team_id], entry["position"], gsis)
            depth = float(min(entry["order"], _MAX_DEPTH_RANK))
            chart[key] = min(chart.get(key, depth), depth)
    if observed is not None:
        observed.update(chart)
    return depth_chart_ranks(
        season, team_id_to_code, chart, roster=roster, metadata=metadata, team_chart_ranks=evidence
    )


def depth_chart_ranks(
    season: int,
    team_id_to_code: dict[str, str],
    observed: dict[tuple[str, str, str], float],
    *,
    roster: pd.DataFrame | None = None,
    metadata: dict | None = None,
    team_chart_ranks: list[dict] | None = None,
) -> dict[str, float]:
    """Match current-season observations to projected players for live and pinned builds."""
    teams = set(team_id_to_code.values())
    expected = None
    if roster is not None:
        keys = ["recent_team", "position", "player_id"]
        projected = roster["recent_team"].isin(teams) & roster["position"].isin(SKILL_POSITIONS)
        expected = set(roster.loc[projected, keys].itertuples(index=False, name=None))
    current = {
        key: depth
        for key, depth in observed.items()
        if key[0] in teams
        and (expected is None or key in expected)
        and 1 <= depth <= _MAX_DEPTH_RANK
    }
    if metadata is not None:
        covered = {team for team, _, _ in current}
        missing = sorted(teams - covered)
        missing_players = len(expected - current.keys()) if expected is not None else 0
        metadata.setdefault("fetched_at", datetime.now(UTC).isoformat())
        metadata.update(
            provider="ESPN",
            season=season,
            status="unavailable"
            if not current
            else "partial"
            if missing or missing_players
            else "available",
            covered_teams=sorted(covered),
            missing_teams=missing,
            mapped_players=len(current),
            missing_players=missing_players,
        )
        used = [
            row
            for row in team_chart_ranks or []
            if (row["team"], row["position"], row["player_id"]) in current
        ]
        if used:
            metadata.update(provider="ESPN + team depth charts", team_chart_ranks=used)
    return {key[2]: value for key, value in current.items()}


# --------------------------------------------------------------------------
# Fantasy point projections (the "ESPN" expert column on the upcoming-week tab)
# --------------------------------------------------------------------------
# kona_player_info stat-entry discriminators: statSourceId 1 = projection
# (0 = actual); statSplitTypeId 1 = single-week split (0 = full season).
_STAT_SOURCE_PROJECTION = 1
_STAT_SPLIT_WEEKLY = 1
# ESPN stat id for projected receptions inside a stat entry's raw ``stats``
# dict. Verified empirically (2026-08-24): leaguedefaults/3 (PPR) appliedTotal
# minus leaguedefaults/1 (standard) appliedTotal equals this stat exactly for
# every sampled pass-catcher, and the two are equal for QBs — the formats
# differ only by the reception weight, same as src/config.py's SCORING_* dicts.
_STAT_ID_RECEPTIONS = "53"
# X-Fantasy-Filter player cap: comfortably above the ~485 players ESPN projects
# for a week and the ~775-player active skill roster set.
_FANTASY_FILTER_LIMIT = 1500


def _fantasy_projections_url(season: int, week: int) -> str:
    return (
        f"{_FANTASY_BASE}/seasons/{season}/segments/0/leaguedefaults/3"
        f"?view=kona_player_info&scoringPeriodId={week}"
    )


def _parse_fantasy_projections(payload: dict, season: int, week: int) -> list[dict]:
    """Select only weekly forecasts and score special teams from raw stats.

    Skill positions retain ESPN's stock PPR total. The project scores K by
    made yardage and misses, and D/ST by its own event weights and tiers.
    Both are independent of reception weighting.
    """
    # The archive adapter also uses our request helpers and ID normalization.
    from src.data.espn_projections import _POS_MAP, _TEAM_MAP, live_special_teams_score

    out: list[dict] = []
    for entry in payload.get("players") or []:
        pl = entry.get("player") or {}
        pos = _POS_MAP.get(pl.get("defaultPositionId"))
        espn_id = _norm_espn_id(pl.get("id"))
        team_id = pl.get("proTeamId")
        team = _TEAM_MAP.get(team_id)
        if not pos or not espn_id:
            continue
        # ESPN D/ST roster IDs encode the franchise: e.g. -16014 = Rams.
        # Never attach a team score to an athlete through the crosswalk.
        if pos == "DST" and (not team or espn_id != str(-16000 - team_id)):
            continue
        for split in pl.get("stats") or []:
            if (
                split.get("seasonId") != season
                or split.get("scoringPeriodId") != week
                or split.get("statSourceId") != _STAT_SOURCE_PROJECTION
                or split.get("statSplitTypeId") != _STAT_SPLIT_WEEKLY
            ):
                continue
            raw = split.get("stats") or {}
            if not isinstance(raw, dict):
                continue
            receptions = 0.0
            if pos in ("K", "DST"):
                total = live_special_teams_score(pos, raw)
                if not team or total is None:
                    continue
            else:
                try:
                    total = float(split.get("appliedTotal") or 0)
                except (TypeError, ValueError, OverflowError):
                    continue
                if not total:  # Zero stock totals on the deep bench are placeholders.
                    continue
                try:
                    receptions = float(raw.get(_STAT_ID_RECEPTIONS) or 0.0)
                except (TypeError, ValueError, OverflowError):
                    receptions = 0.0
            if not math.isfinite(total) or not math.isfinite(receptions):
                continue
            out.append(
                {
                    "espn_id": espn_id,
                    "position": pos,
                    "team_id": str(team_id),
                    "team": team,
                    "ppr_total": total,
                    "receptions": receptions,
                }
            )
    return out


def _archive_projection_stats(
    payload: dict, season: int, week: int, crosswalk: dict[str, str]
) -> list[dict]:
    """Preserve the raw components in this observation, including K and D/ST.

    Reuse the historical decoder without a second fetch or cache read. The
    decoder imports this module for ESPN ID normalization and request limits.
    """
    from src.data.espn_projections import _normalize_season

    projections = _normalize_season(payload, season, live_week=week)
    athlete_ids = projections["espn_id"].map(crosswalk)
    projections["player_id"] = athlete_ids.where(
        projections["position"].ne("DST"), projections["espn_id"]
    )
    matched = projections.dropna(subset=["player_id"])
    if matched.duplicated(["player_id", "position"]).any():
        raise ValueError("Ambiguous ESPN projection identity after mapping")
    return matched.drop(columns=["espn_id", "player_name"]).to_dict("records")


def fetch_fantasy_projections(
    season: int,
    week: int,
    *,
    id_map: dict[str, str] | None = None,
    roster: pd.DataFrame | None = None,
    team_id_to_code: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Fetch all six positions once and bind them to the verified live slate.

    D/ST keeps its franchise key. Individual players must agree with both
    the current player-ID bridge and their active team/position. Missing or
    ambiguous matches stay unavailable.
    Preserve the full weekly raw components separately in
    ``attrs["archive_stats"]`` for prospective evaluation, even when
    the displayed totals require a narrower eligible roster.
    """
    try:
        flt = json.dumps(
            {
                "players": {
                    "limit": _FANTASY_FILTER_LIMIT,
                    "sortPercOwned": {"sortAsc": False, "sortPriority": 1},
                }
            }
        )
        payload = _get_json(
            _fantasy_projections_url(season, week), headers={"X-Fantasy-Filter": flt}
        )
        records = _parse_fantasy_projections(payload, season, week)
    except Exception as e:  # noqa: BLE001 - network boundary
        print(f"[espn_live] fantasy projections fetch failed: {e!r}")
        return pd.DataFrame()
    crosswalk = id_map if id_map is not None else espn_to_gsis_map()
    active = None
    if roster is not None:
        active = {
            (row.player_id, row.position, row.recent_team, _norm_espn_id(row.espn_id))
            for row in roster.itertuples()
        }
    rows = {}
    ambiguous = set()
    for r in records:
        pos, team = r["position"], r["team"]
        if team_id_to_code is not None and (not team or team_id_to_code.get(r["team_id"]) != team):
            continue
        pid = team if pos == "DST" else crosswalk.get(r["espn_id"])
        if not pid:
            continue
        if active is not None and pos != "DST" and (pid, pos, team, r["espn_id"]) not in active:
            continue
        if pid in rows:
            ambiguous.add(pid)
            continue
        identity = {"player_id": pid, "position": pos, "season": season, "week": week}
        rows[pid] = {
            **identity,
            "espn_ppr_total": r["ppr_total"],
            "espn_receptions": r["receptions"],
        }
    frame = pd.DataFrame([row for pid, row in rows.items() if pid not in ambiguous])
    try:
        frame.attrs["archive_stats"] = _archive_projection_stats(payload, season, week, crosswalk)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        print(f"[espn_live] raw weekly projections unavailable for archival: {exc!r}")
        frame.attrs["archive_stats"] = []
    return frame


def _injury_features(records, season, week, id_map):
    """Derive vacancies and worst status per player from the same validated rows."""
    vacancies = []
    statuses = {}
    for record in records:
        gsis = id_map.get(record["espn_id"])
        if not gsis:
            continue
        vacancy, status = _INJURY_STATUS[record["status"].lower()]
        if vacancy is not None:
            vacancies.append((gsis, record["position"], record["team"], season, week, vacancy))
        if status is not None:
            statuses[gsis] = min(status, statuses.get(gsis, 1.0))
    columns = ["gsis_id", "position", "team", "season", "week", "report_status"]
    return pd.DataFrame(vacancies, columns=columns), statuses


@dataclass
class InjuryReport:
    injuries: pd.DataFrame
    statuses: dict[str, float]
    metadata: dict


def fetch_injury_report(
    season: int,
    week: int,
    team_id_to_code: dict[str, str],
    *,
    now: datetime | None = None,
    id_map: dict[str, str] | None = None,
    payload: dict | None = None,
) -> InjuryReport:
    """One validated snapshot for Out exclusions, vacancies and game status.

    Live publication requires a recent, successful response covering every
    scheduled team. A missing/old/partial feed is not an empty injury list.
    """
    url = f"{_ESPN_BASE}/injuries"
    if payload is None:
        payload = _get_json(url)
    now = now or datetime.now(UTC)
    if payload.get("status") != "success" or (payload.get("season") or {}).get("year") != season:
        raise ValueError("ESPN injury report did not confirm the requested season")
    timestamp = pd.to_datetime(payload.get("timestamp"), utc=True, errors="coerce")
    age = (pd.Timestamp(now) - timestamp).total_seconds() if pd.notna(timestamp) else None
    if age is None or not -300 <= age <= 4 * 3600:
        raise ValueError("ESPN injury report timestamp is missing, stale or in the future")
    blocks = payload.get("injuries")
    if not isinstance(blocks, list) or any(
        not isinstance(block, dict) or not isinstance(block.get("injuries"), list)
        for block in blocks
    ):
        raise ValueError("ESPN injury report schema is incomplete")
    covered = {str(block.get("id")) for block in blocks}
    missing = set(map(str, team_id_to_code)) - covered
    if missing:
        teams = sorted(team_id_to_code[tid] for tid in missing)
        raise ValueError(f"ESPN injury report is missing scheduled teams: {teams}")
    records = _parse_injuries(payload)
    if any(not record["espn_id"] for record in records):
        raise ValueError("ESPN injury report contains an athlete without a usable identity")
    # A new provider status must not silently become the healthy default.
    unknown = sorted({record["status"].lower() for record in records} - _INJURY_STATUS.keys())
    if unknown:
        raise ValueError(f"ESPN injury report has unknown statuses: {unknown}")
    crosswalk = id_map if id_map is not None else espn_to_gsis_map()
    injuries, statuses = _injury_features(records, season, week, crosswalk)
    scheduled = set(team_id_to_code.values())
    relevant = {
        r["espn_id"]
        for r in records
        if r["team"] in scheduled and r["position"] in (*SKILL_POSITIONS, "K", "PK")
    }
    mapped = sum(bool(crosswalk.get(eid)) for eid in relevant)
    return InjuryReport(
        injuries=injuries,
        statuses=statuses,
        metadata={
            "provider": "ESPN",
            "status": "available",
            "url": url,
            "season": season,
            "week": week,
            "source_updated_at": timestamp.isoformat(),
            "fetched_at": now.isoformat(),
            "covered_teams": sorted(team_id_to_code.values()),
            "reported_players": len(records),
            "mapped_players": mapped,
            "unmapped_players": len(relevant) - mapped,
        },
    )
