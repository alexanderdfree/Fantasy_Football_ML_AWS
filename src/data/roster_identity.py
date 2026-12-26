"""Conservative, season-bound identity fallbacks for live roster consumers."""

from __future__ import annotations

import unicodedata

import pandas as pd

from src.data.identity import normalize_player_name, schedule_team_code_normalization


def player_id(value) -> str | None:
    if pd.isna(value) or str(value).strip().lower() in {"", "none", "nan", "null", "<na>"}:
        return None
    return str(value).strip()


def name_key(value) -> str:
    value = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()
    return normalize_player_name(value)


def current_rosters(rosters: pd.DataFrame | None, season: int | None, week: int | None):
    """Only the requested week's identities may establish a live fallback."""
    required = {"player_id", "season", "week", "team", "position"}
    if rosters is None or not required.issubset(rosters) or season is None or week is None:
        return pd.DataFrame()
    current = rosters.loc[
        pd.to_numeric(rosters["season"], errors="coerce").eq(season)
        & pd.to_numeric(rosters["week"], errors="coerce").eq(week)
    ].copy()
    if "game_type" in current:
        current = current[current["game_type"].isna() | current["game_type"].eq("REG")].copy()
    current["player_id"] = current["player_id"].map(player_id)
    current = current.loc[current["player_id"].notna()]
    current["team"] = current["team"].replace(schedule_team_code_normalization())
    current["position"] = current["position"].replace({"PK": "K"})
    return current


def _names(row: dict) -> set[str]:
    return {
        name_key(row[column])
        for column in ("full_name", "player_name", "player_display_name")
        if pd.notna(row.get(column)) and name_key(row[column])
    }


def _birth_date(value):
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")
    return timestamp.date() if pd.notna(timestamp) else None


def resolve_player(player: dict, reference: pd.DataFrame) -> tuple[str | None, str]:
    """Match a missing crosswalk entry by scoped name AND date of birth.

    A unique name alone is insufficient. ESPN IDs, when present in the weekly
    reference, must agree too. Conflicting IDs or eligibility remain explicit.
    """
    if reference.empty:
        return None, "identity_reference_unavailable"
    group = reference.loc[
        reference["team"].eq(player["recent_team"]) & reference["position"].eq(player["position"])
    ]
    birthday = _birth_date(player.get("roster_birth_date"))
    query_names = {name_key(player["espn_name"])}
    if player.get("crosswalk_name"):
        query_names.add(name_key(player["crosswalk_name"]))
    candidates = []
    explicit_ids = set()
    for row in group.to_dict("records"):
        if not (query_names & _names(row)):
            continue
        espn = pd.to_numeric(row.get("espn_id"), errors="coerce")
        # A missing or different birthday prevents active recovery, but cannot
        # erase a weekly ID binding and let a namesake claim that identity.
        if player_id(row.get("espn_id")) is not None:
            if pd.isna(espn) or espn <= 0 or espn % 1 or str(int(espn)) != player["espn_id"]:
                return None, "conflicting_espn_identity"
            explicit_ids.add(row["player_id"])
        row_birthday = _birth_date(row.get("birth_date"))
        if row_birthday is None or birthday is None:
            continue
        # A DOB discrepancy can only be referred for independent official
        # inactive verification. It must never create an active projection.
        if row_birthday != birthday and not (
            row.get("status") in {"DEV", "CUT", "RES", "INA"} and pd.notna(espn)
        ):
            continue
        candidates.append(row)
    identities = {row["player_id"] for row in candidates}
    if len(identities | explicit_ids) > 1:
        return None, "ambiguous_identity"
    if not identities:
        return None, "unmatched_identity"
    pid = next(iter(identities))
    # An exempt/reserve player can remain in ESPN's offense group. A fallback
    # requires corroborated active eligibility; don't silently add that player.
    # The birthday identifies a player. It cannot resolve contradictory
    # eligibility on another weekly row for that same team, position and ID.
    same_player = reference.loc[reference["player_id"].eq(pid)]
    if (
        not (
            same_player["team"].eq(player["recent_team"])
            & same_player["position"].eq(player["position"])
        )
        .fillna(False)
        .all()
    ):
        return None, "conflicting_weekly_affiliation"
    statuses = set(same_player["status"].astype(str)) if "status" in same_player else {"UNKNOWN"}
    if statuses != {"ACT"}:
        return None, "eligibility_unconfirmed:" + ",".join(sorted(statuses))
    return pid, "weekly_roster_name_dob"


def practice_alias_lookup(
    roster: pd.DataFrame, reference: pd.DataFrame, *, include_inactive: bool = False
) -> dict:
    """Join official name variants through GSIS, preserving every ambiguity.

    Practice reports also list reserves and other nonparticipants. Their
    current-week identities can establish that a report does not describe a
    projected teammate; they must never create an active roster player.
    """
    lookup: dict[tuple, set[str]] = {}
    contexts = set()
    for row in roster.to_dict("records"):
        pid = player_id(row["player_id"])
        if pid is None:
            continue
        context = (row["recent_team"], row["position"])
        contexts.add((pid, *context))
        lookup.setdefault((*context, name_key(row["espn_name"])), set()).add(pid)
    team_positions = {(team, position) for _, team, position in contexts}
    roster_ids = {pid for pid, _, _ in contexts}
    for row in reference.to_dict("records"):
        inactive = (
            include_inactive
            and row["player_id"] not in roster_ids
            and row.get("status") in {"RES", "INA", "EXE", "DEV", "CUT", "RET"}
            and (row["team"], row["position"]) in team_positions
        )
        if (row["player_id"], row["team"], row["position"]) not in contexts and not inactive:
            continue
        for name in _names(row):
            key = (row["team"], row["position"], name)
            lookup.setdefault(key, set()).add(row["player_id"])
    return lookup
