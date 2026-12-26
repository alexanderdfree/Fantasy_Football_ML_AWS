"""Current-season contract features for live projection builds.

Practice reports are handled by src.data.practice_reports, which verifies
per-team coverage against the official NFL report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import espn_live, nfl_source
from src.data.external_sources import CONTRACT_FEATURE_COLUMNS, derive_active_contracts
from src.data.identity import valid_player_ids
from src.data.source_result import SourceResult, SourceStatus


def _complete_rows(values: pd.DataFrame) -> np.ndarray:
    numeric = values.apply(pd.to_numeric, errors="coerce")
    return np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)


def _deferred_contract_ids(raw: pd.DataFrame, season: int) -> tuple[str, ...]:
    """Identify first-year OTC records deliberately excluded by the signing-year rule.

    Require a complete active contract and agreement across the player's entire
    OTC history. An unmatched rookie, unknown signing year or veteran with only
    a recent deal is still a coverage gap.
    """
    terms = ["years", "guaranteed", "apy_cap_pct"]
    required = {"gsis_id", "draft_year", "year_signed", "is_active", *terms}
    if not raw.columns.is_unique or not required.issubset(raw):
        return ()
    ids = raw["gsis_id"]
    first_year = (raw["draft_year"].eq(season) & raw["year_signed"].eq(season)).fillna(False)
    candidates = raw.loc[first_year & raw["is_active"].eq(True) & ~ids.isin(ids[~first_year])]
    confirmed = valid_player_ids(candidates["gsis_id"]) & _complete_rows(candidates[terms])
    matched = candidates.loc[confirmed, "gsis_id"].unique()
    return tuple(sorted(player_id for player_id in matched if isinstance(player_id, str)))


def projected_contract_coverage(
    contracts: SourceResult[pd.DataFrame], roster: pd.DataFrame
) -> dict[str, int]:
    """Partition projected skill players without changing the model's contract inputs."""
    ids = roster.loc[roster["position"].isin(espn_live.SKILL_POSITIONS), "player_id"]
    frame = contracts.data
    values = frame.reindex(index=ids, columns=CONTRACT_FEATURE_COLUMNS)
    covered = valid_player_ids(ids) & _complete_rows(values)
    season = contracts.effective_period.get("season")
    deferred_ids = frame.attrs.get("deferred_contract_ids", {}).get(season, ())
    # Never excuse a partially populated, eligible contract.
    deferred = ids.isin(deferred_ids) & ~ids.isin(frame.index)
    return {
        "projected_players": len(ids),
        "covered_players": int(covered.sum()),
        "deferred_players": int(deferred.sum()),
        "missing_players": int((~(covered | deferred)).sum()),
    }


def fetch_contract_result(season: int) -> SourceResult[pd.DataFrame]:
    """Current-season ``contract_*`` features indexed by ``player_id``.

    Reuses the training deriver (``derive_active_contracts``) over the live OTC
    feed (``nfl_source.contracts()``), so 2026 rows get the active-as-of-2026
    contract (advancing ``contract_age``/``contract_years_remaining`` vs a stale
    carry-forward). Empty frame (right columns) on failure. Never raises.
    """
    cols = list(CONTRACT_FEATURE_COLUMNS)
    try:
        raw = nfl_source.contracts()
        derived = derive_active_contracts(raw, [season])
    except Exception as e:  # noqa: BLE001 - network/data boundary
        print(f"[live_sources] contracts derive failed: {e!r}")
        return SourceResult.capture(
            pd.DataFrame(columns=cols),
            provider="nflverse OTC contracts",
            status=SourceStatus.UNAVAILABLE,
            effective_period={"season": season},
            errors=(repr(e),),
            value_kind="derived",
        )
    if derived is None or derived.empty:
        frame = pd.DataFrame(columns=cols)
    else:
        frame = derived.set_index("player_id")[cols]
    # Retain evidence only for coverage accounting. Neither same-season terms
    # nor player identifiers enter the published metadata or feature columns.
    frame.attrs["deferred_contract_ids"] = {season: _deferred_contract_ids(raw, season)}
    missing = int(frame.isna().sum().sum())
    state = SourceStatus.PARTIAL if len(frame) and missing else None
    return SourceResult.capture(
        frame,
        provider="nflverse OTC contracts",
        status=state,
        effective_period={"season": season},
        value_kind="derived",
        coverage={"rows": len(frame), "missing_cells": missing},
    )
