"""Current-season contract feature tests; practice reports have their own suite."""

import pandas as pd
import pytest

from src.data import live_sources
from src.data.source_result import content_identity


@pytest.mark.unit
def test_fetch_contract_features_derives_current_season(monkeypatch):
    # One-row-per-contract OTC shape; derive_active_contracts (real) collapses it.
    contracts = pd.DataFrame(
        {
            "gsis_id": ["A", "B"],
            "year_signed": [2023, 2020],
            "years": [4, 3],
            "guaranteed": [100.0, 50.0],
            "apy_cap_pct": [0.15, 0.08],
        }
    )
    monkeypatch.setattr(live_sources.nfl_source, "contracts", lambda: contracts)
    result = live_sources.fetch_contract_result(2026)
    cf = result.data
    assert cf.index.name == "player_id"
    assert set(live_sources.CONTRACT_FEATURE_COLUMNS).issubset(cf.columns)
    # A signed 2023 (effective 2024) → active for 2026; age = 2026-2023 = 3.
    assert cf.loc["A", "contract_age"] == 3
    assert cf.loc["A", "contract_apy_cap_pct"] == 0.15
    assert result.status == "available"
    assert result.effective_period == {"season": 2026}


@pytest.mark.unit
def test_fetch_contract_features_empty_on_failure(monkeypatch):
    def _boom():
        raise RuntimeError("nflverse down")

    monkeypatch.setattr(live_sources.nfl_source, "contracts", _boom)
    result = live_sources.fetch_contract_result(2026)
    assert result.data.empty and list(result.data.columns) == list(
        live_sources.CONTRACT_FEATURE_COLUMNS
    )
    assert result.status == "unavailable"
    assert result.content_id is None
    roster = pd.DataFrame({"player_id": ["00-0041562"], "position": ["QB"], "is_rookie": [True]})
    assert live_sources.projected_contract_coverage(result, roster)["missing_players"] == 1


@pytest.mark.unit
def test_empty_success_is_distinct_from_retrieval_failure(monkeypatch):
    monkeypatch.setattr(live_sources.nfl_source, "contracts", lambda: pd.DataFrame())
    monkeypatch.setattr(live_sources, "derive_active_contracts", lambda *args: pd.DataFrame())
    result = live_sources.fetch_contract_result(2026)
    assert result.data.empty
    assert result.status == "empty"
    assert result.content_id is not None


@pytest.mark.unit
def test_projected_contract_coverage_preserves_signing_year_cutoff(monkeypatch):
    raw = pd.DataFrame(
        [
            ("00-0000001", 2023, 2023, True, 4, 0.0, 0.04),
            ("00-0000002", 2026, 2026, False, 3, 0.0, 0.01),
            ("00-0000002", 2026, 2026, True, 1, 0.0, 0.01),
            ("00-0000003", 2024, 2024, False, 3, None, 0.05),
            ("00-0000003", 2024, 2026, True, 2, 1.0, 0.07),
            ("00-0000004", 2023, 2026, True, 2, 1.0, 0.04),
            ("00-0000005", 2026, 0, False, 1, 0.0, 0.01),
            ("00-0000005", 2026, 2026, True, 2, 0.0, 0.01),
        ],
        columns=[
            "gsis_id",
            "draft_year",
            "year_signed",
            "is_active",
            "years",
            "guaranteed",
            "apy_cap_pct",
        ],
    )
    monkeypatch.setattr(live_sources.nfl_source, "contracts", lambda: raw)
    roster = pd.DataFrame(
        {
            "player_id": [f"00-{i:07}" for i in range(1, 9)],
            "position": ["QB", "RB", "WR", "TE", "TE", "WR", "K", "DST"],
        },
        index=range(5, 13),
    )
    result = live_sources.fetch_contract_result(2026)
    before = live_sources.derive_active_contracts(raw, [2026]).set_index("player_id")
    before = before[list(live_sources.CONTRACT_FEATURE_COLUMNS)]
    assert result.content_id == content_identity(before)
    assert "00-0000002" not in result.data.index
    assert result.metadata()["coverage"] == {"rows": 2, "missing_cells": 1}
    # Incomplete prior terms, a current-only veteran, an unknown signing year
    # and a missing identity remain gaps. K and DST do not use OTC.
    assert live_sources.projected_contract_coverage(result, roster) == {
        "projected_players": 6,
        "covered_players": 1,
        "deferred_players": 1,
        "missing_players": 4,
    }
    following = live_sources.fetch_contract_result(2027)
    assert following.data.loc["00-0000002", "contract_age"] == 1
    assert live_sources.projected_contract_coverage(following, roster)["deferred_players"] == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "override",
    [
        {"gsis_id": "00-0000002"},
        {"draft_year": None},
        {"draft_year": 2025},
        {"year_signed": 0},
        {"year_signed": 2027},
        {"is_active": False},
        {"guaranteed": None},
        {"apy_cap_pct": float("inf")},
    ],
)
def test_rookie_label_cannot_excuse_missing_contract_evidence(monkeypatch, override):
    rookie = {
        "gsis_id": "00-0000001",
        "draft_year": 2026,
        "year_signed": 2026,
        "is_active": True,
        "years": 3,
        "guaranteed": 0.0,
        "apy_cap_pct": 0.01,
    }
    # Leave a complete inactive record so an arbitrary same-year match cannot suffice.
    raw = pd.DataFrame([rookie | {"is_active": False}, rookie | override])
    monkeypatch.setattr(live_sources.nfl_source, "contracts", lambda: raw)
    roster = pd.DataFrame({"player_id": ["00-0000001"], "position": ["RB"], "is_rookie": [True]})
    result = live_sources.fetch_contract_result(2026)
    assert result.status != "unavailable"
    coverage = live_sources.projected_contract_coverage(result, roster)
    assert coverage["missing_players"] == 1
    assert coverage["deferred_players"] == 0
