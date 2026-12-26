"""Focused unit tests for the audit-320 serving-bundle fixes (issue #346).

Covers the cleanly-testable findings that previously lacked dedicated
coverage:

- F114 — ``_wiki_rewrite_href`` must reject absolute-path targets (the
  ``os.path.join(doc_dir, target)`` join silently discards ``doc_dir`` when
  ``target`` is absolute, so the ``..``-prefix guard never sees it).
- F37  — K/DST ``fantasy_points_half_ppr`` / ``_standard`` mirror the
  format-invariant ``fantasy_points`` (NOT a fabricated value); the columns
  must be present and equal so non-PPR ``actual`` displays correctly.
- F112 — the all-positions orchestrator re-applies a position whose sentinel
  advanced after pre-warm (was: skipped, leaving a stale aggregate).
- F113 — ``_ensure_metrics`` must NOT re-hydrate from disk on a sentinel
  advance (a failed best-effort unlink could otherwise un-invalidate the
  refresh).
- F33  — all four model pred columns init to NaN (consistent failure
  semantics).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import src.serving.wiki as wiki
from src.artifacts import snapshot_runtime
from src.artifacts.snapshot_state import DEFAULT_STATE, current_cache
from src.prediction import historical as core
from src.shared.registry import ALL_POSITIONS

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# F114 — absolute-path rejection in _wiki_rewrite_href
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "source"),
    [
        ("/etc/passwd", "docs/ARCHITECTURE.md"),
        ("/abs/anywhere.md#section", "docs/ARCHITECTURE.md"),
        ("/var/log/x", "README.md"),
        ("../../etc/passwd", "README.md"),
    ],
)
def test_wiki_rejects_absolute_paths_and_traversal(target, source):
    assert wiki._wiki_rewrite_href(target, source) == "#"


def test_wiki_resolves_repo_and_registered_doc_links():
    source = "docs/ARCHITECTURE.md"
    assert wiki._wiki_rewrite_href("../shared/aggregate_targets.py", source) == (
        f"{wiki._WIKI_GITHUB_BLOB_BASE}shared/aggregate_targets.py"
    )
    assert wiki._wiki_rewrite_href("batch_design.md", source) == "#wiki:batch-design"


# ---------------------------------------------------------------------------
# F37 — K/DST format-invariant scoring columns
# ---------------------------------------------------------------------------


def test_kdst_scoring_and_missing_forecast_columns(monkeypatch, tmp_path):
    """Scoring is invariant across K/DST formats. Missing predictions stay NaN."""
    monkeypatch.setattr(DEFAULT_STATE, "cache", {})
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path / "sc"))
    skill = pd.DataFrame(
        {
            "player_id": ["qb"],
            "position": ["QB"],
            "season": [2025],
            "week": [1],
            "fantasy_points": [10.0],
            "fantasy_points_half_ppr": [9.0],
            "fantasy_points_standard": [8.0],
        }
    )
    k = skill[["player_id", "position", "season", "week", "fantasy_points"]].assign(
        player_id="k", position="K", fantasy_points=7.0
    )
    dst = k.assign(player_id="defense", position="DST", fantasy_points=3.0)
    monkeypatch.setattr(core, "_load_base_splits", lambda: (skill, skill, skill))
    monkeypatch.setattr(core, "_load_k_splits", lambda: (k, k, k, pd.DataFrame()))
    monkeypatch.setattr(core, "_load_dst_splits", lambda: (dst, dst, dst))
    # Exercise the real boot path without downloading historical forecasts.
    monkeypatch.setattr(core, "load_nflcom_with_gsis_id", lambda seasons: pd.DataFrame())
    monkeypatch.setattr(core, "load_sleeper_with_gsis_id", lambda seasons: pd.DataFrame())
    monkeypatch.setattr(core, "load_espn_with_gsis_id", lambda seasons: pd.DataFrame())
    core._load_base_data_locked()
    results = current_cache()["results"].set_index("position")
    for fmt, qb_actual in (("ppr", 10.0), ("half_ppr", 9.0), ("standard", 8.0)):
        assert results[core._actual_col(fmt)].to_dict() == {"QB": qb_actual, "K": 7.0, "DST": 3.0}
        for model in ("ridge", "nn", "attn_nn", "lgbm"):
            assert results[f"{model}_pred_{fmt}"].isna().all()


# ---------------------------------------------------------------------------
# F112 — all-positions orchestrator re-applies post-prewarm sentinel advances
# ---------------------------------------------------------------------------


def _wire_all_positions(monkeypatch, mtimes):
    """Set up a minimal cache + stubbed _apply/_sentinel for
    _ensure_all_positions_loaded, returning a per-position call counter."""
    counts: dict[str, int] = {}

    def _fake_apply(train, val, test, pos, results):
        counts[pos] = counts.get(pos, 0) + 1

    monkeypatch.setattr(core, "_apply_position_models", _fake_apply)
    monkeypatch.setattr(core, "refresh_sentinel_mtime", lambda pos: mtimes.get(pos, 0.0))
    monkeypatch.setattr(core, "_ensure_base_data", lambda: None)
    monkeypatch.setattr(snapshot_runtime, "_invalidate_metrics_cache", lambda **k: None)
    current_cache().clear()
    current_cache()["splits"] = {p: (None, None, None) for p in ALL_POSITIONS}
    current_cache()["results"] = pd.DataFrame({"position": list(ALL_POSITIONS)})
    current_cache()["positions_loaded"] = set()
    return counts


class TestAllPositionsSentinelRecheck:
    def test_post_prewarm_sentinel_advance_triggers_reapply(self, monkeypatch):

        mtimes = {p: 10.0 for p in ALL_POSITIONS}
        counts = _wire_all_positions(monkeypatch, mtimes)

        # First pass: every position loads once.
        core._ensure_all_positions_loaded()
        assert counts == {p: 1 for p in ALL_POSITIONS}

        # No advance → second pass is a no-op (pending empty).
        core._ensure_all_positions_loaded()
        assert counts == {p: 1 for p in ALL_POSITIONS}

        # WR's sentinel advances post-prewarm. The orchestrator must evict + re-
        # apply ONLY WR (the bug: pending stayed empty so the stale aggregate
        # survived).
        mtimes["WR"] = 99.0
        core._ensure_all_positions_loaded()
        assert counts["WR"] == 2
        assert all(counts[p] == 1 for p in ALL_POSITIONS if p != "WR")

    def test_k_sentinel_advance_refreshes_k_data(self, monkeypatch):

        mtimes = {p: 10.0 for p in ALL_POSITIONS}
        _wire_all_positions(monkeypatch, mtimes)
        refreshed = []
        monkeypatch.setattr(core, "_refresh_special_teams_locked", refreshed.append)

        core._ensure_all_positions_loaded()
        assert refreshed == []

        mtimes["K"] = 50.0
        core._ensure_all_positions_loaded()
        assert refreshed == ["K"], "K sentinel advance must refresh k_kicks_df/splits"


# ---------------------------------------------------------------------------
# F113 — _ensure_metrics must not re-hydrate on a sentinel advance
# ---------------------------------------------------------------------------


class TestEnsureMetricsNoHydrateOnSentinelAdvance:
    def test_sentinel_advance_skips_hydrate(self, monkeypatch):

        current_cache().clear()
        # Pretend an aggregate is cached and a position's sentinel advanced.
        current_cache()["metrics_by_format"] = {"ppr": "STALE"}
        current_cache()["positions_loaded"] = {"QB"}
        current_cache()["positions_mtime"] = {"QB": 1.0}
        monkeypatch.setattr(core, "refresh_sentinel_mtime", lambda pos: 2.0)

        hydrate_calls = {"n": 0}

        def _fake_hydrate():
            hydrate_calls["n"] += 1
            return True  # simulate the stale cache surviving a failed unlink

        monkeypatch.setattr(core, "_try_hydrate_from_disk", _fake_hydrate)
        monkeypatch.setattr(snapshot_runtime, "_invalidate_metrics_cache", lambda **k: None)

        applied = {"n": 0}
        monkeypatch.setattr(
            core, "_ensure_all_positions_loaded", lambda: applied.__setitem__("n", 1)
        )
        monkeypatch.setattr(core, "_compute_metrics_locked", lambda: None)

        core._ensure_metrics()

        # The sentinel-advance path must NOT consult the disk cache (which could
        # re-load the stale aggregate); it recomputes from per-position preds.
        assert hydrate_calls["n"] == 0
        assert applied["n"] == 1

    def test_cold_start_still_hydrates(self, monkeypatch):
        """Regression guard: a genuine cold start (no in-memory aggregate) must
        STILL try the disk cache — that's the fast-boot path."""

        current_cache().clear()
        monkeypatch.setattr(core, "refresh_sentinel_mtime", lambda pos: 0.0)

        hydrate_calls = {"n": 0}
        monkeypatch.setattr(
            core,
            "_try_hydrate_from_disk",
            lambda: hydrate_calls.__setitem__("n", hydrate_calls["n"] + 1) or True,
        )
        monkeypatch.setattr(core, "_ensure_all_positions_loaded", lambda: None)
        monkeypatch.setattr(core, "_compute_metrics_locked", lambda: None)

        core._ensure_metrics()
        assert hydrate_calls["n"] == 1
