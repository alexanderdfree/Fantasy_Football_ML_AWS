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
from src.serving.state import core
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


def _stub_base_data_loaders(monkeypatch, n_skill=4, n_k=3, n_dst=3):
    """Stub the QB/RB/WR/TE parquet reads + K/DST split loaders so
    ``_load_base_data_locked`` runs without on-disk artifacts. The skill-position
    frames carry the suffixed columns; the K/DST frames carry ONLY the unsuffixed
    ``fantasy_points`` (mirroring the real splits) so we exercise the F37 mirror
    branch.
    """
    # These tests cover base model columns, not expert ingestion. Leaving this
    # boundary real reads thousands of cached/source-dependent expert records.
    monkeypatch.setattr(core, "_apply_expert_predictions", lambda results: None)

    def _skill_frame(_path):
        return pd.DataFrame(
            {
                "player_id": [f"S{i}" for i in range(n_skill)],
                "player_display_name": [f"Skill {i}" for i in range(n_skill)],
                "position": ["QB", "RB", "WR", "TE"][:n_skill],
                "recent_team": ["KC"] * n_skill,
                "season": [2025] * n_skill,
                "week": list(range(1, n_skill + 1)),
                "headshot_url": [""] * n_skill,
                "season_type": ["REG"] * n_skill,
                "fantasy_points": np.linspace(10, 20, n_skill),
                "fantasy_points_half_ppr": np.linspace(9, 18, n_skill),
                "fantasy_points_standard": np.linspace(8, 16, n_skill),
            }
        )

    monkeypatch.setattr(core.pd, "read_parquet", lambda path: _skill_frame(path))
    # _compute_scoring_formats is a no-op when the suffixed cols already exist.

    def _k_frame(n):
        return pd.DataFrame(
            {
                "player_id": [f"K{i}" for i in range(n)],
                "player_display_name": [f"Kicker {i}" for i in range(n)],
                "position": ["K"] * n,
                "recent_team": ["KC"] * n,
                "season": [2025] * n,
                "week": list(range(1, n + 1)),
                "headshot_url": [""] * n,
                # NOTE: only the unsuffixed PPR column — K splits don't carry
                # the suffixed ones.
                "fantasy_points": np.array([7.0, 11.0, 4.0])[:n],
            }
        )

    def _dst_frame(n):
        return pd.DataFrame(
            {
                "player_id": [f"D{i}" for i in range(n)],
                "player_display_name": [f"Defense {i}" for i in range(n)],
                "position": ["DST"] * n,
                "recent_team": ["SF"] * n,
                "season": [2025] * n,
                "week": list(range(1, n + 1)),
                "headshot_url": [""] * n,
                "fantasy_points": np.array([12.0, 3.0, 8.0])[:n],
            }
        )

    k_df = _k_frame(n_k)
    dst_df = _dst_frame(n_dst)
    monkeypatch.setattr(
        core, "_load_k_splits", lambda: (k_df, k_df, k_df, pd.DataFrame({"x": [1]}))
    )
    monkeypatch.setattr(core, "_load_dst_splits", lambda: (dst_df, dst_df, dst_df))


class TestKDstScoringColumns:
    def test_kdst_suffixed_columns_equal_ppr(self, monkeypatch, tmp_path):
        """K/DST scoring is format-invariant (no reception term), so the
        half_ppr/standard columns must exist and equal the PPR ``fantasy_points``
        — confirming the mirror is correct, not a fabricated bug."""

        monkeypatch.setattr(DEFAULT_STATE, "cache", {})
        monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path / "sc"))
        _stub_base_data_loaders(monkeypatch)

        core._load_base_data_locked()
        results = current_cache()["results"]

        for pos in ("K", "DST"):
            rows = results[results["position"] == pos]
            assert len(rows) > 0
            # All three formats present and identically equal for K/DST.
            assert (rows["fantasy_points_half_ppr"] == rows["fantasy_points"]).all()
            assert (rows["fantasy_points_standard"] == rows["fantasy_points"]).all()
            # And not silently NaN — these feed the "actual" display in non-PPR
            # scoring views.
            assert rows["fantasy_points_half_ppr"].notna().all()
            assert rows["fantasy_points_standard"].notna().all()

    def test_all_pred_columns_init_nan(self, monkeypatch, tmp_path):
        """F33: every model pred column inits to NaN (uniform failure sentinel)."""

        monkeypatch.setattr(DEFAULT_STATE, "cache", {})
        monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", str(tmp_path / "sc"))
        _stub_base_data_loaders(monkeypatch)

        core._load_base_data_locked()
        results = current_cache()["results"]
        for prefix in ("ridge", "nn", "attn_nn", "lgbm"):
            assert results[f"{prefix}_pred"].isna().all()
            for fmt in ("ppr", "half_ppr", "standard"):
                assert results[f"{prefix}_pred_{fmt}"].isna().all()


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
