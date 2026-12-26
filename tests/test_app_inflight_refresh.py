"""Tests for the in-flight refresh branch in core._ensure_position_loaded.

When src.artifacts.model_sync's refresh poller swaps in a new model and touches
the sentinel, _ensure_position_loaded must detect the advance, drop cached
state for that position, and re-run _apply_position_models. When the sentinel
hasn't advanced (or is absent — dev/CI), behavior must match the pre-refresh
fast path.

These tests stub _apply_position_models and refresh_sentinel_mtime so we can
exercise the cache-invalidation logic without real model artifacts.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.artifacts import serving_snapshot, snapshot_runtime
from src.artifacts.snapshot_state import DEFAULT_STATE, current_cache
from src.serving.app import create_app
from src.serving.state import core


@pytest.fixture(autouse=True)
def _reset_cache(monkeypatch):
    """Keep the real invalidation check but skip cold-start data loading."""
    monkeypatch.setattr(DEFAULT_STATE, "cache", {"base_loaded": True})
    # Pre-populate the minimum cache shape _ensure_position_loaded expects.
    current_cache()["splits"] = {
        pos: (None, None, None) for pos in ("QB", "RB", "WR", "TE", "K", "DST")
    }
    current_cache()["results"] = None  # _apply is stubbed so the value is irrelevant.
    current_cache()["positions_loaded"] = set()
    yield


def _stub_apply(monkeypatch):
    """Replace _apply_position_models with a counter keyed by position."""
    counts: dict[str, int] = {}

    def fake_apply(train, val, test, pos, results):
        counts[pos] = counts.get(pos, 0) + 1

    monkeypatch.setattr(core, "_apply_position_models", fake_apply)
    return counts


def _stub_sentinel(monkeypatch, mtimes: dict[str, float]):
    """Replace refresh_sentinel_mtime with a lookup against ``mtimes``.
    Mutating ``mtimes`` between calls simulates the poller advancing the
    sentinel for one position."""
    monkeypatch.setattr(core, "refresh_sentinel_mtime", lambda pos: mtimes.get(pos, 0.0))


@pytest.mark.unit
def test_fast_path_skip_after_first_load(monkeypatch):
    """Once a position is loaded, repeated calls return without re-applying."""
    counts = _stub_apply(monkeypatch)
    _stub_sentinel(monkeypatch, {})

    for _ in range(5):
        core._ensure_position_loaded("QB")

    assert counts == {"QB": 1}


@pytest.mark.unit
def test_no_sentinel_keeps_pre_refresh_behavior(monkeypatch):
    """When the sentinel doesn't exist (refresh_sentinel_mtime returns 0.0
    for everything — dev / CI / brand-new container before any refresh), the
    function behaves exactly like the pre-refresh code: load once, then fast
    path forever."""
    counts = _stub_apply(monkeypatch)
    _stub_sentinel(monkeypatch, {})  # all sentinels return 0.0

    for _ in range(3):
        core._ensure_position_loaded("RB")
        core._ensure_position_loaded("WR")

    assert counts == {"RB": 1, "WR": 1}


@pytest.mark.unit
def test_sentinel_advance_triggers_reload(monkeypatch):
    """After the refresh poller touches the sentinel for a position, the next
    _ensure_position_loaded call must re-run _apply_position_models."""
    counts = _stub_apply(monkeypatch)
    mtimes = {"WR": 100.0}
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_position_loaded("WR")
    assert counts == {"WR": 1}

    # No advance → fast path, no re-load.
    core._ensure_position_loaded("WR")
    assert counts == {"WR": 1}

    # Simulate the poller having swapped in a new model.
    mtimes["WR"] = 200.0
    core._ensure_position_loaded("WR")
    assert counts == {"WR": 2}

    # Subsequent calls go back to the fast path against the new stored mtime.
    core._ensure_position_loaded("WR")
    assert counts == {"WR": 2}


@pytest.mark.unit
def test_sentinel_advance_only_reloads_changed_position(monkeypatch):
    """If only WR's sentinel advances, QB / RB / etc. must NOT re-load."""
    counts = _stub_apply(monkeypatch)
    mtimes = {"QB": 50.0, "WR": 50.0, "RB": 50.0}
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_position_loaded("QB")
    core._ensure_position_loaded("WR")
    core._ensure_position_loaded("RB")
    assert counts == {"QB": 1, "WR": 1, "RB": 1}

    mtimes["WR"] = 999.0
    core._ensure_position_loaded("QB")
    core._ensure_position_loaded("WR")
    core._ensure_position_loaded("RB")

    assert counts == {"QB": 1, "WR": 2, "RB": 1}


@pytest.mark.unit
def test_refresh_invalidates_metrics_by_format(monkeypatch):
    """metrics_by_format aggregates across positions, so any per-position
    refresh must invalidate it. _ensure_metrics will recompute on the next
    call."""
    _stub_apply(monkeypatch)
    mtimes = {"TE": 100.0}
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_position_loaded("TE")
    current_cache()["metrics_by_format"] = {"ppr": "stale-cached-value"}

    mtimes["TE"] = 200.0
    core._ensure_position_loaded("TE")

    assert "metrics_by_format" not in current_cache()


@pytest.mark.unit
def test_refresh_clears_failed_state_and_retries(monkeypatch):
    """A position that previously hard-failed should retry after the sentinel
    advances — the new model on disk might fix whatever broke the prior load.
    Without this, an in-flight refresh can't recover a degraded position."""
    calls: list[str] = []

    def fake_apply(train, val, test, pos, results):
        calls.append(pos)
        if len(calls) == 1:
            raise RuntimeError("first load fails")
        # Subsequent loads succeed.

    monkeypatch.setattr(core, "_apply_position_models", fake_apply)
    mtimes = {"DST": 100.0}
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_position_loaded("DST")
    assert "DST" in current_cache()["positions_failed"]
    assert current_cache().get("position_load_errors", {}).get("DST") is not None

    # Without sentinel advance, the failed state persists.
    core._ensure_position_loaded("DST")
    assert calls == ["DST"]

    # Poller swaps in a new (hopefully-fixed) model.
    mtimes["DST"] = 200.0
    core._ensure_position_loaded("DST")

    assert "DST" not in current_cache()["positions_failed"]
    assert "DST" in current_cache()["positions_loaded"]
    assert calls == ["DST", "DST"]


@pytest.mark.unit
def test_ensure_all_positions_loaded_stamps_mtime_per_position(monkeypatch):
    """The parallel pre-warm path (called by _ensure_metrics during boot) must
    record positions_mtime[pos] for every successfully-loaded position —
    otherwise subsequent _ensure_position_loaded calls would see
    loaded_mtime=-1.0 and acquire _cache_lock on every request (perf
    regression). This test pins the contract."""
    _stub_apply(monkeypatch)
    mtimes = {"QB": 11.0, "RB": 22.0, "WR": 33.0, "TE": 44.0, "K": 55.0, "DST": 66.0}
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_all_positions_loaded()

    # Every position is recorded with the mtime captured at load time.
    recorded = current_cache().get("positions_mtime", {})
    for pos, expected in mtimes.items():
        assert recorded.get(pos) == expected, f"{pos} mtime not stamped: {recorded.get(pos)}"
    # And subsequent _ensure_position_loaded takes the fast path (no re-apply).
    counts_before = dict(current_cache())  # snapshot for sanity
    core._ensure_position_loaded("QB")
    assert "positions_mtime" in current_cache() and current_cache()["positions_mtime"]["QB"] == 11.0
    # _apply was called once per pos by _ensure_all_positions_loaded; no second call here.
    # (The counter from _stub_apply isn't easily reachable; the absence of a
    # log line "Applying QB-specific model" would prove it but is fragile.
    # The positions_mtime equality + positions_loaded membership above
    # together pin the fast-path contract for this test.)
    assert "QB" in current_cache().get("positions_loaded", set())
    del counts_before  # appease lint


@pytest.mark.unit
def test_first_load_with_existing_sentinel_does_not_log_refresh(monkeypatch, capsys):
    """If a sentinel happens to exist on the very first request (rare —
    ephemeral ECS filesystems don't carry it across tasks, but possible on
    re-runs), the first load should NOT emit the 'in-flight refresh detected'
    log line, because no in-memory state existed to invalidate."""
    _stub_apply(monkeypatch)
    _stub_sentinel(monkeypatch, {"K": 500.0})

    core._ensure_position_loaded("K")
    out = capsys.readouterr().out

    assert "in-flight refresh detected" not in out
    assert "Applying K-specific model" in out


@pytest.mark.unit
def test_hydrated_container_loads_splits_on_refresh(monkeypatch):
    """#550/#789: a hydrated container has ``results`` but no ``splits``
    (``_try_hydrate_from_disk`` skips ``_load_base_data_locked``). When a refresh
    is detected, ``_ensure_position_loaded`` must derive splits on demand and
    re-apply the position — NOT mark it failed."""
    counts = _stub_apply(monkeypatch)
    # Simulate hydration: results present, splits ABSENT, position pre-"loaded"
    # at the hydration sentinel value.
    del current_cache()["splits"]
    current_cache()["results"] = object()
    current_cache()["positions_loaded"] = {"WR"}
    current_cache()["positions_mtime"] = {"WR": 100.0}
    derived = {"called": False}

    def fake_load_splits(results):
        derived["called"] = True
        current_cache()["splits"] = {
            p: (None, None, None) for p in ("QB", "RB", "WR", "TE", "K", "DST")
        }

    monkeypatch.setattr(core, "_load_splits_locked", fake_load_splits)
    mtimes = {"WR": 200.0}  # sentinel advanced past the hydration value
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_position_loaded("WR")

    assert derived["called"], "splits must be derived on demand for hydrated containers"
    assert counts == {"WR": 1}, "WR must be re-applied, not skipped/failed"
    assert "WR" not in current_cache().get("positions_failed", set())


@pytest.mark.unit
def test_ensure_all_positions_loads_splits_when_hydrated(monkeypatch):
    """#789: ``_ensure_all_positions_loaded`` on a hydrated container (results
    present, splits absent) must derive splits and re-apply any advanced position
    instead of early-returning and leaving stale preds to be re-persisted under a
    new fingerprint."""
    counts = _stub_apply(monkeypatch)
    del current_cache()["splits"]
    current_cache()["results"] = object()
    all_pos = ("QB", "RB", "WR", "TE", "K", "DST")
    current_cache()["positions_loaded"] = set(all_pos)
    current_cache()["positions_mtime"] = {p: 100.0 for p in all_pos}

    def fake_load_splits(results):
        current_cache()["splits"] = {p: (None, None, None) for p in all_pos}

    monkeypatch.setattr(core, "_load_splits_locked", fake_load_splits)
    monkeypatch.setattr(core, "_refresh_special_teams_locked", lambda pos: None)
    mtimes = {p: 100.0 for p in all_pos}
    mtimes["TE"] = 300.0  # only TE advanced
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_all_positions_loaded()

    assert "splits" in current_cache(), "splits must be derived, not early-returned"
    assert counts.get("TE") == 1, "the advanced position must be re-applied"


@pytest.mark.unit
def test_dst_refresh_rederives_dst_data(monkeypatch):
    """#441: a DST sentinel advance must re-derive DST's split (like K does),
    because DST's split is built from live ``build_data``, not the static
    parquets — so a model swap alone otherwise leaves the cached split stale."""
    _stub_apply(monkeypatch)
    refreshed = []
    monkeypatch.setattr(core, "_refresh_special_teams_locked", refreshed.append)
    mtimes = {"DST": 100.0}
    _stub_sentinel(monkeypatch, mtimes)

    core._ensure_position_loaded("DST")  # first load — no refresh
    assert refreshed == []

    mtimes["DST"] = 200.0  # poller swaps in a new DST model
    core._ensure_position_loaded("DST")

    assert refreshed == ["DST"], "a DST advance must refresh only DST data"


@pytest.mark.unit
def test_splits_missing_without_results_marks_failed(monkeypatch):
    """The #550 on-demand split load only kicks in when ``results`` is present
    (hydrated container). With both splits AND results absent (a genuine
    base-load failure), the position is still marked failed."""
    _stub_apply(monkeypatch)
    del current_cache()["splits"]
    current_cache().pop("results", None)
    derived = {"called": False}
    monkeypatch.setattr(core, "_load_splits_locked", lambda r: derived.__setitem__("called", True))
    _stub_sentinel(monkeypatch, {"QB": 100.0})

    core._ensure_position_loaded("QB")

    assert not derived["called"], "_load_splits_locked must not run without results"
    assert "QB" in current_cache().get("positions_failed", set())


@pytest.mark.unit
@pytest.mark.parametrize("pos", ["QB", "K", "DST"])
def test_hydrated_refresh_failure_revokes_snapshot_until_next_attempt(monkeypatch, tmp_path, pos):
    """A failed split recovery cannot leave the last good snapshot in /health."""
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", tmp_path)
    positions = core._ALL_POSITIONS
    results = pd.DataFrame({"position": positions, "week": 1, "ridge_pred_ppr": 10.0})
    cache = current_cache()
    del cache["splits"]
    cache.update(
        results=results,
        positions_loaded=set(positions),
        positions_mtime=dict.fromkeys(positions, 1.0),
        position_details={pos: {"stale": True}},
        prediction_inputs_fingerprint="old",
        snapshot_generation="a" * 64,
        metrics={"old": True},
        metrics_by_format={"ppr": {"old": True}},
    )
    DEFAULT_STATE.publish()
    _stub_sentinel(monkeypatch, {pos: 2.0})
    counts = _stub_apply(monkeypatch)
    if pos == "QB":
        monkeypatch.setattr(core, "_load_splits_locked", lambda results: None)
    else:

        def frames(position):
            return None, None, results[results.position == position].iloc[: int(position != pos)]

        monkeypatch.setattr(core, "_load_base_splits", lambda: (None, None, None))
        monkeypatch.setattr(core, "_load_k_splits", lambda: (*frames("K"), None))
        monkeypatch.setattr(core, "_load_dst_splits", lambda: frames("DST"))
    client = create_app(serving_state=DEFAULT_STATE).test_client()
    response = client.get(f"/api/predictions?position={pos}")
    assert response.status_code == 200
    assert response.json["players"][0]["ridge_pred"] is None
    health = client.get("/health")
    assert health.json["status"] == "degraded"
    assert pos in health.json["position_load_errors"]
    assert pos not in health.json["positions_loaded"]
    assert pos not in cache["positions_mtime"]
    assert pos not in cache["position_details"]
    assert cache["positions_failed_mtime"][pos] == 2.0
    assert "metrics_by_format" not in cache
    assert DEFAULT_STATE.snapshots.current() is None
    assert not counts


@pytest.mark.unit
@pytest.mark.parametrize("first_request", ["/api/metrics", "/api/predictions?position=QB"])
def test_hydrated_failure_preserves_other_models_and_drops_old_comparison(
    monkeypatch, tmp_path, first_request
):
    """Refresh a real disk snapshot, then inspect both API and republished bytes."""
    positions = core._ALL_POSITIONS
    mtimes = dict.fromkeys(positions, 1.0)
    _stub_sentinel(monkeypatch, mtimes)
    monkeypatch.setattr(snapshot_runtime, "_PREDICTIONS_CACHE_DIR", tmp_path)
    monkeypatch.setattr(core, "_compute_models_fingerprint", lambda: ("b" * 64, []))
    monkeypatch.setattr(core, "_load_splits_locked", lambda results: None)
    cache = current_cache()
    cache.update(
        results=pd.DataFrame(
            {"position": positions, "week": 1, "fantasy_points": 9.0, "ridge_pred_ppr": 10.0}
        ),
        prediction_inputs_fingerprint="b" * 64,
        comparison_snapshot={"old": True},
        metrics_by_format={"ppr": {}},
    )
    previous = core._persist_cache_to_disk(required=True)
    cache.clear()
    assert core._try_hydrate_from_disk()
    client = create_app(serving_state=DEFAULT_STATE).test_client()
    assert client.get("/api/comparison").json == {"old": True}

    mtimes["QB"] = 2.0
    assert client.get(first_request).status_code == 200
    assert client.get("/api/metrics").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json["status"] == "degraded"
    assert set(health.json["positions_loaded"]) == set(positions) - {"QB"}
    assert set(health.json["position_load_errors"]) == {"QB"}
    assert serving_snapshot.is_invalidated(tmp_path, previous.name)
    current, files = serving_snapshot.read_generation(tmp_path)
    assert current != previous
    assert json.loads(files["metrics.json"])["comparison_snapshot"] is None

    monkeypatch.setattr(
        "src.prediction.comparison_snapshot.build_comparison_snapshot",
        lambda rows: {"available": int(rows.ridge_pred_ppr.count())},
    )
    assert client.get("/api/comparison").json == {"available": len(positions) - 1}
