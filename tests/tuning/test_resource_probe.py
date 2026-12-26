"""Smoke tests for src/tuning/resource_probe.py (stdlib peak-compute probe)."""

from __future__ import annotations

import builtins
import importlib.util
import json
import time
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.tuning import resource_probe
from src.tuning.resource_probe import ResourceProbe

pytestmark = pytest.mark.unit


def test_probe_reports_usage_fields_and_is_serializable():
    probe = ResourceProbe(interval_sec=0.05).start()
    t0 = time.monotonic()
    x = 0
    while time.monotonic() - t0 < 0.15:  # burn a little CPU inside the window
        x += 1
    out = probe.stop()
    assert out["wall_sec"] >= 0.1
    assert out["cpu_sec_self"] >= 0.0
    if resource_probe.resource is None:
        assert out["peak_rss_self_gb"] is None
    else:
        assert out["peak_rss_self_gb"] > 0.0
    for field in ("cpu_sec_children", "cpu_util_cores", "peak_rss_children_gb", "cgroup_peak_gb"):
        assert field in out
    json.dumps(out)  # the report embeds into results.json — must serialize
    assert x > 0


def test_probe_is_fail_open_off_cgroup():
    # The CPU and filesystem sampler is independent of cgroup availability.
    out = ResourceProbe(interval_sec=0.05).start().stop()
    assert "cgroup_peak_gb" in out


def test_probe_imports_and_runs_without_unix_resource(monkeypatch):
    original_import = builtins.__import__

    def without_resource(name, *args, **kwargs):
        if name == "resource":
            raise ModuleNotFoundError("No module named 'resource'")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_resource)
    spec = importlib.util.spec_from_file_location("probe_without_resource", resource_probe.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = module.ResourceProbe().start().stop()
    assert out["peak_rss_self_gb"] is None
    assert out["peak_rss_children_gb"] is None
    assert out["cpu_sec_self"] >= 0.0
    json.dumps(out)


def test_unavailable_rss_does_not_abort_probe(monkeypatch):
    def unavailable(who):
        raise OSError("RSS unavailable")

    monkeypatch.setattr(
        resource_probe,
        "resource",
        SimpleNamespace(RUSAGE_SELF=0, RUSAGE_CHILDREN=-1, getrusage=unavailable),
    )
    out = ResourceProbe().start().stop()
    assert out["peak_rss_self_gb"] is None
    assert out["peak_rss_children_gb"] is None


def test_probe_tracks_window_io_cpu_and_memory_peaks(monkeypatch):
    gib = 1024**3
    io = Mock(
        side_effect=[{"read_bytes": 10, "write_bytes": 50}, {"read_bytes": 31, "write_bytes": 67}]
    )
    disk = Mock(
        side_effect=[
            SimpleNamespace(used=3 * gib, free=gib),
            SimpleNamespace(used=gib, free=3 * gib),
        ]
    )
    monkeypatch.setattr(resource_probe, "_storage_io", io)
    monkeypatch.setattr(resource_probe, "shutil", SimpleNamespace(disk_usage=disk))
    monkeypatch.setattr(resource_probe, "_first_counter", Mock(side_effect=[gib, 2 * gib, 3 * gib]))
    monkeypatch.setattr(
        resource_probe,
        "time",
        SimpleNamespace(
            monotonic=Mock(side_effect=[0, 0.1, 1, 1]), process_time=Mock(side_effect=[0, 0, 2.25])
        ),
    )
    # Synchronous initial/final samples, independent of test runner load.
    monkeypatch.setattr(resource_probe, "threading", SimpleNamespace(Event=Mock(), Thread=Mock()))
    result = ResourceProbe(reset_gpu_peak=False).start().stop()
    assert result["disk_read_bytes"] == 21
    assert result["disk_write_bytes"] == 17
    assert result["filesystem_peak_used_gb"] == 3
    assert result["filesystem_min_free_gb"] == 1
    assert result["cgroup_peak_gb"] == 2
    assert result["cgroup_lifetime_peak_gb"] == 3
    assert result["cpu_peak_self_cores"] == 2.25
    assert result["cpu_sec_total"] >= 0


def test_probe_reports_unavailable_counters_as_null(monkeypatch):
    monkeypatch.setattr(resource_probe, "open", Mock(side_effect=OSError), raising=False)
    monkeypatch.setattr(
        resource_probe, "shutil", SimpleNamespace(disk_usage=Mock(side_effect=OSError))
    )
    result = ResourceProbe(reset_gpu_peak=False).start().stop()
    for key in (
        "disk_read_bytes",
        "disk_write_bytes",
        "filesystem_peak_used_gb",
        "filesystem_min_free_gb",
        "cgroup_peak_gb",
        "cgroup_lifetime_peak_gb",
    ):
        assert result[key] is None


def test_linux_storage_io_excludes_buffered_counters(monkeypatch):
    monkeypatch.setattr(
        resource_probe,
        "open",
        lambda _: StringIO("rchar: 52\nwchar: 10\nread_bytes: 9\nwrite_bytes: 2\n"),
        raising=False,
    )
    assert resource_probe._storage_io() == {"read_bytes": 9, "write_bytes": 2}
