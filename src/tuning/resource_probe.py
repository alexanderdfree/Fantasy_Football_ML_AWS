"""Lightweight resource probe for Batch training and tuning.

A daemon samples process CPU, cgroup memory (including child processes)
and the working filesystem. The Linux /proc/self/io deltas cover storage
I/O charged to the process and its waited-for children. Filesystem use
and the lifetime cgroup high-water mark can include other processes.
Reported GB values are GiB, as in the existing tuning reports.

Usage::

    probe = ResourceProbe().start()
    ...work...
    report["resources"] = probe.stop()

The probe is fail-open by design: any sampling problem degrades to ``None``
fields rather than breaking the run it measures.
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time

try:
    import resource
except ImportError:  # Native Windows has no Unix resource module.
    resource = None

_CGROUP_V2 = "/sys/fs/cgroup/memory.current"
_CGROUP_V1 = "/sys/fs/cgroup/memory/memory.usage_in_bytes"
_GIB = 1024**3


def _first_counter(*paths: str) -> int | None:
    for path in paths:
        try:
            with open(path) as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            continue
    return None


def _read_cgroup_bytes() -> int | None:
    return _first_counter(_CGROUP_V2, _CGROUP_V1)


def _storage_io() -> dict[str, int]:
    try:
        with open("/proc/self/io") as f:
            return {
                key: int(value)
                for key, value in (line.split(":", 1) for line in f)
                if key in {"read_bytes", "write_bytes"}
            }
    except (OSError, ValueError):
        return {}


def _gib(value: int | None) -> float | None:
    return round(value / _GIB, 3) if value is not None else None


def _maxrss_gb(who: int | None) -> float | None:
    if resource is None or who is None:
        return None
    try:
        peak = resource.getrusage(who).ru_maxrss
        # ru_maxrss is bytes on macOS, kibibytes on Linux.
        return round(peak / (_GIB if sys.platform == "darwin" else 1024**2), 3)
    except (OSError, ValueError):
        return None


class ResourceProbe:
    """``start()`` → work → ``stop() -> dict`` of peaks for the probed window."""

    def __init__(self, interval_sec: float = 0.5, *, reset_gpu_peak: bool = True):
        self._interval = interval_sec
        self._reset_gpu_peak = reset_gpu_peak
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._cgroup_peak: int | None = None
        self._minimum_free: int | None = None
        self._peak_used: int | None = None
        self._peak_cores: float | None = None
        self._t0_wall = 0.0
        self._t0_cpu = (0.0, 0.0)

    def start(self) -> ResourceProbe:
        self._initial_io = _storage_io()
        self._t0_wall = time.monotonic()
        self._last_sample = (self._t0_wall, time.process_time())
        t = os.times()
        self._t0_cpu = (t.user + t.system, t.children_user + t.children_system)
        try:
            import torch

            if self._reset_gpu_peak and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:  # noqa: BLE001 — the probe must never break the run
            pass
        self._sample_once()
        try:
            self._thread = threading.Thread(target=self._sample, name="resource-probe", daemon=True)
            self._thread.start()
        except RuntimeError:
            self._thread = None
        return self

    def _sample_once(self) -> None:
        cur = _read_cgroup_bytes()
        if cur is not None:
            self._cgroup_peak = max(self._cgroup_peak or 0, cur)
        try:
            disk = shutil.disk_usage(".")
            self._peak_used = max(self._peak_used or 0, disk.used)
            if self._minimum_free is None or disk.free < self._minimum_free:
                self._minimum_free = disk.free
        except OSError:
            pass
        # A child's CPU counters jump when it exits. Use process time only
        # for sampled peaks and include waited children in the final average.
        prev_wall, prev_cpu = self._last_sample
        wall, cpu = time.monotonic(), time.process_time()
        if wall - prev_wall >= self._interval:
            cores = (cpu - prev_cpu) / (wall - prev_wall)
            self._peak_cores = max(self._peak_cores or 0.0, cores)
            self._last_sample = wall, cpu

    def _sample(self) -> None:
        while not self._stop_event.wait(self._interval):
            self._sample_once()

    def stop(self) -> dict:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample_once()
        final_io = _storage_io()
        wall = time.monotonic() - self._t0_wall
        t = os.times()
        cpu_self = t.user + t.system - self._t0_cpu[0]
        # Children CPU accumulates at wait(); call stop() after joining workers.
        cpu_children = t.children_user + t.children_system - self._t0_cpu[1]
        out = {
            "wall_sec": round(wall, 1),
            "cpu_sec_self": round(cpu_self, 1),
            "cpu_sec_children": round(cpu_children, 1),
            "cpu_sec_total": round(cpu_self + cpu_children, 3),
            "cpu_util_cores": round((cpu_self + cpu_children) / max(wall, 1e-9), 2),
            "cpu_peak_self_cores": (
                round(self._peak_cores, 2) if self._peak_cores is not None else None
            ),
            "sample_interval_sec": self._interval,
            "peak_rss_self_gb": _maxrss_gb(getattr(resource, "RUSAGE_SELF", None)),
            "peak_rss_children_gb": _maxrss_gb(getattr(resource, "RUSAGE_CHILDREN", None)),
            "cgroup_peak_gb": _gib(self._cgroup_peak),
            "cgroup_lifetime_peak_gb": _gib(
                _first_counter(
                    "/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"
                )
            ),
            "filesystem_peak_used_gb": _gib(self._peak_used),
            "filesystem_min_free_gb": _gib(self._minimum_free),
        }
        for key in ("read_bytes", "write_bytes"):
            out[f"disk_{key}"] = (
                final_io[key] - self._initial_io[key]
                if key in self._initial_io and key in final_io
                else None
            )
        try:
            import torch

            if torch.cuda.is_initialized():
                # Training can reset these counters at epoch boundaries.
                out["gpu_peak_scope"] = "since_last_allocator_reset"
                out["gpu_peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / _GIB, 3)
                out["gpu_peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / _GIB, 3)
        except Exception:  # noqa: BLE001
            pass
        return out
