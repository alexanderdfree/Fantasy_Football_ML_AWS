"""Offline load generator for serving_capacity. Runs outside the measured cgroup."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Include the full player list. It exercises per-request sorting and JSON
# serialization that the precomputed snapshot and readiness routes skip.
PATHS = (
    "/api/snapshot",
    "/api/metrics",
    "/ready",
    "/api/weeks",
    "/health",
    "/api/comparison",
    "/api/teams",
    "/api/predictions?position=ALL",
)
# The worker hydration loop runs every 15 seconds. Bound the handoff from
# pointer replacement, including any time spent waiting for the client pool.
HANDOFF_SECONDS = 16


def _get(path):
    connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=15)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.getheader("X-FFP-Snapshot-Generation"), response.read()
    finally:
        connection.close()


def _wait_ready(generation):
    """Only worker startup can return 503. Timeouts and wrong generations fail."""
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        try:
            status, header, body = _get("/ready")
        except ConnectionRefusedError:
            status = 503
        if (
            status == 200
            and header in (None, generation)
            and json.loads(body)["generation"] == generation
        ):
            return
        if status != 503:
            raise RuntimeError(f"Unexpected readiness response, HTTP {status}")
        time.sleep(0.2)
    raise TimeoutError("Serving workers never became ready")


def _latency(values):
    ordered = sorted(values)
    return {
        "requests": len(values),
        **{f"p{p}_ms": round(ordered[math.ceil(len(ordered) * p / 100) - 1], 2) for p in (95, 99)},
    }


def exercise(root, *, count, clients, refresh, generations):
    """Run steady and concurrent-refresh traffic against the same task."""
    start = time.monotonic()
    original, following = generations
    current = original if refresh else following
    if json.loads((root / "current.json").read_text())["generation"] != current:
        raise RuntimeError("Unexpected staged serving generation")
    if refresh and json.loads((root / "next.json").read_text())["generation"] != following:
        raise RuntimeError("Unexpected staged refresh generation")
    _wait_ready(current)
    digests = {}
    for key in (current, following):
        manifest = json.loads((root / "generations" / key / "manifest.json").read_text())
        digests[key] = manifest["files"]["snapshot.json"]["sha256"]

    def request(path, *, expected, transition_until=None):
        then = time.monotonic()
        status, generation, body = _get(path)
        finished = time.monotonic()
        if status != 200:
            raise RuntimeError(f"{path} returned HTTP {status}")
        allowed = (expected,)
        if transition_until is not None and finished < transition_until and path != "/warm":
            allowed = (current, following)
        # A probe may run before its worker captures a snapshot. All data
        # routes must carry a generation, even during refresh or worker reload.
        if generation not in allowed and (
            generation is not None or path not in ("/health", "/ready")
        ):
            raise RuntimeError(f"{path} returned a missing or unexpected snapshot generation")
        if path == "/ready":
            reported = json.loads(body)["generation"]
            if reported not in allowed or (generation is not None and generation != reported):
                raise RuntimeError("Unexpected or inconsistent readiness generation")
        if path == "/api/snapshot" and hashlib.sha256(body).hexdigest() != digests[generation]:
            raise RuntimeError("Snapshot checksum mismatch")
        if path == "/warm":
            warm = json.loads(body)
            if warm["degraded_positions"] or warm["fingerprint"] != expected[:12]:
                raise RuntimeError("Degraded or stale serving generation")
        return (finished - then) * 1000

    request("/warm", expected=current)
    request("/api/snapshot", expected=current)
    warm = time.monotonic() - start
    samples = {path: [] for path in PATHS}

    def measure(n, generation):
        # Keep at most one outstanding request per client. The old window
        # finishes completely before any of the refresh traffic is submitted.
        def client(index):
            for j in range(index, n * len(PATHS), clients):
                path = PATHS[j % len(PATHS)]
                samples[path].append(request(path, expected=generation))

        started = time.monotonic()
        list(pool.map(client, range(clients)))
        return time.monotonic() - started

    with ThreadPoolExecutor(max_workers=clients) as pool:
        first = count // 2 if refresh else count
        duration = measure(first, current)
        transition = {}
        if refresh:
            (root / "next.json").replace(root / "current.json")
            deadline = time.monotonic() + HANDOFF_SECONDS
            jobs = {
                path: pool.submit(request, path, expected=following, transition_until=deadline)
                for path in ("/warm", *PATHS)
            }
            transition = {path: round(job.result(), 2) for path, job in jobs.items()}
            time.sleep(max(0, deadline - time.monotonic()))
            duration += measure(count - first, following)
    return {
        "client_warm_probe_seconds": round(warm, 3),
        "transition_ms": transition,
        "verified_refresh_snapshots": count - first,
        "requests_per_second": round(count * len(PATHS) / duration, 2),
        "latency": {path: _latency(ms) for path, ms in samples.items()},
    }


if __name__ == "__main__":
    print(json.dumps(exercise(Path("/cache"), **json.loads(sys.argv[1]))))
