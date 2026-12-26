"""Gunicorn config — S3 sync in ``on_starting``, background pre-warm in ``post_fork``.

Module-level pre-warm under ``--preload`` is forbidden — the import runs
before ``bind()`` so a slow warm caused the ALB to see TCP-refused and
mark the task unhealthy (PRs #148/#149, see TODO.md "Gunicorn --preload
pre-warm broke ALB health checks").

``on_starting`` runs in master BEFORE the ``--preload`` app import, so
the S3 syncs land here. Wall-clock is identical to running them at app
module-import time (both block before bind), but keeping the work out of
the import path means ``src.serving.app`` has no import-time side
effects — future readers can't accidentally re-introduce a slow blocking
sync by adding "just one more" line at module top.

``post_fork`` fires after the master has already bound :8000, and we hand
off to a daemon thread so the worker returns to the arbiter immediately
and starts accepting requests while warming continues in the background.
A first user request that arrives mid-warm serializes correctly on
``_cache_lock`` inside ``_ensure_metrics`` — no duplicate compute.

Per-worker: under ``--preload`` the workers fork *after* module import,
but ``_cache`` is mutated on the first warm so copy-on-write is broken
and each worker must populate its own dict. Disk + S3 cache hydration
short-circuits this once the cache exists for the current model
fingerprint, so the duplicate-compute cost only applies to the very
first container after a model retrain.
"""

import os
import threading

# Default to a 30s in-flight refresh poll. Set FF_MODEL_REFRESH_INTERVAL_S=0
# to disable (matches the prior boot-then-static behavior). The poller is a
# no-op when FF_MODEL_S3_BUCKET is unset (dev / CI), so this default is
# harmless outside ECS.
_DEFAULT_REFRESH_INTERVAL_S = 30

# Benchmark History tab re-sync cadence. Like the model poller above, the boot
# sync is one-shot, so a run uploaded to S3 after boot stays invisible until
# the next restart. Poll it (default 30s; FF_BENCHMARK_SYNC_INTERVAL_S=0
# disables) so new benchmark_history runs surface without a redeploy. Cheap:
# sync_benchmark_history_from_s3's new-file guard makes the steady state one
# ListBucket and zero downloads.
_DEFAULT_BENCHMARK_SYNC_INTERVAL_S = 30


def on_starting(server):
    from src.artifacts.model_sync import (
        start_benchmark_history_poller,
        start_refresh_poller,
        sync_benchmark_history_from_s3,
        sync_data_from_s3,
        sync_models_from_s3,
        sync_predictions_cache_from_s3,
    )

    allow_inference = os.environ.get("FF_ALLOW_RUNTIME_INFERENCE", "1").lower() not in {
        "0",
        "false",
        "off",
    }
    if allow_inference:
        sync_data_from_s3()
        sync_models_from_s3()
    sync_benchmark_history_from_s3()
    sync_predictions_cache_from_s3()

    # Start the in-flight model refresh poller AFTER the boot sync so the
    # poller's bootstrap-first-call (refresh_position returns did_refresh=False
    # on last_etag=None) doesn't race the initial download. The thread is a
    # daemon — gunicorn shutdown reaps it without join.
    try:
        interval_s = int(os.environ.get("FF_MODEL_REFRESH_INTERVAL_S", _DEFAULT_REFRESH_INTERVAL_S))
    except ValueError:
        interval_s = _DEFAULT_REFRESH_INTERVAL_S
    if interval_s > 0 and allow_inference:
        start_refresh_poller(interval_s)
        print(f"[model_sync] in-flight refresh poller started (interval={interval_s}s)")
    else:
        print("[model_sync] in-flight refresh poller disabled (FF_MODEL_REFRESH_INTERVAL_S=0)")

    # Benchmark History tab: in-flight re-sync so runs uploaded to S3 after boot
    # appear without a restart (the boot sync above is one-shot). The new-file
    # guard keeps each poll to a single ListBucket in the steady state.
    try:
        bench_interval_s = int(
            os.environ.get("FF_BENCHMARK_SYNC_INTERVAL_S", _DEFAULT_BENCHMARK_SYNC_INTERVAL_S)
        )
    except ValueError:
        bench_interval_s = _DEFAULT_BENCHMARK_SYNC_INTERVAL_S
    if bench_interval_s > 0:
        start_benchmark_history_poller(bench_interval_s)
        print(f"[benchmark_sync] history poller started (interval={bench_interval_s}s)")
    else:
        print("[benchmark_sync] history poller disabled (FF_BENCHMARK_SYNC_INTERVAL_S=0)")

    # Upcoming-week projections: the artifact is built OUT of serving (a scheduled
    # CI job) and uploaded to S3 — running the full data+feature build in this
    # 2-worker task OOM'd it. Here we only DOWNLOAD it at boot and re-pull it
    # periodically (a cheap S3 GET) so a fresh CI build appears without a redeploy.
    # Wrapped so a startup hiccup never blocks the model path or worker boot.
    try:
        from src.artifacts.upcoming import (
            start_artifact_download_poller,
            sync_artifact_from_s3,
        )

        sync_artifact_from_s3()  # prime from the last CI build (503 "warming" if absent)
        if start_artifact_download_poller() is not None:
            print("[upcoming_week] artifact download poller started")
        else:
            print(
                "[upcoming_week] artifact download poller disabled (FF_UPCOMING_SYNC_INTERVAL_S=0)"
            )
    except Exception as e:  # noqa: BLE001 — never block boot on the upcoming-week sync
        print(f"[upcoming_week] artifact sync setup failed: {e!r}")

    def _snapshot_downloads():
        from src.artifacts.serving_snapshot import SnapshotPoll

        poll = SnapshotPoll()
        stop = threading.Event()
        while not stop.wait(30):
            try:
                sync_predictions_cache_from_s3(poll=poll)
            except Exception as exc:
                print(f"[snapshot] download failed; retaining current generation: {exc!r}")

    threading.Thread(target=_snapshot_downloads, daemon=True, name="snapshot-download").start()


def post_fork(server, worker):
    stop = threading.Event()
    worker.snapshot_stop = stop

    def _warm():
        from src.serving.app import app
        from src.serving.state import core as serving_core

        app.extensions["ffp_rosters"].start(stop)
        while not stop.is_set():
            try:
                with app.app_context():
                    serving_core._ensure_metrics()
            except Exception as exc:
                worker.log.warning("snapshot hydration failed: %r", exc)
            stop.wait(15)

    threading.Thread(target=_warm, daemon=True, name="prewarm").start()


def worker_exit(server, worker):
    if hasattr(worker, "snapshot_stop"):
        worker.snapshot_stop.set()
