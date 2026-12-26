"""Serve the last verified NFL directory independently of prediction snapshots."""

import logging
import os
import threading
from datetime import UTC, datetime, timedelta

import boto3
from botocore.config import Config

from src.contracts.api import validate_response

log = logging.getLogger(__name__)


class RosterCache:
    """One writer per worker. Readers never wait on remote I/O."""

    def __init__(self):
        self.bucket = os.getenv("FF_MODEL_S3_BUCKET", "").strip()
        self.enabled = os.getenv("FF_ROSTER_MODE") == "active" and bool(self.bucket)
        self._current: tuple[dict, datetime, bool] | None = None
        self._s3 = None

    def refresh(self):
        if not self.enabled:
            return
        previous = self._current
        try:
            from src.artifacts.roster_release import load_directory

            if self._s3 is None:
                self._s3 = boto3.client(
                    "s3",
                    config=Config(connect_timeout=5, read_timeout=15, retries={"max_attempts": 2}),
                )
            directory = load_directory(
                self._s3, self.bucket, known_release=previous[0]["release_id"] if previous else None
            )
            if directory is not None:
                validate_response(
                    "/api/rosters", {**directory, "stale": False, "refresh_failed": False}
                )
                timestamp = datetime.fromisoformat(directory["as_of"])
                self._current = (directory, timestamp, False)
            elif previous:
                self._current = (*previous[:2], False)
        except Exception:
            log.exception("Could not refresh the NFL roster directory")
            if previous:
                self._current = (*previous[:2], True)

    def snapshot(self):
        current = self._current
        if current is None:
            return None
        directory, timestamp, failed = current
        return {
            **directory,
            "stale": datetime.now(UTC) - timestamp > timedelta(hours=4),
            "refresh_failed": failed,
        }

    def start(self, stop: threading.Event):
        if not self.enabled:
            return

        def poll():
            while not stop.is_set():
                self.refresh()
                stop.wait(60)

        threading.Thread(target=poll, daemon=True, name="roster-download").start()
