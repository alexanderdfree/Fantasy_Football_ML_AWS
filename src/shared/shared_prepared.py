"""Optional CPU → NN handoff of one split job's deterministic preparation.

The CPU job offers its three prepared frames immediately before model fitting.
The NN job tries once, without waiting for the CPU job. Both still fit fresh
models. Only the Batch entrypoint can arm this path after verifying its plan.
Use the disposable experiment store for checksums, atomic publication and
bounded extraction. Never load model artifacts or Python objects from it here.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from contextvars import ContextVar
from dataclasses import dataclass

import pandas as pd

from src.shared import feature_cache
from src.training.result_store import ResultStore

_ACTIVE: ContextVar[Handoff | None] = ContextVar("prepared_handoff", default=None)
_FILES = ("train.parquet", "val.parquet", "test.parquet")


def clear_handoff():
    """Discard an unconsumed handoff on job exit, including early failures."""
    _ACTIVE.set(None)


def enable_handoff(*, plan, bucket, position, branch, split_run_id):
    """Bind a single verified, sealed-release job. K and DST use native loaders."""
    from src.orchestration.datasets import DATA_RELEASE_FORMAT, content_id
    from src.shared.registry import accepts_dataframes

    clear_handoff()
    if (
        os.getenv("FF_BATCH_SHARED_PREPARED") == "1"
        and os.getenv("AWS_BATCH_JOB_ID")
        and branch in {"cpu", "nn"}
        and accepts_dataframes(position)
        and split_run_id
        and plan.get("data_format") == DATA_RELEASE_FORMAT
        and content_id(plan) == os.getenv("FF_BUILD_PLAN_ID")
    ):
        _ACTIVE.set(Handoff(bucket, position, branch, split_run_id, os.environ["FF_BUILD_PLAN_ID"]))


def take_handoff(position, branch):
    job = _ACTIVE.get()
    if job is not None:
        clear_handoff()
        if job.position == position and job.branch == branch:
            return job
    return None


def _frame_id(frame):
    from src.orchestration.datasets import content_id

    # Include all columns and dtypes (even non-model reporting fields), the
    # ordered index, fitted preprocessing state and scoring provenance.
    return content_id(
        {
            "frame": feature_cache._df_fingerprint(frame),
            "index_dtype": str(frame.index.dtype),
            "attrs": frame.attrs,
        }
    )


@dataclass(frozen=True)
class Handoff:
    bucket: str
    position: str
    branch: str
    split_run_id: str
    plan_id: str

    def _transfer(self, data_id, *, writer=None, reader=None):
        started = time.monotonic()
        event = {"event": "prepared_handoff", "position": self.position, "branch": self.branch}
        try:
            import boto3
            import pyarrow
            from botocore.config import Config

            from src.orchestration.datasets import content_id

            # The plan digest includes both images, source, release, seed and
            # publication intent. data_id additionally covers the actual frames,
            # preparation code/config, ordered features and raw side inputs.
            identity = {
                "kind": "batch-prepared-v1",
                "plan": self.plan_id,
                "split": self.split_run_id,
                "position": self.position,
                "data": data_id,
                "pyarrow": pyarrow.__version__,
            }
            key = content_id(identity)
            config = Config(connect_timeout=1, read_timeout=3, retries={"total_max_attempts": 1})
            with tempfile.TemporaryDirectory(prefix="ff-prepared-") as root:
                store = ResultStore(
                    root,
                    s3=boto3.client("s3", config=config),
                    bucket=self.bucket,
                    max_bytes=128 << 20,
                )
                if writer is not None:
                    store.publish(key, writer, source_run_id=self.split_run_id, identity=identity)
                    event["result"] = "offered"
                    return
                entry = store.lookup(key)
                if entry is None:
                    event["result"] = "miss"
                    return
                path, manifest = entry
                if manifest["identity"] != identity or set(manifest["files"]) != {
                    *_FILES,
                    "frames.json",
                }:
                    raise ValueError("Prepared handoff identity or inventory mismatch")
                frames = [pd.read_parquet(path / name, engine="pyarrow") for name in _FILES]
                if frames[0].attrs.get("prepared_data_id") != data_id or [
                    _frame_id(frame) for frame in frames
                ] != json.loads((path / "frames.json").read_bytes()):
                    raise ValueError("Prepared frames changed in transit")
                prepared = reader(*frames)
                event.update(
                    result="hit" if prepared is not None else "changed", bytes=manifest["bytes"]
                )
                return prepared
        except Exception as exc:
            # Remote cache and serialization failures are optional. Actual
            # feature engineering and model training remain outside this guard.
            event.update(result="fallback", error=type(exc).__name__)
        finally:
            event["seconds"] = round(time.monotonic() - started, 4)
            print(json.dumps(event), flush=True)

    def publish(self, prepared):
        def write(path):
            frames = prepared.train, prepared.val, prepared.test
            for name, frame in zip(_FILES, frames, strict=True):
                frame.to_parquet(path / name, engine="pyarrow", compression="zstd")
            (path / "frames.json").write_text(json.dumps([_frame_id(frame) for frame in frames]))

        self._transfer(prepared.data_id, writer=write)

    def receive(self, cache_key, cfg, assemble):
        data_id = cache_key()

        def read(*frames):
            prepared = assemble(*frames, cfg["get_feature_columns_fn"](), cfg["targets"], data_id)
            # Changed local side inputs invalidate even a verified remote hit.
            return prepared if cache_key() == data_id else None

        return self._transfer(data_id, reader=read)
