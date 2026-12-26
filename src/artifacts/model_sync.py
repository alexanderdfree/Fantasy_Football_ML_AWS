"""Model publication and artifact downloads for builders and serving workers.

Offline builds and local inference install approved models and inputs. Read-only
workers sync verified generations and benchmark history without loading models.
Only the coordinated collector in src.artifacts.gc may prune releases.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
import threading
import time
import uuid
from pathlib import Path

from src.artifacts.storage import list_keys, optional_object
from src.shared.position import Position

POSITIONS = tuple(Position.values())
_ENV_BUCKET = "FF_MODEL_S3_BUCKET"
_ENV_PREFIX = "FF_MODEL_S3_PREFIX"

_SPLIT_KEYS = ("train.parquet", "val.parquet", "test.parquet")
_RAW_PREFIX = "data/raw/"
_RAW_EXCLUDE_SUFFIX = "_2023_2023.parquet"

# Manifest schema lives in a single place so producer + consumer can't drift.
# Schema v3:
#   {
#     "schema_version": 3,
#     "current":  {"key": "...", "sha7": "...", "bytes": int,
#                  "uploaded_at": "...", "smoke_passed": bool},
#     "stable":   <same shape> | null,    // last upload that PASSED smoke test
#     "previous_stable": <same shape> | null, // prior approved artifact
#     "previous": <same shape> | null,    // the prior current (forensics)
#     "history":  ["key0", "key1", ...]   // newest-first, capped at HISTORY_KEEP_N
#   }
# v2 stable remains trusted. Candidate-only v1/v2 manifests fail closed;
# operator promotion can validate an older artifact and establish approval.
MANIFEST_SCHEMA_VERSION = 3
HISTORY_KEEP_N = 5


class ManifestLockedError(RuntimeError):
    """An operator collector owns this position's publication manifest."""


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def manifest_key(prefix: str, pos: str) -> str:
    return f"{prefix}/releases/v3/{pos}/manifest.json"


def legacy_manifest_key(prefix: str, pos: str) -> str:
    return f"{prefix}/{pos}/manifest.json"


def previous_protocol_manifest_key(prefix: str, pos: str) -> str:
    """Protected namespace used by the predecessor publication protocol."""
    return f"{prefix}/{pos}/releases/manifest.json"


def history_prefix(prefix: str, pos: str) -> str:
    return f"{prefix}/releases/v3/{pos}/history/"


def new_history_key(prefix: str, pos: str, ts: str, sha7: str) -> str:
    return f"{history_prefix(prefix, pos)}{ts}-{sha7}/model.tar.gz"


def load_manifest(s3_client, bucket: str, prefix: str, pos: str) -> dict | None:
    """Return the parsed manifest.json for ``pos``, or ``None`` if absent.

    Re-raises any other S3 error so the caller can't silently confuse a
    missing manifest with a permissions / transient failure.
    """
    return _load_manifest_with_etag(s3_client, bucket, prefix, pos)[0]


def _load_manifest_with_etag(s3_client, bucket, prefix, pos):
    """Read a consumer manifest and the exact version consumed in one GET."""
    obj = optional_object(s3_client, bucket, manifest_key(prefix, pos))
    if obj is not None:
        return json.loads(obj["Body"].read()), obj.get("ETag")
    return _load_legacy_manifest_snapshot(s3_client, bucket, prefix, pos)


def load_legacy_manifest(s3_client, bucket: str, prefix: str, pos: str) -> dict | None:
    """Read-only migration source, preferring the protected predecessor protocol."""
    return _load_legacy_manifest_snapshot(s3_client, bucket, prefix, pos)[0]


def _load_legacy_manifest_snapshot(s3_client, bucket, prefix, pos):
    """Read the newest predecessor protocol, falling back only on missing keys.

    Both predecessors called their schema v3, so the physical namespace is the
    protocol discriminator. A main-protocol rollback has no epoch field: derive
    its fence from the exact manifest bytes so pre-training reads and migration
    capture the same token. Copying artifacts must preserve its source frontier.
    """
    obj = optional_object(s3_client, bucket, previous_protocol_manifest_key(prefix, pos))
    if obj is not None:
        body = obj["Body"].read()
        manifest = json.loads(body)
        if not isinstance(manifest, dict) or manifest.get("schema_version") != 3:
            raise RuntimeError("Invalid predecessor publication manifest")
        manifest = dict(manifest)
        frontier = manifest.get("publication_source")
        if frontier is not None:
            manifest["source_frontier"] = frontier
        if manifest.get("promotion_mode") == "rollback":
            if not isinstance(frontier, dict):
                raise RuntimeError("Predecessor rollback has no source frontier")
            manifest["rollback_epoch"] = "previous-protocol:" + hashlib.sha256(body).hexdigest()
            # The predecessor forbade ordinary completion of the same source
            # after rollback. Keep that rule across the first migration.
            manifest["rollback_source_barrier"] = frontier
        return manifest, obj.get("ETag")
    obj = optional_object(s3_client, bucket, legacy_manifest_key(prefix, pos))
    return (None, None) if obj is None else (json.loads(obj["Body"].read()), obj.get("ETag"))


def load_publication_manifest(s3_client, bucket: str, prefix: str, pos: str) -> dict | None:
    """Read the effective rollback fence before reserving a training intent.

    This is not a CAS snapshot. Publication/GC must use load_manifest_snapshot
    for the new namespace's ETag, then physically protect predecessor bytes.
    """
    manifest, _ = load_manifest_snapshot(s3_client, bucket, prefix, pos)
    return (
        manifest if manifest is not None else load_legacy_manifest(s3_client, bucket, prefix, pos)
    )


def load_manifest_snapshot(
    s3_client, bucket: str, prefix: str, pos: str, *, allow_locked: bool = False
) -> tuple[dict | None, str | None]:
    """Read content and its ETag in the same GET for conditional publication.

    An absent object has the generation ``None``. Other read failures propagate;
    publishers must never mistake denied or interrupted reads for a first write.
    """
    obj = optional_object(s3_client, bucket, manifest_key(prefix, pos))
    if obj is None:
        return None, None
    manifest = json.loads(obj["Body"].read())
    if manifest.get("gc_lock") and not allow_locked:
        raise ManifestLockedError(f"{pos} artifact collection lock is held: {manifest['gc_lock']}")
    return manifest, obj["ETag"]


def write_manifest(
    s3_client,
    bucket: str,
    prefix: str,
    pos: str,
    manifest: dict,
    *,
    expected_etag: str | None,
) -> None:
    """Atomically publish only if the generation read by this producer remains.

    ``None`` means create-only, never an unconditional overwrite. S3 conflicts
    propagate: retrying against a fresh generation would silently give a stale
    candidate precedence over a concurrent publisher or operator rollback.
    This orders publication transactions, not the start times of training jobs.
    """
    # A distinct nonce prevents ABA even when GC restores otherwise-identical
    # pointers or an operator promotes the same artifact again.
    manifest["revision"] = uuid.uuid4().hex
    body = json.dumps(manifest, sort_keys=True, indent=2).encode("utf-8")
    s3_client.put_object(
        Bucket=bucket,
        Key=manifest_key(prefix, pos),
        Body=body,
        ContentType="application/json",
        **({"IfMatch": expected_etag} if expected_etag is not None else {"IfNoneMatch": "*"}),
    )


def build_manifest(
    new_key: str,
    sha7: str,
    bytes_: int,
    uploaded_at: str,
    old_manifest: dict | None = None,
    smoke_passed: bool = False,
    keep_history: int = HISTORY_KEEP_N,
) -> dict:
    """Pure helper: return the dict for the new manifest given the new upload
    and the old manifest (``None`` on first write). ``previous`` becomes the
    old ``current``; ``history`` prepends the new key and caps at ``keep_history``
    newest-first. Duplicates of the new key in the old history are stripped
    (idempotent on retry).

    ``stable`` advances to the new entry when ``smoke_passed=True`` and
    otherwise carries forward the old ``stable`` (or ``None`` if there was
    none). ``previous_stable`` retains the prior distinct approved artifact,
    independently of the bounded candidate history and failed uploads.
    """
    new_entry = {
        "key": new_key,
        "sha7": sha7,
        "bytes": bytes_,
        "uploaded_at": uploaded_at,
        "smoke_passed": smoke_passed,
    }
    old = old_manifest or {}
    if old.get("gc_lock"):
        raise ManifestLockedError("Cannot build a publication from a GC-locked manifest")
    old_current = old.get("current")
    old_stable = old.get("stable")
    previous_stable = old.get("previous_stable")
    if smoke_passed and old_stable and old_stable.get("key") != new_key:
        previous_stable = old_stable
    old_history = [k for k in (old.get("history") or []) if k != new_key]
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "current": new_entry,
        "stable": new_entry if smoke_passed else old_stable,
        "previous_stable": previous_stable,
        "previous": old_current,
        "history": [new_key] + old_history[: keep_history - 1],
    }


def _extract_tarball(data: bytes, dest: Path) -> None:
    # Extraction can fail after writing some members (for example, when the
    # data filter rejects a later symlink). Stage each candidate separately so
    # the fallback cannot inherit weights or sidecars from a rejected archive.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=dest.parent) as tmp:
        staged = Path(tmp) / "models"
        staged.mkdir()
        staged_resolved = staged.resolve()
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            for member in tar.getmembers():
                target = (staged / member.name).resolve()
                if staged_resolved not in target.parents and target != staged_resolved:
                    raise RuntimeError(f"Tarball escape attempt: {member.name}")
            tar.extractall(staged, filter="data")
        # Boot-time downloads may replace an existing tree; in-flight refresh
        # passes models.new and performs its live swap only after this returns.
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(staged, dest)


def _read_benchmark_metrics(staged: Path, pos: str) -> dict:
    try:
        metrics = json.loads((staged / "benchmark_metrics.json").read_bytes())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError(f"{pos}: unreadable benchmark_metrics.json") from error
    if not isinstance(metrics, dict) or not metrics or metrics.get("position", pos) != pos:
        raise RuntimeError(f"{pos}: invalid or mismatched benchmark_metrics.json")
    return metrics


def _resolve_manifest_extract(
    s3_client, bucket: str, prefix: str, pos: str, dest: Path | None
) -> dict:
    """Try approved models in order, never unapproved current/previous candidates.

    Boot installs into models/, refresh into models.new/. Only benchmark
    readers (dest=None) require valid metrics before accepting a generation.
    """
    from botocore.exceptions import ClientError

    manifest, consumed_etag = _load_manifest_with_etag(s3_client, bucket, prefix, pos)
    if manifest is None:
        raise RuntimeError(
            f"[model_sync] {pos}: no manifest at s3://{bucket}/{manifest_key(prefix, pos)}"
        )

    tried: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for label in ("stable", "previous_stable"):
        entry = manifest.get(label)
        if not entry or not entry.get("key") or entry.get("smoke_passed") is False:
            continue
        if entry["key"] in seen:
            continue
        seen.add(entry["key"])
        key = entry["key"]
        try:
            started = time.monotonic()
            data = s3_client.get_object(Bucket=bucket, Key=key)["Body"].read()
            if entry.get("sha256") and hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Artifact checksum mismatch: {key}")
            # _extract_tarball stages every candidate privately before install.
            # A benchmark read needs a temporary destination but no live tree.
            result = {"pos": pos, "source": label, "manifest_etag": consumed_etag, "key": key}
            if dest is None:
                with tempfile.TemporaryDirectory(prefix="model-sync-") as staging:
                    staged = Path(staging) / "models"
                    _extract_tarball(data, staged)
                    result["metrics"] = _read_benchmark_metrics(staged, pos)
            else:
                _extract_tarball(data, dest)
        except (ClientError, tarfile.TarError, RuntimeError, OSError, EOFError) as e:
            tried.append((label, entry["key"], repr(e)))
            print(
                f"[model_sync] {pos} {label} ({entry['key']}) FAILED: {e!r} — falling through",
                flush=True,
            )
            continue
        print(f"[model_sync] {pos}: source={label} ({key})", flush=True)
        return {**result, "bytes": len(data), "secs": round(time.monotonic() - started, 2)}

    raise RuntimeError(f"[model_sync] {pos}: all manifest entries failed: {tried!r}")


def _sync_one(s3_client, bucket: str, prefix: str, pos: str, root: Path) -> dict:
    """Install an approved model at boot, retaining the key and ETag actually read."""
    dest = root / "src" / pos.lower() / "outputs" / "models"
    result = _resolve_manifest_extract(s3_client, bucket, prefix, pos, dest)
    if result.get("key"):
        record_synced_model_key(root, pos, result["key"])
    if isinstance(result.get("manifest_etag"), str):
        (dest.parent / ".manifest-etag").write_text(result["manifest_etag"])
    return result


def record_synced_model_key(root: Path, pos: str, key: str) -> None:
    """Record the actual extracted key, including a legacy bootstrap source."""
    if pos not in POSITIONS:
        raise ValueError(f"Unsupported model position: {pos}")
    path = Path(root) / "src" / pos.lower() / "outputs" / ".synced_model_key"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".model-key-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(key)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


# Resolve only paths from a fixed allowlist. The sentinel sits outside the
# model directory so swapping the directory cannot delete the refresh signal.
_OUTPUTS_BY_POS = {pos: Path("src") / pos.lower() / "outputs" for pos in POSITIONS}


def _refresh_directory(pos: str) -> Path | None:
    relative = _OUTPUTS_BY_POS.get(pos.upper()) if isinstance(pos, str) else None
    return _repo_root() / relative if relative is not None else None


def refresh_sentinel_mtime(pos: str) -> float:
    """Read a local inference refresh signal. Absent/unsupported positions return zero."""
    directory = _refresh_directory(pos)
    if directory is None:
        return 0.0
    try:
        return os.path.getmtime(directory / ".refreshed_at")
    except OSError:
        return 0.0


def refresh_position(
    pos: str,
    last_etag: str | None,
    s3_client=None,
) -> tuple[str | None, bool]:
    """Swap an advanced approved model, returning (consumed ETag, did_refresh).

    The first poll skips only a model already installed by the boot sync.
    Keep the old ETag on failure so the next poll retries.
    """
    directory = _refresh_directory(pos)
    if directory is None:
        return last_etag, False
    bucket = os.environ.get(_ENV_BUCKET, "").strip()
    if not bucket:
        return None, False
    prefix = os.environ.get(_ENV_PREFIX, "models").strip("/")

    if s3_client is None:
        import boto3

        s3_client = boto3.client("s3")

    from botocore.exceptions import ClientError

    try:
        for key in (
            manifest_key(prefix, pos),
            previous_protocol_manifest_key(prefix, pos),
            legacy_manifest_key(prefix, pos),
        ):
            try:
                head = s3_client.head_object(Bucket=bucket, Key=key)
                break
            except ClientError as error:
                if error.response.get("Error", {}).get("Code") not in {"NoSuchKey", "404"}:
                    raise
        else:
            return last_etag, False
    except (ClientError, OSError) as e:
        print(f"[refresh] {pos} head_object failed: {e!r}", flush=True)
        return last_etag, False

    new_etag = head.get("ETag")
    if new_etag == last_etag:
        return new_etag, False

    if last_etag is None:
        # Skip only a key the boot sync actually installed. A first protected
        # manifest after legacy boot is a real update, not a bootstrap no-op.
        marker = directory / ".synced_model_key"
        try:
            local_key = marker.read_text() if marker.exists() else None
            current = load_manifest(s3_client, bucket, prefix, pos)
            if local_key and local_key == ((current or {}).get("stable") or {}).get("key"):
                return new_etag, False
        except (ClientError, OSError, ValueError) as error:
            print(f"[refresh] {pos} initial source check failed: {error!r}", flush=True)
            return last_etag, False

    dest = directory / "models"
    dest_new = directory / "models.new"
    dest_bak = directory / "models.bak"

    # Clean any leftover staging dirs from a prior crashed refresh.
    for stale in (dest_new, dest_bak):
        if stale.exists():
            shutil.rmtree(stale, ignore_errors=True)

    try:
        result = _resolve_manifest_extract(s3_client, bucket, prefix, pos, dest_new)
    except Exception as e:  # noqa: BLE001 — fail-soft: keep serving old model
        print(f"[refresh] {pos} resolve/extract failed: {e!r} — keeping old model", flush=True)
        if dest_new.exists():
            shutil.rmtree(dest_new, ignore_errors=True)
        return last_etag, False

    # The two renames leave a brief gap for concurrent first opens. Signal
    # refresh only after both complete and roll back if the second fails.
    try:
        if dest.exists():
            os.rename(dest, dest_bak)
        os.rename(dest_new, dest)
    except OSError as e:
        # Rollback: restore the old dir if we moved it out.
        if dest_bak.exists() and not dest.exists():
            with contextlib.suppress(OSError):
                os.rename(dest_bak, dest)
        print(f"[refresh] {pos} swap failed: {e!r} — old model restored", flush=True)
        if dest_new.exists():
            shutil.rmtree(dest_new, ignore_errors=True)
        return last_etag, False

    if dest_bak.exists():
        shutil.rmtree(dest_bak, ignore_errors=True)

    record_synced_model_key(_repo_root(), pos, result["key"])
    new_etag = result.get("manifest_etag") or new_etag
    if isinstance(new_etag, str):
        with contextlib.suppress(OSError):
            (dest.parent / ".manifest-etag").write_text(new_etag)
    (directory / ".refreshed_at").touch()
    print(
        f"[refresh] {pos} swapped to new manifest etag={new_etag} source={result['source']}",
        flush=True,
    )
    return new_etag, True


def start_poller(name, poll, interval_s, stop_event=None) -> threading.Thread:
    """Run a sync immediately and after each interval until interrupted."""
    stopped = stop_event or threading.Event()

    def loop():
        while not stopped.is_set():
            try:
                poll()
            except Exception as error:
                print(f"[{name}] poll failed: {error!r}", flush=True)
            stopped.wait(interval_s)

    thread = threading.Thread(target=loop, daemon=True, name=name)
    thread.start()
    return thread


def start_refresh_poller(
    interval_s: int, stop_event: threading.Event | None = None
) -> threading.Thread:
    etags = dict.fromkeys(POSITIONS)

    def refresh():
        for pos in POSITIONS:
            try:
                etags[pos], _ = refresh_position(pos, etags[pos])
            except Exception as error:
                print(f"[refresh] {pos} unexpected: {error!r}", flush=True)

    return start_poller("model-refresh-poll", refresh, interval_s, stop_event)


def sync_models_from_s3() -> dict | None:
    """Sync approved positions in parallel. Abort only if none succeeded."""
    bucket = os.environ.get(_ENV_BUCKET, "").strip()
    if not bucket:
        print(f"[model_sync] {_ENV_BUCKET} unset — skipping S3 sync, using on-disk models.")
        return None

    prefix = os.environ.get(_ENV_PREFIX, "models").strip("/")
    root = _repo_root()
    import boto3

    s3 = boto3.client("s3")

    print(f"[model_sync] syncing s3://{bucket}/{prefix}/{{POS}}/ -> {root}")
    t0 = time.time()
    results: list[dict] = []
    failed: list[dict] = []
    first_exc: BaseException | None = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(POSITIONS)) as pool:
        fut_to_pos = {
            pool.submit(_sync_one, s3, bucket, prefix, pos, root): pos for pos in POSITIONS
        }
        for f in concurrent.futures.as_completed(fut_to_pos):
            pos = fut_to_pos[f]
            try:
                results.append(f.result())
            except Exception as e:
                if first_exc is None:
                    first_exc = e
                print(f"[model_sync] FAILED for {pos}: {e!r}", flush=True)
                failed.append({"pos": pos, "error": repr(e)})
    total = round(time.time() - t0, 2)

    if not results:
        assert first_exc is not None  # `failed` is non-empty here by construction.
        raise first_exc

    if failed:
        failed_positions = [f["pos"] for f in failed]
        print(
            f"[model_sync] PARTIAL: {len(results)}/{len(POSITIONS)} positions synced; "
            f"failed: {failed_positions}",
            flush=True,
        )

    print(f"[model_sync] done in {total}s: {results}")
    return {
        "total_secs": total,
        "positions": results,
        "failed_positions": failed,
    }


def _download_file(s3_client, bucket: str, key: str, dest: Path, *, atomic: bool = False) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    obj = s3_client.get_object(Bucket=bucket, Key=key)
    data = obj["Body"].read()
    if atomic:
        # Concurrent history readers must never see partial JSON.
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(data)
            os.replace(tmp, dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    else:
        dest.write_bytes(data)
    return len(data)


def _download_files(s3, bucket, jobs, *, label, atomic=False):
    """Download independent objects in parallel, isolating individual failures."""
    started = time.monotonic()
    failed = []
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        pending = {
            pool.submit(_download_file, s3, bucket, key, dest, atomic=atomic): key
            for key, dest in jobs
        }
        for future in concurrent.futures.as_completed(pending):
            try:
                total_bytes += future.result()
            except Exception as error:
                key = pending[future]
                print(f"[{label}] FAILED for {key}: {error!r}", flush=True)
                failed.append({"key": key, "error": repr(error)})
    elapsed = round(time.monotonic() - started, 2) if jobs else 0.0
    count = len(jobs) - len(failed)
    if failed:
        print(f"[{label}] PARTIAL: {count}/{len(jobs)} files synced", flush=True)
    print(f"[{label}] done in {elapsed}s, {total_bytes} bytes across {count} files")
    return {"total_secs": elapsed, "total_bytes": total_bytes, "files": count, "failed": failed}


def sync_benchmark_history_from_s3() -> dict | None:
    """Add immutable JSON runs missing from the bundled history or previous polls."""
    bucket = os.environ.get(_ENV_BUCKET, "").strip()
    if not bucket:
        print(
            f"[benchmark_sync] {_ENV_BUCKET} unset — skipping S3 sync, using on-disk benchmark_history."
        )
        return None

    prefix = os.environ.get(_ENV_PREFIX, "models").strip("/")
    s3_prefix = f"{prefix}/benchmark_history/"
    root = _repo_root()
    dest_dir = root / "benchmark_history"
    dest_dir.mkdir(parents=True, exist_ok=True)
    import boto3

    s3 = boto3.client("s3")

    jobs: list[tuple[str, Path]] = []
    skipped = 0
    for key in list_keys(s3, bucket, s3_prefix):
        if key.endswith(".json"):
            dest = dest_dir / Path(key).name
            if dest.exists():
                skipped += 1
            else:
                jobs.append((key, dest))
    summary = _download_files(s3, bucket, jobs, label="benchmark_sync", atomic=True)
    return {**summary, "skipped": skipped}


def start_benchmark_history_poller(
    interval_s: int, stop_event: threading.Event | None = None
) -> threading.Thread:
    return start_poller(
        "benchmark-history-poll", sync_benchmark_history_from_s3, interval_s, stop_event
    )


def sync_data_from_s3() -> dict | None:
    """Sync legacy local inference splits and raw inputs, excluding duplicate 2023 data."""
    bucket = os.environ.get(_ENV_BUCKET, "").strip()
    if not bucket:
        print(f"[data_sync] {_ENV_BUCKET} unset — skipping S3 sync, using on-disk data.")
        return None

    root = _repo_root()
    import boto3

    s3 = boto3.client("s3")

    jobs: list[tuple[str, Path]] = [
        (f"data/{name}", root / "data" / "splits" / name) for name in _SPLIT_KEYS
    ]

    for key in list_keys(s3, bucket, _RAW_PREFIX):
        if key.endswith(".parquet") and not key.endswith(_RAW_EXCLUDE_SUFFIX):
            jobs.append((key, root / key))
    return _download_files(s3, bucket, jobs, label="data_sync")


_PREDICTIONS_CACHE_DIR_REL = "data/serving_cache"


def sync_predictions_cache_from_s3(*, poll=None) -> dict | None:
    """Install only a verified serving release, retaining the last valid one.

    Legacy loose files and cache.tar.gz use incompatible protocols. A deployment
    must publish a new offline-built generation before cutting over its workers.
    """
    bucket = os.environ.get(_ENV_BUCKET, "").strip()
    if not bucket:
        return None
    prefix = os.environ.get(_ENV_PREFIX, "models").strip("/")
    destination = _repo_root() / _PREDICTIONS_CACHE_DIR_REL
    import boto3

    from src.artifacts.serving_snapshot import sync

    try:
        result = sync(
            boto3.client("s3"),
            bucket,
            destination,
            prefix,
            expected_dataset_id=os.environ.get("FF_DATA_RELEASE"),
            pinned_generation=os.environ.get("FF_SERVING_SNAPSHOT_GENERATION"),
            poll=poll,
        )
        return result if result is not None else {"files": 0, "missing_generation": True}
    except Exception as exc:
        print(f"[predcache_sync] generation unavailable; retaining local snapshot: {exc!r}")
        return {"generation_error": repr(exc)}
