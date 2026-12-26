"""Publish and consume one immutable generation of the historical serving cache."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, time_ns

from src.artifacts.model_sync import POSITIONS, load_manifest_snapshot
from src.artifacts.storage import (
    MISSING_KEYS,
    AwsS3,
    canonical_bytes,
    content_id,
    optional_object,
    put_json,
)

FILES = ("predictions.parquet", "metrics.json", "fingerprint.json", "snapshot.json")
CACHE_SCHEMA_VERSION = 12


def _current_pointer(s3, bucket, prefix):
    response = optional_object(s3, bucket, f"{prefix}/predictions_cache/current.json")
    if response is None:
        return None, None
    return json.loads(response["Body"].read()), response["ETag"]


def _is_digest(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def _pointer(generation, prefix):
    return {
        "schema_version": 1,
        "generation": generation,
        "manifest": f"{prefix}/predictions_cache/generations/{generation}/manifest.json",
    }


def _generation(pointer):
    if (
        not isinstance(pointer, dict)
        or type(pointer.get("schema_version")) is not int
        or pointer.get("schema_version") != 1
        or not _is_digest(pointer.get("generation"))
    ):
        raise ValueError("Invalid serving snapshot pointer")
    return pointer["generation"]


def _validate_manifest(manifest, generation):
    """Apply the same identity and compatibility rules locally and remotely."""
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") != 1
        or type(manifest.get("cache_schema_version")) is not int
        or manifest.get("cache_schema_version") != CACHE_SCHEMA_VERSION
    ):
        raise ValueError("Serving snapshot cache schema is incompatible")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != set(FILES):
        raise ValueError("Serving snapshot file inventory mismatch")
    for name, metadata in files.items():
        if (
            not isinstance(metadata, dict)
            or type(metadata.get("bytes")) is not int
            or metadata["bytes"] < 0
            or not _is_digest(metadata.get("sha256"))
        ):
            raise ValueError(f"Invalid serving snapshot file metadata: {name}")
    if content_id(manifest) != generation:
        raise ValueError("Serving snapshot identity mismatch")


def _remote_manifest(s3, bucket, prefix, pointer):
    generation = _generation(pointer)
    if pointer.get("manifest") != _pointer(generation, prefix)["manifest"]:
        raise ValueError("Serving snapshot manifest key mismatch")
    manifest = json.loads(s3.get_object(Bucket=bucket, Key=pointer["manifest"])["Body"].read())
    _validate_manifest(manifest, generation)
    return manifest


def _check_dataset(manifest, expected_dataset_id):
    if expected_dataset_id is not None and manifest.get("dataset_id") != expected_dataset_id:
        raise ValueError("Serving snapshot belongs to a different data release")


def validate_payload(name, payload, metadata):
    if (
        payload is None
        or len(payload) != metadata["bytes"]
        or hashlib.sha256(payload).hexdigest() != metadata["sha256"]
    ):
        raise ValueError(f"Serving snapshot checksum mismatch: {name}")


def verify_remote(s3, bucket, prefix="models", *, expected_dataset_id=None, generation=None):
    """Verify one captured release and every byte before any deployment mutation."""

    try:
        if generation is None:
            key = f"{prefix}/predictions_cache/current.json"
            pointer = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        else:
            pointer = _pointer(generation, prefix)
        manifest = _remote_manifest(s3, bucket, prefix, pointer)
        _check_dataset(manifest, expected_dataset_id)
        base = pointer["manifest"].rsplit("/", 1)[0]
        for name, metadata in manifest["files"].items():
            payload = s3.get_object(Bucket=bucket, Key=f"{base}/{name}")["Body"].read()
            validate_payload(name, payload, metadata)
        return pointer, manifest
    except Exception as error:
        if getattr(error, "response", {}).get("Error", {}).get("Code") in MISSING_KEYS:
            raise FileNotFoundError("Serving snapshot is incomplete") from error
        raise


def verify_data_release(s3, bucket, manifest, *, expected_producer=None):
    """A deployable snapshot must identify a canonical coherent training release."""
    from src.data.release import resolve_release

    dataset_id = manifest.get("dataset_id")
    if not _is_digest(dataset_id):
        raise ValueError("Serving snapshot lacks a canonical data release")
    selected, release = resolve_release(s3, bucket, release_id=dataset_id)
    producer = release["data_producer_sha256"]
    if selected != dataset_id or (expected_producer is not None and producer != expected_producer):
        raise ValueError("Serving snapshot data producer differs from deployed code")
    return selected, producer


@dataclass(frozen=True)
class SnapshotBuild:
    pointer_etag: str | None
    model_generations: tuple[tuple[str, str, str], ...]
    plan_id: str | None
    dataset_id: str | None


def begin_build(s3, bucket, prefix="models", *, expected_model_keys=None):
    dataset_id = os.environ.get("FF_DATASET_ID") or os.environ.get("FF_DATA_RELEASE")
    if os.environ.get("FF_DATA_RELEASE") and dataset_id != os.environ["FF_DATA_RELEASE"]:
        raise ValueError("Serving dataset and data release identities disagree")
    _, pointer = _current_pointer(s3, bucket, prefix)
    models = []
    for position in POSITIONS:
        manifest, etag = load_manifest_snapshot(s3, bucket, prefix, position)
        stable = (manifest or {}).get("stable") or {}
        if not stable.get("key") or not etag:
            raise RuntimeError(f"No approved {position} model for serving snapshot")
        expected = (expected_model_keys or {}).get(position)
        if expected is not None and stable["key"] != expected:
            raise RuntimeError(
                f"Build plan {position} model was superseded before cache construction"
            )
        models.append((position, etag, stable["key"]))
    return SnapshotBuild(pointer, tuple(models), os.environ.get("FF_BUILD_PLAN_ID"), dataset_id)


def _manifest(files, build: SnapshotBuild):
    if set(files) != set(FILES):
        raise ValueError("Serving snapshot file inventory mismatch")
    if json.loads(files["fingerprint.json"]).get("schema_version") != CACHE_SCHEMA_VERSION:
        raise ValueError("Serving cache producer schema is incompatible")
    return {
        "schema_version": 1,
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "files": {
            name: {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
            for name, payload in files.items()
        },
        "models": {pos: key for pos, _, key in build.model_generations},
        "build_plan_id": build.plan_id,
        "dataset_id": build.dataset_id,
    }


def publish(s3, bucket, directory, build: SnapshotBuild, prefix="models", *, generation=None):
    """Upload one verified disk generation, checking revocation again before promotion."""
    captured, content = read_generation(directory, generation)

    def check_revocation(_pointer):
        if is_invalidated(directory, captured.name):
            raise ValueError("Serving snapshot generation was invalidated before upload")

    return publish_staged(s3, bucket, content, build, prefix, before_publish=check_revocation)


def publish_staged(s3, bucket, content, build: SnapshotBuild, prefix="models", *, before_publish):
    """Promote verified builder or maintenance bytes under the captured model and pointer pins."""
    manifest = _manifest(content, build)
    pointer = _pointer(content_id(manifest), prefix)
    base = pointer["manifest"].rsplit("/", 1)[0]
    for name, payload in content.items():
        s3.put_object(Bucket=bucket, Key=f"{base}/{name}", Body=payload)
    put_json(s3, bucket, pointer["manifest"], manifest)
    # Avoid superseded build work. The snapshot pointer is the serving release
    # boundary; a later model-head advance alone does not mutate this release.
    for position, expected, _ in build.model_generations:
        _, actual = load_manifest_snapshot(s3, bucket, prefix, position)
        if actual != expected:
            raise RuntimeError(f"{position} model advanced during serving cache construction")
    condition = {"IfMatch": build.pointer_etag} if build.pointer_etag else {"IfNoneMatch": "*"}
    before_publish(pointer)
    put_json(s3, bucket, f"{prefix}/predictions_cache/current.json", pointer, **condition)
    return pointer


def is_invalidated(directory, generation):
    """A generation revocation survives worker replacement and pointer advances."""
    if not _is_digest(generation):
        raise ValueError("Invalid serving snapshot generation")
    return (Path(directory) / "invalidated" / generation).exists()


def invalidate_generation(directory, generation):
    if not _is_digest(generation):
        raise ValueError("Invalid serving snapshot generation")
    target = Path(directory) / "invalidated"
    target.mkdir(parents=True, exist_ok=True)
    (target / generation).touch()


def _local_manifest(root, generation=None):
    if generation is None:
        pointer = root / "current.json"
        if not pointer.exists():
            return root, None
        generation = _generation(json.loads(pointer.read_bytes()))
    if is_invalidated(root, generation):
        raise ValueError("Serving snapshot generation was invalidated")
    directory = root / "generations" / generation
    manifest = json.loads((directory / "manifest.json").read_bytes())
    _validate_manifest(manifest, generation)
    return directory, manifest


def active_directory(directory) -> Path:
    return _local_manifest(Path(directory))[0]


def read_generation(directory, generation=None, *, expected_dataset_id=None):
    """Capture and verify bytes once; callers must deserialize these exact bytes."""
    selected, files, _ = read_generation_with_etag(
        directory, generation, expected_dataset_id=expected_dataset_id
    )
    return selected, files


def read_generation_with_etag(directory, generation=None, *, expected_dataset_id=None):
    """Return the browser payload digest verified against these exact captured bytes."""
    root = Path(directory)
    selected, manifest = _local_manifest(root, generation)
    if manifest is None:
        raise ValueError("No committed serving snapshot generation")
    _check_dataset(manifest, expected_dataset_id)
    files = {}
    for name in FILES:
        payload = (selected / name).read_bytes()
        validate_payload(name, payload, manifest["files"][name])
        files[name] = payload
    if is_invalidated(root, selected.name):
        raise ValueError("Serving snapshot generation was invalidated during read")
    return selected, files, manifest["files"]["snapshot.json"]["sha256"]


def _install_generation(root, pointer, manifest, files):
    root = Path(root)
    generation = pointer["generation"]
    if is_invalidated(root, generation):
        raise ValueError("Cannot install an invalidated serving snapshot generation")
    parent = root / "generations"
    parent.mkdir(parents=True, exist_ok=True)
    final = parent / generation
    stage = Path(tempfile.mkdtemp(prefix=".snapshot-", dir=parent))
    temporary = None
    try:
        for name in FILES:
            validate_payload(name, files[name], manifest["files"][name])
            (stage / name).write_bytes(files[name])
        (stage / "manifest.json").write_bytes(canonical_bytes(manifest))
        try:
            os.rename(stage, final)
        except OSError:
            if not final.is_dir():
                raise
        # An existing directory (including a concurrent identical install) is
        # trusted only after verifying all its actual bytes, not just its name.
        read_generation(root, generation)
        fd, temporary = tempfile.mkstemp(prefix=".current-", dir=root)
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_bytes(pointer))
        if is_invalidated(root, generation):
            raise ValueError("Serving snapshot generation was invalidated before publication")
        os.replace(temporary, root / "current.json")
    finally:
        shutil.rmtree(stage, ignore_errors=True)
        if temporary is not None:
            Path(temporary).unlink(missing_ok=True)
    return final


def publish_local(directory, files):
    """Commit one complete local computation without granting remote publication."""
    build = SnapshotBuild(
        None, (), os.environ.get("FF_BUILD_PLAN_ID"), os.environ.get("FF_DATASET_ID")
    )
    manifest = _manifest(files, build)
    return _install_generation(directory, _pointer(content_id(manifest), "models"), manifest, files)


class SnapshotPoll:
    """Change detection for one background downloader. Never supply data to readers.

    Readers, deployments, boot and pointer changes still verify every payload.
    On repeated polls use only a stable, previously checked local inventory.
    """

    def __init__(self):
        self._verified = None
        self._expires = 0.0

    @staticmethod
    def _inventory(directory):
        if os.name != "posix":  # Windows ctime can be the creation time.
            return None
        # Avoid authorizing a later change in the same filesystem timestamp tick.
        cutoff = time_ns() - 1_000_000_000
        identity = []
        for name in FILES:
            info = (directory / name).lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_ctime_ns >= cutoff or not info.st_ino:
                return None
            identity.append(
                (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            )
        return directory, identity

    def check(self, root, generation, expected_dataset_id):
        directory, manifest = _local_manifest(root, generation)
        if expected_dataset_id is not None and manifest.get("dataset_id") != expected_dataset_id:
            raise ValueError("Serving snapshot belongs to a different data release")
        # The remote manifest has already been checked against the data pin.
        # The local one must hash to the exact same generation, even on a hit.
        before = self._inventory(directory)
        if before is None or before != self._verified or monotonic() >= self._expires:
            self._verified = None
            read_generation(root, generation, expected_dataset_id=expected_dataset_id)
            if before is not None:
                if before != self._inventory(directory):
                    raise ValueError("Serving snapshot changed during poll")
                self._verified = before
                # A periodic full scan also catches storage damage that does
                # not alter file metadata. All readers verify on every access.
                self._expires = monotonic() + 600
        if is_invalidated(root, generation):
            raise ValueError("Serving snapshot generation was invalidated during poll")


def sync(
    s3,
    bucket,
    directory,
    prefix="models",
    *,
    expected_dataset_id=None,
    pinned_generation=None,
    poll: SnapshotPoll | None = None,
):
    """Return None only for pre-generation buckets; other failures retain old data."""
    pointer, etag = _current_pointer(s3, bucket, prefix)
    if pointer is None and etag is None and pinned_generation is None:
        return None
    manifest = _remote_manifest(s3, bucket, prefix, pointer) if etag is not None else None
    if pinned_generation is not None and (
        manifest is None or manifest.get("dataset_id") != expected_dataset_id
    ):
        if expected_dataset_id is None or not _is_digest(pinned_generation):
            raise ValueError("Serving snapshot fallback requires valid data and generation pins")
        pointer = _pointer(pinned_generation, prefix)
        manifest = _remote_manifest(s3, bucket, prefix, pointer)
    _check_dataset(manifest, expected_dataset_id)
    generation = pointer["generation"]
    current = Path(directory) / "current.json"
    try:
        installed = json.loads(current.read_bytes())
    except (OSError, ValueError):
        installed = None
    if installed == pointer:
        # The background downloader can skip a redundant scan of unchanged
        # files. Boot and explicit sync always inspect the complete generation.
        if poll is None:
            read_generation(directory, generation, expected_dataset_id=expected_dataset_id)
        else:
            poll.check(directory, generation, expected_dataset_id)
        return {"generation": generation, "files": len(FILES)}
    base = pointer["manifest"].rsplit("/", 1)[0]
    files = {
        name: s3.get_object(Bucket=bucket, Key=f"{base}/{name}")["Body"].read() for name in FILES
    }
    _install_generation(directory, pointer, manifest, files)
    return {"generation": generation, "files": len(FILES)}


def main():
    """Deployment readiness gate using the already configured AWS CLI."""
    import argparse
    import time

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["wait"])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bucket")
    source.add_argument("--task-definition", type=Path)
    parser.add_argument("--prefix")
    parser.add_argument("--bind-data", action="store_true")
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    if args.bind_data and args.task_definition is None:
        parser.error("--bind-data requires --task-definition")
    if args.task_definition:
        if args.prefix is not None:
            parser.error("--prefix cannot override the rendered task definition")
        from src.artifacts.deployment import serving_coordinates

        args.bucket, args.prefix = serving_coordinates(json.loads(args.task_definition.read_text()))
    elif args.prefix is None:
        args.prefix = "models"
    deadline = time.monotonic() + args.timeout
    s3 = AwsS3()
    while True:
        try:
            pointer, manifest = verify_remote(s3, args.bucket, args.prefix)
            generation = pointer["generation"]
            if args.bind_data:
                from src.artifacts.deployment import bind_data_release
                from src.data.release import data_producer_hashes, producer_fingerprint

                release_id, producer = verify_data_release(
                    s3,
                    args.bucket,
                    manifest,
                    expected_producer=producer_fingerprint(data_producer_hashes(Path.cwd())),
                )
        except (ValueError, FileNotFoundError):
            # A missing/incompatible generation may be replaced while this
            # deployment waits. AWS authorization/transport errors propagate.
            pass
        else:
            if args.bind_data:
                task = bind_data_release(
                    json.loads(args.task_definition.read_text()),
                    release_id,
                    producer,
                    snapshot_generation=generation,
                )
                args.task_definition.write_text(json.dumps(task, indent=2) + "\n")
            print(f"Serving snapshot ready: {generation}")
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "No compatible published serving snapshot; keeping current deployment"
            )
        time.sleep(min(15, max(0, deadline - time.monotonic())))


if __name__ == "__main__":
    main()
