"""Immutable application bundles over pinned dependency-runtime images.

Pure stdlib module inside ``src.packaging`` (no runtime or transport imports).
Handles `.dockerignore`-filtered input staging, deterministic ``application.tar.gz``
packing with per-file SHA-256 verification metadata, and self-hashed execution
bindings consumed by ``src.packaging.application_bootstrap``.
"""

from __future__ import annotations

import argparse
import fnmatch
import gzip
import io
import json
import re
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from src.packaging.dependency_manifest import (
    canonical_hash,
    sha256_file,
    validate_dependency_identity,
)

APPLICATION_BUNDLE_KIND = "ff_application_bundle"
EXECUTION_BINDING_KIND = "ff_execution_binding"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_MAX_BUNDLE_BYTES = 512 * 1024 * 1024


def _parse_dockerignore(ignore_file: Path) -> list[tuple[bool, str]]:
    rules: list[tuple[bool, str]] = []
    if not ignore_file.is_file():
        return rules
    for raw in ignore_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line[1:].strip() if negated else line
        pattern = pattern.lstrip("/")
        if pattern:
            rules.append((negated, pattern))
    return rules


def _pattern_matches(rel_posix: str, pattern: str) -> bool:
    clean = pattern.rstrip("/")
    parts = rel_posix.split("/")
    if clean == "**":
        return True
    if clean.endswith("/**"):
        prefix = clean[:-3]
        return rel_posix == prefix or rel_posix.startswith(prefix + "/")
    if "**/" in clean:
        sub = clean.replace("**/", "")
        if fnmatch.fnmatchcase(rel_posix, sub):
            return True
        return any(fnmatch.fnmatchcase("/".join(parts[idx:]), sub) for idx in range(len(parts)))
    if "/" not in clean:
        return any(fnmatch.fnmatchcase(part, clean) for part in parts)
    return fnmatch.fnmatchcase(rel_posix, clean) or rel_posix.startswith(clean + "/")


def is_ignored(rel_posix: str, rules: list[tuple[bool, str]]) -> bool:
    ignored = False
    for negated, pattern in rules:
        if _pattern_matches(rel_posix, pattern):
            ignored = not negated
    return ignored


def copy_builder_inputs(
    repo: Path,
    destination: Path,
    *,
    ignore_file: Path | None = None,
) -> int:
    """Copy Docker-visible training inputs from ``repo`` into ``destination``."""
    repo = repo.resolve()
    destination = destination.resolve()
    if ignore_file is None:
        candidate = repo / "src/batch/Dockerfile.train.dockerignore"
        ignore_file = candidate if candidate.is_file() else repo / ".dockerignore"
    rules = _parse_dockerignore(ignore_file)
    copied = 0
    for path in sorted(repo.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(repo)
        if ".git" in rel.parts or ".venv" in rel.parts or ".claude" in rel.parts:
            continue
        rel_posix = rel.as_posix()
        if is_ignored(rel_posix, rules):
            continue
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        copied += 1
    if copied == 0:
        raise ValueError(f"no builder inputs matched under {repo}")
    return copied


@dataclass(frozen=True)
class BundleFile:
    sha256: str
    size: int

    def to_dict(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "size": self.size}


@dataclass(frozen=True)
class ApplicationManifest:
    source_commit: str
    runtime_compatibility_key: str
    pyproject_sha256: str
    wheel: str
    files: dict[str, BundleFile]
    uv_lock_sha256: str = ""
    dirty: bool = False

    def __post_init__(self) -> None:
        if not _GIT_SHA_RE.fullmatch(self.source_commit):
            raise ValueError(f"invalid source_commit: {self.source_commit!r}")
        if not _SHA256_RE.fullmatch(self.runtime_compatibility_key):
            raise ValueError("invalid runtime_compatibility_key")
        if not _SHA256_RE.fullmatch(self.pyproject_sha256):
            raise ValueError("invalid pyproject_sha256")
        if self.uv_lock_sha256 and not _SHA256_RE.fullmatch(self.uv_lock_sha256):
            raise ValueError("invalid uv_lock_sha256")
        if not self.wheel.startswith("wheels/") or self.wheel not in self.files:
            raise ValueError(f"wheel {self.wheel!r} must exist under wheels/ in files")
        if not self.files:
            raise ValueError("application manifest files cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": APPLICATION_BUNDLE_KIND,
            "source_commit": self.source_commit,
            "runtime_compatibility_key": self.runtime_compatibility_key,
            "pyproject_sha256": self.pyproject_sha256,
            "wheel": self.wheel,
            "files": {name: item.to_dict() for name, item in sorted(self.files.items())},
        }
        if self.uv_lock_sha256:
            payload["uv_lock_sha256"] = self.uv_lock_sha256
        if self.dirty:
            payload["dirty"] = True
        return payload

    def canonical_bytes(self) -> bytes:
        return json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")


def collect_bundle_files(project: Path) -> dict[str, BundleFile]:
    """Inventory all regular non-bytecode files inside a staged project directory."""
    files: dict[str, BundleFile] = {}
    for path in sorted(project.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        rel = path.relative_to(project)
        if "__pycache__" in rel.parts or path.suffix == ".pyc":
            continue
        rel_posix = rel.as_posix()
        files[rel_posix] = BundleFile(sha256=sha256_file(path), size=path.stat().st_size)
    return files


def write_application_archive(
    archive_path: Path,
    project: Path,
    manifest: ApplicationManifest,
) -> dict[str, str]:
    """Write a deterministic gzipped tar bundle containing ``manifest.json`` and files."""
    manifest_bytes = manifest.canonical_bytes()
    manifest_sha256 = canonical_hash(manifest.to_dict())
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    total_size = len(manifest_bytes)
    with (
        archive_path.open("wb") as raw_out,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar,
    ):
        m_info = tarfile.TarInfo(name="manifest.json")
        m_info.size = len(manifest_bytes)
        m_info.mtime = 0
        m_info.uid = 0
        m_info.gid = 0
        m_info.uname = ""
        m_info.gname = ""
        m_info.mode = 0o444
        tar.addfile(m_info, io.BytesIO(manifest_bytes))

        for name in sorted(manifest.files):
            rel = PurePosixPath(name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe bundle path: {name!r}")
            source = project / rel
            expected = manifest.files[name]
            data = source.read_bytes()
            if len(data) != expected.size:
                raise ValueError(f"bundle file size changed while packing: {name}")
            total_size += len(data)
            if total_size > _MAX_BUNDLE_BYTES:
                raise ValueError("application bundle exceeds 512 MiB limit")
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            info.mtime = 0
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mode = 0o444
            tar.addfile(info, io.BytesIO(data))

    return {
        "archive_sha256": sha256_file(archive_path),
        "manifest_sha256": manifest_sha256,
        "inventory_sha256": canonical_hash(
            {name: item.to_dict() for name, item in sorted(manifest.files.items())}
        ),
        "wheel_sha256": manifest.files[manifest.wheel].sha256,
    }


def bind_execution(
    runtime_info_path: Path,
    bundle_path: Path,
    *,
    image_digest: str,
    entrypoint: tuple[str, ...],
    repository: str = "ff-training-pinned",
    bundle_uri: str | None = None,
) -> dict[str, Any]:
    """Create a self-hashed execution binding pairing a runtime image and source bundle."""
    if not _DIGEST_RE.fullmatch(image_digest):
        raise ValueError(f"image_digest must be sha256:<64 hex>, got {image_digest!r}")
    if not entrypoint or any(not item or "\x00" in item for item in entrypoint):
        raise ValueError("execution entrypoint contains an empty or unsafe argument")
    runtime = validate_dependency_identity(json.loads(runtime_info_path.read_text("utf-8")))
    with tarfile.open(bundle_path, "r:gz") as tar:
        member = tar.getmember("manifest.json")
        stream = tar.extractfile(member)
        if stream is None:
            raise ValueError("application bundle missing readable manifest.json")
        manifest_bytes = stream.read()
    manifest = json.loads(manifest_bytes)
    if manifest.get("kind") != APPLICATION_BUNDLE_KIND:
        raise ValueError("unsupported application manifest kind")
    if manifest.get("runtime_compatibility_key") != runtime["compatibility_key"]:
        raise ValueError("application bundle runtime_compatibility_key differs from runtime")
    wheel = manifest["wheel"]
    identity = {
        "kind": EXECUTION_BINDING_KIND,
        "runtime": {
            "image_digest": image_digest,
            "repository": repository,
            "compatibility_key": runtime["compatibility_key"],
            "profile": runtime["profile"],
        },
        "application": {
            "sha256": sha256_file(bundle_path),
            "manifest_sha256": canonical_hash(manifest),
            "inventory_sha256": canonical_hash(manifest["files"]),
            "source_commit": manifest["source_commit"],
            "wheel_sha256": manifest["files"][wheel]["sha256"],
        },
        "entrypoint": list(entrypoint),
    }
    digest = canonical_hash(identity)
    return {
        **identity,
        "application": {
            **identity["application"],
            "path": bundle_uri if bundle_uri is not None else str(bundle_path.resolve()),
        },
        "digest": digest,
    }


def binding_identity_digest(binding: dict[str, Any]) -> str:
    """Compute the canonical binding digest excluding mutable transport path and digest."""
    identity = {
        "kind": binding["kind"],
        "runtime": binding["runtime"],
        "application": {k: v for k, v in binding["application"].items() if k != "path"},
        "entrypoint": binding["entrypoint"],
    }
    return canonical_hash(identity)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-binding", type=Path, required=True)
    args = parser.parse_args(argv)
    payload = json.loads(args.verify_binding.read_text(encoding="utf-8"))
    if payload.get("kind") != EXECUTION_BINDING_KIND:
        parser.exit(1, "unsupported execution binding kind\n")
    expected = binding_identity_digest(payload)
    if payload.get("digest") != expected:
        parser.exit(1, f"binding digest mismatch: expected {expected}\n")
    print(f"execution binding verified: {expected}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
