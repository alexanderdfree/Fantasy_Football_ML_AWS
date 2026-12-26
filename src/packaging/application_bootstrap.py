"""Verify and activate an immutable application bundle before running training.

Copied into ``src/batch/Dockerfile.runtime`` at ``/opt/ff/application_bootstrap.py``
and executed via ``python -I``. Pure stdlib (only lazily imports ``boto3`` when
materializing ``s3://`` URIs) so it stays decoupled from application code.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import venv
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

_MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024
_GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _materialize(reference: str, target: Path, *, base: Path, expected: str | None = None) -> Path:
    parsed = urlsplit(reference)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    os.close(fd)
    temp_path = Path(tmp_name)
    try:
        if parsed.scheme == "s3":
            if not parsed.netloc or not parsed.path.lstrip("/") or parsed.query or parsed.fragment:
                raise ValueError("invalid S3 application reference")
            import boto3

            region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
            client = boto3.client("s3", region_name=region)
            client.download_file(parsed.netloc, parsed.path.lstrip("/"), str(temp_path))
        elif parsed.scheme:
            raise ValueError("application references support only local paths or s3:// URIs")
        else:
            source = Path(reference)
            source = source if source.is_absolute() else base / source
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"application reference is missing or unsafe: {reference}")
            shutil.copyfile(source, temp_path)
        if expected is not None and _sha256_file(temp_path) != expected:
            raise ValueError("immutable application reference SHA-256 differs")
        os.replace(temp_path, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temp_path.unlink(missing_ok=True)
        raise
    return target


def _verify_runtime(runtime_path: Path, expected_key: str) -> dict[str, Any]:
    info = json.loads(runtime_path.read_bytes())
    if info.get("kind") != "ff_dependency_runtime":
        raise ValueError("unsupported dependency runtime identity")
    computed = _canonical_hash({k: v for k, v in info.items() if k != "compatibility_key"})
    if info.get("compatibility_key") != computed:
        raise ValueError("dependency runtime identity is corrupt")
    if info["compatibility_key"] != expected_key:
        raise ValueError("dependency runtime compatibility key differs from execution binding")
    return info


def _unpack_and_verify(archive_path: Path, root: Path, binding: dict[str, Any]) -> dict[str, Any]:
    with tarfile.open(archive_path, "r:gz") as archive:
        entries = archive.getmembers()
        names = [item.name for item in entries]
        if len(names) != len(set(names)) or any(not item.isfile() for item in entries):
            raise ValueError("application archive contains duplicate or non-file members")
        if names.count("manifest.json") != 1:
            raise ValueError("application archive lacks a unique manifest.json")
        if sum(item.size for item in entries) > _MAX_ARCHIVE_BYTES:
            raise ValueError("application archive exceeds 512 MiB size limit")
        manifest_entry = next(item for item in entries if item.name == "manifest.json")
        if manifest_entry.size > _MAX_MANIFEST_BYTES:
            raise ValueError("application manifest exceeds size limit")
        stream = archive.extractfile(manifest_entry)
        if stream is None:
            raise ValueError("unreadable manifest.json in application archive")
        manifest_bytes = stream.read()
        manifest = json.loads(manifest_bytes)
        application = binding["application"]
        if _canonical_hash(manifest) != application["manifest_sha256"]:
            raise ValueError("application manifest hash differs from execution binding")
        if (
            manifest.get("kind") != "ff_application_bundle"
            or _canonical_hash(manifest["files"]) != application["inventory_sha256"]
        ):
            raise ValueError("application manifest inventory differs from execution binding")
        if set(names) != {"manifest.json", *manifest["files"]}:
            raise ValueError("application archive members differ from manifest inventory")
        source_commit = manifest.get("source_commit", "")
        if (
            not _GIT_SHA_RE.fullmatch(source_commit)
            or source_commit != application["source_commit"]
        ):
            raise ValueError("application source_commit differs from execution binding")
        wheel = manifest["wheel"]
        if (
            not wheel.startswith("wheels/")
            or manifest["files"][wheel]["sha256"] != application["wheel_sha256"]
        ):
            raise ValueError("application wheel differs from execution binding")

        for entry in entries:
            if entry.name == "manifest.json":
                continue
            expected = manifest["files"][entry.name]
            relative = PurePosixPath(entry.name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or "\\" in entry.name
                or relative.as_posix() != entry.name
                or entry.name in {".", ".training-source-sha"}
            ):
                raise ValueError(f"unsafe application archive member: {entry.name!r}")
            if entry.size != expected["size"]:
                raise ValueError(f"application member size differs: {entry.name}")
            member_stream = archive.extractfile(entry)
            if member_stream is None:
                raise ValueError(f"unreadable archive member: {entry.name}")
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            size = 0
            with member_stream, target.open("xb") as output:
                while chunk := member_stream.read(1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            if size != expected["size"] or digest.hexdigest() != expected["sha256"]:
                raise ValueError(f"application member SHA-256 differs: {entry.name}")
            target.chmod(0o444)
        (root / ".training-source-sha").write_text(source_commit + "\n", encoding="utf-8")
    return manifest


def prepare_application(
    binding_reference: str,
    *,
    expected_digest: str,
    staging_parent: Path | None = None,
    uv: str = "uv",
    command: list[str] | None = None,
) -> tuple[Path, dict[str, str]]:
    """Stage, verify, and install a bound source bundle against the runtime image."""
    staging = Path(tempfile.mkdtemp(prefix="ff-execution-", dir=staging_parent))
    try:
        declared_path = Path(binding_reference)
        base = (
            declared_path.resolve().parent if not urlsplit(binding_reference).scheme else Path.cwd()
        )
        binding_file = _materialize(binding_reference, staging / "execution.json", base=Path.cwd())
        binding = json.loads(binding_file.read_bytes())
        if binding.get("kind") != "ff_execution_binding":
            raise ValueError("unsupported execution binding kind")
        identity = {
            "kind": binding["kind"],
            "runtime": binding["runtime"],
            "application": {k: v for k, v in binding["application"].items() if k != "path"},
            "entrypoint": binding["entrypoint"],
        }
        if _canonical_hash(identity) != expected_digest:
            raise ValueError("execution binding identity differs from expected digest")
        image_digest_env = os.environ.get("FF_IMAGE_DIGEST", "").strip()
        if image_digest_env and image_digest_env != binding["runtime"]["image_digest"]:
            raise ValueError("container FF_IMAGE_DIGEST differs from execution binding")
        entrypoint = binding.get("entrypoint")
        if (
            not isinstance(entrypoint, list)
            or not entrypoint
            or any(not isinstance(item, str) or not item or "\x00" in item for item in entrypoint)
            or (command is not None and command != entrypoint)
        ):
            raise ValueError("requested command differs from bound execution entrypoint")

        runtime_path = Path(
            os.environ.get("FF_DEPENDENCY_RUNTIME_INFO", "/opt/ff/RUNTIME_INFO.json")
        )
        _verify_runtime(runtime_path, binding["runtime"]["compatibility_key"])

        application = binding["application"]
        archive = _materialize(
            application["path"],
            staging / "application.tar.gz",
            base=base,
            expected=application["sha256"],
        )
        app_root = staging / "application"
        app_root.mkdir()
        manifest = _unpack_and_verify(archive, app_root, binding)

        overlay = staging / "overlay"
        venv.EnvBuilder(with_pip=False, symlinks=os.name != "nt").create(overlay)
        scripts_dir = overlay / ("Scripts" if os.name == "nt" else "bin")
        python = scripts_dir / ("python.exe" if os.name == "nt" else "python")
        subprocess.run(
            [
                uv,
                "pip",
                "install",
                "--offline",
                "--no-deps",
                "--python",
                str(python),
                str(app_root / manifest["wheel"]),
            ],
            env={**os.environ, "UV_PYTHON_DOWNLOADS": "never", "UV_LINK_MODE": "copy"},
            check=True,
        )
        purelib = Path(
            sysconfig.get_path("purelib", vars={"base": str(overlay), "platbase": str(overlay)})
        )
        dependency_site = sysconfig.get_path("purelib")
        (purelib / "00_ff_source.pth").write_text(
            f"import sys; sys.path.insert(0, {str(app_root)!r})\n", encoding="utf-8"
        )
        (purelib / "99_ff_dependencies.pth").write_text(
            f"import site, sys; site.addsitedir({dependency_site!r}); "
            f"sys.path.insert(0, {str(app_root)!r})\n",
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "FF_EXECUTION_BINDING": str(binding_file),
            "FF_APPLICATION_ROOT": str(app_root),
            "FF_APPLICATION_PYTHON": str(python),
            "FF_TRAIN_GIT_SHA": manifest["source_commit"],
            "PYTHONPATH": os.pathsep.join((str(app_root), str(purelib))),
            "PATH": os.pathsep.join((str(scripts_dir), os.environ.get("PATH", ""))),
            "UV_NO_SYNC": "1",
        }
        return staging, env
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", required=True)
    parser.add_argument("--binding-digest", required=True)
    parser.add_argument("--staging-parent", type=Path)
    parser.add_argument("--uv", default="uv")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    _, env = prepare_application(
        args.binding,
        expected_digest=args.binding_digest,
        staging_parent=args.staging_parent,
        uv=args.uv,
        command=command or None,
    )
    if not command:
        command = json.loads(Path(env["FF_EXECUTION_BINDING"]).read_bytes())["entrypoint"]
    if command[0] in {"python", "python3", sys.executable}:
        command[0] = env["FF_APPLICATION_PYTHON"]
    os.chdir(env["FF_APPLICATION_ROOT"])
    os.execvpe(command[0], command, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
