"""S3 staging helpers for pinned dependency-runtime execution bundles.

Lives in ``src.orchestration`` (outside ``src.packaging`` and numerical
pipelines) so ``src.packaging`` stays strictly pure-stdlib and editing bundle
staging never triggers a six-position model retrain.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.packaging.dependency_manifest import dependency_identity, sha256_file
from src.packaging.execution_bundle import (
    ApplicationManifest,
    bind_execution,
    collect_bundle_files,
    copy_builder_inputs,
    write_application_archive,
)


def load_images_lock(path: Path) -> dict[str, Any]:
    """Load and minimally validate ``infra/images.lock.json``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    runtime = data.get("dependency_runtime")
    if not isinstance(runtime, dict):
        raise ValueError(f"{path} must declare a dependency_runtime object")
    return runtime


def stage_bundle_to_s3(
    *,
    repo: Path,
    bucket: str,
    prefix: str,
    source_commit: str,
    image_digest: str,
    runtime_info_path: Path,
    entrypoint: tuple[str, ...] = ("python", "-m", "src.batch.train"),
    uv: str = "uv",
    s3_client: Any = None,
) -> dict[str, Any]:
    """Build an immutable application bundle and upload bundle + binding to S3."""
    with tempfile.TemporaryDirectory(prefix="ff-stage-bundle-") as temp:
        root = Path(temp)
        staged = root / "app"
        staged.mkdir()
        copy_builder_inputs(repo, staged)
        wheels_dir = staged / "wheels"
        subprocess.run(
            [uv, "build", "--offline", "--wheel", "--out-dir", str(wheels_dir), str(staged)],
            check=True,
        )
        wheels = list(wheels_dir.glob("fantasy_football_ml-*.whl"))
        if len(wheels) != 1:
            raise ValueError(f"expected 1 wheel under {wheels_dir}, found {len(wheels)}")
        runtime = json.loads(runtime_info_path.read_text(encoding="utf-8"))
        manifest = ApplicationManifest(
            source_commit=source_commit,
            runtime_compatibility_key=runtime["compatibility_key"],
            pyproject_sha256=sha256_file(staged / "pyproject.toml"),
            uv_lock_sha256=sha256_file(repo / "uv.lock") if (repo / "uv.lock").is_file() else "",
            wheel=wheels[0].relative_to(staged).as_posix(),
            files=collect_bundle_files(staged),
        )
        bundle_path = root / "application.tar.gz"
        write_application_archive(bundle_path, staged, manifest)
        clean_prefix = prefix.strip("/")
        bundle_key = f"{clean_prefix}/{source_commit}/application.tar.gz"
        binding_key = f"{clean_prefix}/{source_commit}/execution.json"
        bundle_uri = f"s3://{bucket}/{bundle_key}"
        binding = bind_execution(
            runtime_info_path,
            bundle_path,
            image_digest=image_digest,
            entrypoint=entrypoint,
            bundle_uri=bundle_uri,
        )
        binding_bytes = (json.dumps(binding, sort_keys=True, indent=2) + "\n").encode("utf-8")
        if s3_client is not None:
            client = s3_client
        else:
            import boto3

            client = boto3.client("s3")
        client.upload_file(str(bundle_path), bucket, bundle_key)
        client.put_object(
            Bucket=bucket,
            Key=binding_key,
            Body=binding_bytes,
            ContentType="application/json",
        )
        return {
            "bundle_uri": bundle_uri,
            "binding_uri": f"s3://{bucket}/{binding_key}",
            "binding_digest": binding["digest"],
            "source_commit": source_commit,
            "image_digest": image_digest,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--lock", type=Path, default=Path("infra/images.lock.json"))
    parser.add_argument("--check-lock", action="store_true")
    args = parser.parse_args(argv)
    runtime = load_images_lock(args.repo / args.lock if not args.lock.is_absolute() else args.lock)
    identity = dependency_identity(args.repo, runtime.get("inputs", {}), profile="cuda")
    if args.check_lock:
        locked_key = runtime.get("compatibility_key", "")
        if locked_key and locked_key != identity["compatibility_key"]:
            raise SystemExit(
                f"images.lock.json compatibility_key {locked_key} differs from current "
                f"repo {identity['compatibility_key']}"
            )
    print(
        json.dumps({"compatibility_key": identity["compatibility_key"], "lock": runtime}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
