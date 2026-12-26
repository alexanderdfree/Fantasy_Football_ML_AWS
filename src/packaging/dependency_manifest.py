"""Standalone dependency-runtime identity producer (standard library only).

Computes a deterministic compatibility key over dependency manifests, lockfile
semantics, runtime Dockerfile definition, and pinned base digests. Contains no
application source commit so the heavy CUDA runtime image only rebuilds when
dependencies or container runtime inputs change.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from pathlib import Path
from typing import Any

DEPENDENCY_RUNTIME_KIND = "ff_dependency_runtime"
_TRACKED_RUNTIME_FILES = (
    "pyproject.toml",
    "uv.lock",
    "src/batch/requirements.txt",
    "src/packaging/venv_layers.py",
)
_SUPPORTED_PROFILES = {
    "cuda": "src/batch/Dockerfile.runtime",
    "cpu": "src/batch/Dockerfile.runtime",
    "serving": "Dockerfile",
    "maintenance": "infra/maintenance/Dockerfile",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def dependency_file_hash(path: Path) -> str:
    """Hash dependency semantics without spurious churn from unrelated tool sections."""
    if path.name == "pyproject.toml":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        project = data.get("project", {})
        payload = {
            "build-system": data.get("build-system", {}),
            "project": {
                key: project[key]
                for key in ("requires-python", "dependencies", "optional-dependencies")
                if key in project
            },
            "dependency-groups": data.get("dependency-groups", {}),
            "tool.ffp.dependencies": data.get("tool", {}).get("ffp", {}).get("dependencies", {}),
            "tool.uv": data.get("tool", {}).get("uv", {}),
        }
        return canonical_hash(payload)
    if path.name == "uv.lock":
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for package in data.get("package", []):
            if package.get("name") == "fantasy-football-ml" and package.get("source") in (
                {"editable": "."},
                {"virtual": "."},
            ):
                package.pop("version", None)
        return canonical_hash(data)
    return sha256_file(path)


def dependency_identity(
    repo: Path,
    inputs: dict[str, str],
    *,
    profile: str = "cuda",
) -> dict[str, Any]:
    """Compute a reproducible runtime compatibility identity for ``repo``."""
    if profile not in _SUPPORTED_PROFILES:
        raise ValueError(f"unsupported dependency runtime profile: {profile!r}")
    definition_rel = _SUPPORTED_PROFILES[profile]
    definition_path = repo / definition_rel
    if not definition_path.is_file():
        raise FileNotFoundError(f"missing runtime definition: {definition_path}")
    bootstrap_path = repo / "src/packaging/application_bootstrap.py"
    producer_path = repo / "src/packaging/dependency_manifest.py"
    files = {
        name: dependency_file_hash(repo / name)
        for name in _TRACKED_RUNTIME_FILES
        if (repo / name).is_file()
    }
    for required in ("pyproject.toml", "src/batch/requirements.txt"):
        if required not in files:
            raise FileNotFoundError(f"missing required runtime dependency input: {required}")
    payload: dict[str, Any] = {
        "kind": DEPENDENCY_RUNTIME_KIND,
        "profile": profile,
        "definition": definition_rel,
        "definition_sha256": sha256_file(definition_path),
        "files": files,
        "bootstrap_sha256": sha256_file(bootstrap_path),
        "producer_sha256": sha256_file(producer_path),
        "inputs": dict(sorted(inputs.items())),
    }
    return {**payload, "compatibility_key": canonical_hash(payload)}


def validate_dependency_identity(value: dict[str, Any]) -> dict[str, Any]:
    """Verify the self-hash and required digests of a runtime identity record."""
    if value.get("kind") != DEPENDENCY_RUNTIME_KIND:
        raise ValueError("unsupported dependency runtime identity")
    expected = canonical_hash(
        {key: item for key, item in value.items() if key != "compatibility_key"}
    )
    if value.get("compatibility_key") != expected:
        raise ValueError("dependency runtime compatibility identity differs")
    if value.get("profile") not in _SUPPORTED_PROFILES:
        raise ValueError(f"unsupported dependency runtime profile: {value.get('profile')!r}")
    files = value.get("files")
    if not isinstance(files, dict):
        raise ValueError("dependency runtime lacks files map")
    for required in ("pyproject.toml", "src/batch/requirements.txt"):
        digest = files.get(required, "")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"dependency runtime lacks valid {required} digest")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=sorted(_SUPPORTED_PROFILES), default="cuda")
    parser.add_argument("--input", action="append", default=[])
    args = parser.parse_args(argv)
    inputs: dict[str, str] = {}
    for item in args.input:
        key, separator, value = item.partition("=")
        if not separator or not key or key in inputs:
            parser.error("--input requires unique NAME=VALUE entries")
        inputs[key] = value
    identity = dependency_identity(args.repo, inputs, profile=args.profile)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
