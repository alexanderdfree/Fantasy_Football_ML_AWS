"""Unit tests for stdlib runtime packaging, venv layer splitting, and bundle staging."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pytest

from src.orchestration import bundle_stage
from src.packaging import (
    application_bootstrap,
    dependency_manifest,
    execution_bundle,
    venv_layers,
)

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[2]


def test_venv_layers_partition_is_disjoint_and_preserves_symlinks(tmp_path: Path):
    assert venv_layers.layer_for(Path("lib/python3.15/site-packages/nvidia/cudnn.so")) == "nvidia"
    assert venv_layers.layer_for(Path("lib/python3.15/site-packages/torch/__init__.py")) == "torch"
    assert (
        venv_layers.layer_for(Path("lib/python3.15/site-packages/triton-3.0.dist-info/METADATA"))
        == "triton"
    )
    assert (
        venv_layers.layer_for(Path("lib/python3.15/site-packages/numpy/__init__.py")) == "remainder"
    )
    assert venv_layers.layer_for(Path("bin/python")) == "remainder"

    src = tmp_path / "venv"
    for rel, body in (
        ("bin/python", b"#!/bin/sh\n"),
        ("lib/python3.15/site-packages/nvidia/libfoo.so", b"nvidia-bytes"),
        ("lib/python3.15/site-packages/torch/core.py", b"torch-bytes"),
        ("lib/python3.15/site-packages/triton/jit.py", b"triton-bytes"),
        ("lib/python3.15/site-packages/pandas/io.py", b"pandas-bytes"),
    ):
        target = src / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
    (src / "bin/python3").symlink_to("python")

    dest = tmp_path / "layers"
    summary = venv_layers.partition_venv(src, dest, workers=2, link_mode="copy")
    assert summary["files"] == 6
    assert (
        dest / "nvidia/lib/python3.15/site-packages/nvidia/libfoo.so"
    ).read_bytes() == b"nvidia-bytes"
    assert (
        dest / "torch/lib/python3.15/site-packages/torch/core.py"
    ).read_bytes() == b"torch-bytes"
    assert (
        dest / "triton/lib/python3.15/site-packages/triton/jit.py"
    ).read_bytes() == b"triton-bytes"
    assert (
        dest / "remainder/lib/python3.15/site-packages/pandas/io.py"
    ).read_bytes() == b"pandas-bytes"
    assert (dest / "remainder/bin/python3").is_symlink()

    # Every non-directory file appears in exactly one layer.
    seen: list[str] = []
    for layer in venv_layers.LAYER_NAMES:
        layer_root = dest / layer
        for item in layer_root.rglob("*"):
            if item.is_file() or item.is_symlink():
                seen.append(item.relative_to(layer_root).as_posix())
    assert len(seen) == len(set(seen)) == 6


def test_dependency_identity_and_images_lock_validate():
    lock = bundle_stage.load_images_lock(REPO_ROOT / "infra/images.lock.json")
    identity = dependency_manifest.dependency_identity(
        REPO_ROOT, lock.get("inputs", {}), profile="cuda"
    )
    validated = dependency_manifest.validate_dependency_identity(identity)
    assert validated["compatibility_key"] == identity["compatibility_key"]

    tampered = {**identity, "profile": "cpu"}
    with pytest.raises(ValueError, match="identity differs"):
        dependency_manifest.validate_dependency_identity(tampered)


def test_execution_bundle_is_deterministic_and_verified_by_bootstrap(tmp_path: Path):
    # Check dockerignore negation rules.
    rules = [(False, "*.pyc"), (False, "data/"), (True, "data/keep.txt")]
    assert execution_bundle.is_ignored("src/a.pyc", rules)
    assert execution_bundle.is_ignored("data/big.parquet", rules)
    assert not execution_bundle.is_ignored("data/keep.txt", rules)

    runtime_info = dependency_manifest.dependency_identity(
        REPO_ROOT, {"cuda": "13.2"}, profile="cuda"
    )
    runtime_path = tmp_path / "RUNTIME_INFO.json"
    runtime_path.write_text(json.dumps(runtime_info, sort_keys=True), encoding="utf-8")

    staged = tmp_path / "staged"
    (staged / "src").mkdir(parents=True)
    (staged / "wheels").mkdir(parents=True)
    (staged / "pyproject.toml").write_text("[project]\nname = 'ff'\n", encoding="utf-8")
    (staged / "src/app.py").write_text("VALUE = 1\n", encoding="utf-8")
    (staged / "wheels/fantasy_football_ml-0.1.0-py3-none-any.whl").write_bytes(b"PK\x03\x04wheel")

    files = execution_bundle.collect_bundle_files(staged)
    manifest = execution_bundle.ApplicationManifest(
        source_commit="a" * 40,
        runtime_compatibility_key=runtime_info["compatibility_key"],
        pyproject_sha256=dependency_manifest.sha256_file(staged / "pyproject.toml"),
        wheel="wheels/fantasy_football_ml-0.1.0-py3-none-any.whl",
        files=files,
    )
    archive_a = tmp_path / "a.tar.gz"
    archive_b = tmp_path / "b.tar.gz"
    meta_a = execution_bundle.write_application_archive(archive_a, staged, manifest)
    meta_b = execution_bundle.write_application_archive(archive_b, staged, manifest)
    assert archive_a.read_bytes() == archive_b.read_bytes()
    assert meta_a == meta_b

    binding = execution_bundle.bind_execution(
        runtime_path,
        archive_a,
        image_digest="sha256:" + "1" * 64,
        entrypoint=("python", "-m", "src.batch.train"),
    )
    assert binding["digest"] == execution_bundle.binding_identity_digest(binding)

    # Bootstrap verification succeeds on clean runtime + archive.
    application_bootstrap._verify_runtime(runtime_path, runtime_info["compatibility_key"])
    unpacked = tmp_path / "unpacked"
    unpacked.mkdir()
    extracted_manifest = application_bootstrap._unpack_and_verify(archive_a, unpacked, binding)
    assert extracted_manifest["source_commit"] == "a" * 40
    assert (unpacked / ".training-source-sha").read_text(encoding="utf-8").strip() == "a" * 40

    # Tampered binding fails verification.
    bad_binding = {
        **binding,
        "application": {**binding["application"], "source_commit": "b" * 40},
    }
    bad_dir = tmp_path / "bad_unpacked"
    bad_dir.mkdir()
    with pytest.raises(ValueError, match="source_commit differs"):
        application_bootstrap._unpack_and_verify(archive_a, bad_dir, bad_binding)

    # Archive with path traversal is rejected even if listed in manifest.
    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(runtime_path, arcname="../escape.txt")
    with pytest.raises(ValueError, match="lacks a unique manifest.json"):
        application_bootstrap._unpack_and_verify(evil, bad_dir, binding)
