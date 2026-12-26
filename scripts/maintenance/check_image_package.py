#!/usr/bin/env python3
"""Build, relocate, and bootstrap-test the application wheel offline.

Honors ``src/batch/Dockerfile.train.dockerignore`` without Docker, CUDA, or
network access. Catches missing package metadata, broken console entry points,
or broken bundle bootstrap contracts before any container build runs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.packaging.dependency_manifest import dependency_identity, sha256_file  # noqa: E402
from src.packaging.execution_bundle import (  # noqa: E402
    ApplicationManifest,
    bind_execution,
    collect_bundle_files,
    copy_builder_inputs,
    write_application_archive,
)


def _build_wheel_offline(project: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from setuptools.build_meta import build_wheel; build_wheel(sys.argv[1])",
            str(out_dir),
        ],
        cwd=project,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    wheels = list(out_dir.glob("fantasy_football_ml-*.whl"))
    if len(wheels) != 1:
        raise ValueError(f"expected exactly 1 wheel under {out_dir}, found {len(wheels)}")
    return wheels[0]


def check_application_layer(uv: str, wheel: Path, root: Path, project: Path) -> None:
    """Exercise offline --no-deps prefix install and relocation of the wheel."""
    layer = root / "application-layer"
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--offline",
            "--no-deps",
            "--python",
            sys.executable,
            "--prefix",
            str(layer),
            str(wheel),
        ],
        env={**os.environ, "UV_PYTHON_DOWNLOADS": "never", "UV_LINK_MODE": "copy"},
        check=True,
        capture_output=True,
        text=True,
    )
    runtime = root / "runtime" / ".venv"
    shutil.copytree(layer, runtime)
    purelib = Path(
        sysconfig.get_path("purelib", vars={"base": str(runtime), "platbase": str(runtime)})
    )
    scripts_dir = runtime / ("Scripts" if os.name == "nt" else "bin")
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join((str(project), str(purelib))),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for cli in ("ff-scope", "ff-dependencies"):
        executable = scripts_dir / (f"{cli}.exe" if os.name == "nt" else cli)
        result = subprocess.run(
            [str(executable), "--help"],
            cwd=root / "runtime",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0 or "usage:" not in result.stdout.lower():
            raise ValueError(f"relocated {cli} --help failed: {result.stderr[-1500:]}")


def check_bootstrap_overlay(uv: str, wheel: Path, root: Path, repo: Path, project: Path) -> None:
    """Exercise ``application_bootstrap.py`` end-to-end under ``python -I``."""
    runtime = dependency_identity(
        repo,
        {"purpose": "offline-packaging-check"},
        profile="cuda",
    )
    runtime_path = root / "runtime-info.json"
    runtime_path.write_text(json.dumps(runtime, sort_keys=True), encoding="utf-8")
    manifest = ApplicationManifest(
        source_commit="0" * 40,
        runtime_compatibility_key=runtime["compatibility_key"],
        pyproject_sha256=sha256_file(project / "pyproject.toml"),
        uv_lock_sha256=sha256_file(repo / "uv.lock") if (repo / "uv.lock").is_file() else "",
        wheel=wheel.relative_to(project).as_posix(),
        files=collect_bundle_files(project),
    )
    bundle = root / "application.tar.gz"
    write_application_archive(bundle, project, manifest)
    binding = bind_execution(
        runtime_path,
        bundle,
        image_digest="sha256:" + "0" * 64,
        entrypoint=("python", "-m", "src.scripts.scope_positions", "--help"),
    )
    binding_path = root / "execution.json"
    binding_path.write_text(json.dumps(binding, sort_keys=True), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            str(project / "src/packaging/application_bootstrap.py"),
            "--binding",
            str(binding_path),
            "--binding-digest",
            binding["digest"],
            "--staging-parent",
            str(root),
            "--uv",
            uv,
        ],
        env={
            **os.environ,
            "FF_DEPENDENCY_RUNTIME_INFO": str(runtime_path),
            "FF_IMAGE_DIGEST": binding["runtime"]["image_digest"],
        },
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0 or "--mode" not in result.stdout:
        raise ValueError(
            f"bound application bootstrap failed (rc={result.returncode}): {result.stderr[-2000:]}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--uv", default="uv")
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    with tempfile.TemporaryDirectory(prefix="ff-image-package-") as temporary:
        root = Path(temporary)
        project = root / "app"
        project.mkdir()
        try:
            count = copy_builder_inputs(repo, project)
            wheel = _build_wheel_offline(project, project / "wheels")
            check_application_layer(args.uv, wheel, root, project)
            check_bootstrap_overlay(args.uv, wheel, root, repo, project)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            detail = exc.stderr if isinstance(exc, subprocess.CalledProcessError) else str(exc)
            parser.exit(1, f"Docker package inputs check failed: {detail}\n")
        print(
            "Docker package inputs: offline wheel build, application relocation, "
            f"and bound bootstrap passed ({count} copied files)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
