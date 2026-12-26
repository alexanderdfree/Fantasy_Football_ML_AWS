"""Partition an installed virtualenv into disjoint, cache-stable runtime layers.

Only file placement changes. Symlinks, executable modes, and installed bytes are
preserved. Files are copied by default rather than hardlinked so overlayfs
container builds avoid expensive per-file copy-up overhead.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import time
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

LAYER_NAMES = ("nvidia", "torch", "triton", "remainder")
LINK_MODES = ("copy", "link")


def layer_for(relative: Path) -> str:
    """Assign a site-packages relative path to its disjoint dependency layer."""
    parts = relative.parts
    if len(parts) >= 4 and parts[0] == "lib" and parts[2] == "site-packages":
        name = parts[3]
        for group in LAYER_NAMES[:-1]:
            if name == group or name.startswith(group + ".") or name.startswith(group + "-"):
                return group
    return "remainder"


def _resolve_workers(requested: str | int) -> int:
    cpus = os.cpu_count() or 2
    if isinstance(requested, int):
        return max(1, min(requested, 16))
    text = str(requested).strip()
    if text == "auto":
        return max(1, min(cpus, 8))
    if text.isdigit() and int(text) >= 1:
        return max(1, min(int(text), 16))
    raise ValueError(f"workers must be 'auto' or a positive integer, got {requested!r}")


def partition_venv(
    source: Path,
    destination: Path,
    *,
    workers: str | int = "auto",
    link_mode: str = "copy",
) -> dict[str, int | float | str]:
    """Stream bounded file work into disjoint layers and drain all workers."""
    if link_mode not in LINK_MODES:
        raise ValueError(f"link mode must be one of {', '.join(LINK_MODES)}")
    started = time.monotonic()
    source, destination = source.resolve(), destination.resolve()
    if not source.is_dir() or destination.exists() or destination.is_relative_to(source):
        raise ValueError("virtualenv layers need a fresh destination outside the source")
    width = _resolve_workers(workers)
    destination.mkdir(parents=True)
    for group in LAYER_NAMES:
        (destination / group).mkdir()

    def members() -> Iterator[tuple[Path, Path]]:
        for directory, dirs, files in os.walk(source, followlinks=False):
            current = Path(directory)
            dirs.sort()
            names = [
                *dirs,
                *sorted(files, key=lambda name: (-(current / name).lstat().st_size, name)),
            ]
            for name in names:
                path = current / name
                relative = path.relative_to(source)
                target = destination / layer_for(relative) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if path.is_dir() and not path.is_symlink():
                    target.mkdir(exist_ok=True)
                    shutil.copystat(path, target, follow_symlinks=False)
                else:
                    yield path, target

    def place(member: tuple[Path, Path]) -> None:
        path, target = member
        if path.is_symlink():
            target.symlink_to(os.readlink(path), target_is_directory=path.is_dir())
        elif link_mode == "link":
            try:
                os.link(path, target)
            except OSError:
                shutil.copy2(path, target)
        else:
            shutil.copy2(path, target)

    count = 0
    if width == 1:
        for member in members():
            place(member)
            count += 1
    else:
        with ThreadPoolExecutor(max_workers=width, thread_name_prefix="venv-layers") as pool:
            remaining = members()
            pending = {pool.submit(place, member) for member in itertools.islice(remaining, width)}
            try:
                while pending:
                    complete, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in complete:
                        future.result()
                        count += 1
                    for member in itertools.islice(remaining, len(complete)):
                        pending.add(pool.submit(place, member))
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
    return {
        "workers": width,
        "requested_workers": str(workers),
        "link_mode": link_mode,
        "files": count,
        "seconds": round(time.monotonic() - started, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--workers", default="auto")
    parser.add_argument("--link-mode", choices=LINK_MODES, default="copy")
    args = parser.parse_args(argv)
    summary = partition_venv(
        args.source, args.destination, workers=args.workers, link_mode=args.link_mode
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
