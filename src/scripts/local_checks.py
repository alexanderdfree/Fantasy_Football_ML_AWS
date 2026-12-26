"""Run fast feedback checks from the project root. Full pre-PR gates stay independent."""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path
from time import monotonic

from src.scripts.scope_positions import ALL_POSITIONS, ALL_TEST_SHARDS, compute_test_shards


def changed_files(base: str) -> set[str]:
    """Include both sides of renames and edits that cancel out across Git layers."""

    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args])

    ancestor = git("merge-base", "--", base, "HEAD").decode("ascii").strip()
    diff = ("diff", "--name-only", "-z", "--no-renames")
    changes = (
        git(*diff, ancestor, "HEAD", "--"),
        git(*diff, "--cached", "HEAD", "--"),
        git(*diff, "--"),
        git("ls-files", "--others", "--exclude-standard", "-z"),
    )
    return {os.fsdecode(path) for data in changes for path in data.split(b"\0") if path}


def pytest_paths(shards: list[str]) -> list[str]:
    """Combine the CI shard paths into one invocation, collecting shared fixtures once."""
    if "shared" in shards:
        paths = ["tests/"]
        paths.extend(f"--ignore=tests/{pos.lower()}" for pos in ALL_POSITIONS if pos not in shards)
        if "serving" not in shards:
            paths.extend(["--ignore=tests/serving", "--ignore-glob=tests/test_app*.py"])
    else:
        paths = [f"tests/{pos.lower()}/" for pos in ALL_POSITIONS if pos in shards]
        if "serving" in shards:
            paths.extend(sorted(p.as_posix() for p in Path("tests").glob("test_app*.py")))
            paths.extend(["tests/serving/", "tests/test_client_fixture_generation.py"])
    return paths


def commands(files: set[str] | None, *, full: bool) -> list[list[str]]:
    """A failed Git query (None) must include checks outside the Python suite."""
    unknown = files is None
    files = files or set()
    python = [sys.executable, "-m"]
    checks = [
        [*python, "ruff", "check", "--no-cache", "."],
        [*python, "ruff", "format", "--check", "--no-cache", "."],
    ]
    if unknown or any(p.startswith(("src/contracts/", "tests/contracts/")) for p in files):
        checks.append([*python, "src.contracts.export", "--check"])
        checks.append([*python, "unittest", "discover", "-s", "tests/contracts"])
    if unknown or any(
        p.startswith("src/serving/frontend/") or p == "src/serving/static/js/app.js" for p in files
    ):
        tests = sorted(Path("src/serving/frontend/tests").glob("*.test.js"))
        if not tests:
            raise FileNotFoundError("No dashboard unit tests found")
        checks.append(["node", "--test", *map(str, tests)])

    shards = list(ALL_TEST_SHARDS) if full or not files else compute_test_shards(files)
    paths = pytest_paths(shards)
    if "shared" not in shards and any(
        p in {"AGENTS.md", "CODEX.md", "CLAUDE.md", "GEMINI.md"}
        or p.startswith(
            (".agents/", ".codex/prompts/", ".claude/skills/", "agent-", "todo/fixed-archive")
        )
        for p in files
    ):
        paths.append("tests/test_agent_context.py")
    if paths:
        checks.append([*python, "pytest", "-m", "unit", "-q", "--durations=25", *paths])
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", default="origin/main", help="compare against this ref's merge base"
    )
    parser.add_argument("--dry-run", action="store_true", help="print the planned commands only")
    parser.add_argument("--full", action="store_true", help="include all Python unit tests")
    args = parser.parse_args()
    try:
        files = changed_files(args.base)
    except (OSError, subprocess.CalledProcessError):
        print("Cannot determine changed paths. Selecting all local checks.", file=sys.stderr)
        files = None
    for command in commands(files, full=args.full):
        print("+", shlex.join(command), flush=True)
        if args.dry_run:
            continue
        start = monotonic()
        try:
            status = subprocess.run(command).returncode
        except FileNotFoundError:
            print(f"Required executable missing: {command[0]}", file=sys.stderr)
            return 1
        print(f"Elapsed {monotonic() - start:.2f}s", flush=True)
        if status:
            return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
