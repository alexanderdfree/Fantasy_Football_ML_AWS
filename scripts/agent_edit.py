"""Resolve edit targets once for both the worktree guard and Ruff hooks."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def edit_paths(provider, tool):
    if provider == "gemini":
        yield tool.get("TargetFile") or tool.get("file_path")
    else:
        yield tool.get("file_path") or tool.get("notebook_path")
    # Only patch headers are line-oriented. A direct filename can contain newlines.
    if provider == "codex":
        patch = tool.get("CommandLine") or tool.get("command") or ""
        yield from re.findall(
            r"^\*\*\* (?:Add File|Update File|Delete File|Move to): ([^\r\n]+)", patch, re.M
        )


def git(cwd, *args):
    result = subprocess.run(
        ["git", "-C", cwd, *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    return os.fsdecode(result.stdout).rstrip("\r\n") if result.returncode == 0 else ""


def checkout(provider, event):
    project = os.getenv("CLAUDE_PROJECT_DIR")
    if provider == "claude":
        root = cwd = project or os.getcwd()
    else:
        if provider == "codex":
            cwd = event.get("cwd") or os.getenv("CODEX_PROJECT_DIR") or project or os.getcwd()
        else:
            cwd = os.getenv("GEMINI_PROJECT_DIR") or project or event.get("cwd") or os.getcwd()
        root = git(cwd, "rev-parse", "--show-toplevel") or cwd
    # Claude may provide a synthetic path before the worktree is registered.
    first = git(root, "worktree", "list", "--porcelain").partition("\n")[0]
    parent = (
        first.removeprefix("worktree ").rstrip("\r") or root.partition("/.claude/worktrees/")[0]
    )
    return cwd if provider == "codex" else root, root, parent


def find_ruff(root, parent):
    for checkout_root in (root, parent):
        for name in ("bin/ruff", "Scripts/ruff.exe"):
            candidate = checkout_root / ".venv" / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
    return shutil.which("ruff")


def main(provider, action):
    event = json.load(sys.stdin)
    cwd, root, parent = checkout(provider, event)
    root = Path(root).resolve()
    parent = Path(parent).resolve()
    paths = edit_paths(provider, event.get("tool_input") or {})
    targets = dict.fromkeys(
        (Path(cwd) / name).resolve()
        for name in paths
        if name and (action == "guard" or name.endswith(".py"))
    )
    if action == "guard":
        for target in targets:
            if parent in target.parents and root not in target.parents and target != root:
                corrected = root / target.relative_to(parent)
                print(
                    f"BLOCK: file edit targets the main checkout ({parent}).\n"
                    f"  target: {target}\n  worktree: {root}\nRetry with {corrected}",
                    file=sys.stderr,
                )
                return 2
        return 0

    ruff = find_ruff(root, parent)
    if ruff:
        for target in targets:
            if target.suffix == ".py" and root in target.parents and target.is_file():
                subprocess.run([ruff, "format", "--no-cache", target], capture_output=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
