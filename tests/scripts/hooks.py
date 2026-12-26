"""Local provider hook fixtures. No installed agent runtime required."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def bash() -> str:
    return shutil.which("bash") or "/bin/bash"


def jq_available() -> bool:
    for candidate in (
        "jq",
        "/usr/bin/jq",
        "/usr/local/bin/jq",
        "/opt/homebrew/bin/jq",
        "/home/linuxbrew/.linuxbrew/bin/jq",
    ):
        if shutil.which(candidate):
            return True
    return False


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", repo, *args], check=True, text=True, capture_output=True
    ).stdout.strip()


def init_repo(repo: Path) -> None:
    git(repo.parent, "init", "-b", "main", repo.name)
    # Never use the machine's signing service for temporary test commits.
    git(repo, "config", "user.email", "hooks@example.test")
    git(repo, "config", "user.name", "Hook Tests")
    git(repo, "config", "commit.gpgsign", "false")


@pytest.fixture
def git_worktree_pair(tmp_path: Path) -> tuple[Path, Path]:
    main = tmp_path / "main"
    worktree = tmp_path / "feature"
    init_repo(main)
    (main / "README.md").write_text("test repo\n")
    git(main, "add", "README.md")
    git(main, "commit", "-m", "init")
    git(main, "worktree", "add", "-b", "feature", str(worktree))
    return main, worktree


def run_hook(
    script: str,
    payload: dict[str, object],
    cwd: Path,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    if script in (".codex/hooks/post-pr-create.sh", ".codex/hooks/post-pr-merge.sh"):
        # Codex 0.153.4 ExecCommandToolOutput sends raw stdout, without status.
        payload = {"tool_response": "", **payload}
    env = os.environ.copy()
    for key in (
        "GEMINI_PROJECT_DIR",
        "CODEX_PROJECT_DIR",
        "CLAUDE_PROJECT_DIR",
        "GIT_CEILING_DIRECTORIES",
        "GIT_DIR",
        "GIT_WORK_TREE",
    ):
        env.pop(key, None)
    if (cwd / ".test-gh/gh").exists():
        env["PATH"] = str(cwd / ".test-gh") + os.pathsep + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [str(PROJECT_ROOT / script)],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        cwd=cwd,
        env=env,
        check=False,
    )
