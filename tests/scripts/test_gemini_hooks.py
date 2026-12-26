"""Gemini/Antigravity (.gemini/) hook contract tests.

Parity twin of tests/scripts/test_codex_hooks.py (audit P2).
Antigravity hooks receive JSON on stdin
with `tool_name` + `tool_input` and block via exit code 2 (stderr = reason).
These exercise the deterministic guardrails purely through the stdin/exit-code
contract — no Antigravity install needed.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from tests.scripts.hooks import git_worktree_pair
from tests.scripts.hooks import jq_available as _jq_available
from tests.scripts.hooks import run_hook as _run_hook

pytestmark = pytest.mark.unit


@pytest.mark.skipif(not _jq_available(), reason="Gemini hooks need jq to parse hook JSON")
class TestGeminiHooks:
    def test_guard_blocks_parent_checkout_file_path(self, git_worktree_pair: tuple[Path, Path]):
        main, worktree = git_worktree_pair
        parent_path = main / "src/qb/config.py"
        corrected_path = worktree / "src/qb/config.py"

        # Test Antigravity TargetFile tools and the legacy file_path tool.
        for tool_name, param_name in [
            ("write_to_file", "TargetFile"),
            ("edit_file", "TargetFile"),
            ("write_file", "file_path"),
        ]:
            result = _run_hook(
                ".gemini/hooks/guard-worktree-path.sh",
                {
                    "cwd": str(worktree),
                    "tool_name": tool_name,
                    "tool_input": {param_name: str(parent_path)},
                },
                worktree,
            )

            assert result.returncode == 2
            assert "main checkout" in result.stderr
            assert str(parent_path) in result.stderr
            assert str(corrected_path) in result.stderr

    def test_guard_allows_worktree_file_path(self, git_worktree_pair: tuple[Path, Path]):
        _, worktree = git_worktree_pair

        # Test both replace_file_content (Antigravity format) and replace (legacy format)
        for tool_name, param_name in [
            ("replace_file_content", "TargetFile"),
            ("replace", "file_path"),
        ]:
            result = _run_hook(
                ".gemini/hooks/guard-worktree-path.sh",
                {
                    "cwd": str(worktree),
                    "tool_name": tool_name,
                    "tool_input": {param_name: str(worktree / "src/qb/config.py")},
                },
                worktree,
            )

            assert result.returncode == 0
            assert result.stderr == ""

    @pytest.mark.parametrize(
        "tool,field", [("run_command", "CommandLine"), ("run_shell_command", "command")]
    )
    @pytest.mark.parametrize(
        "command,code", [("git status --short", 0), ("gh pr create --fill", 2)]
    )
    def test_pre_pr_delegates_only_pr_creation(self, git_worktree_pair, tool, field, command, code):
        # The fixture has no Claude gate. A delegated call must block.
        _, worktree = git_worktree_pair
        result = _run_hook(
            ".gemini/hooks/pre-pr.sh",
            {"cwd": str(worktree), "tool_name": tool, "tool_input": {field: command}},
            worktree,
        )
        assert result.returncode == code
        if code:
            assert ".claude/hooks/pre-pr.sh" in result.stderr

    @pytest.mark.skipif(shutil.which("ruff") is None, reason="ruff-format hook needs ruff")
    def test_ruff_format_formats_written_python(self, git_worktree_pair: tuple[Path, Path]):
        _, worktree = git_worktree_pair
        target = worktree / "messy.py"

        # Test Antigravity TargetFile tools.
        for tool_name in ["write_to_file", "edit_file"]:
            target.write_text("x=1\n")
            result = _run_hook(
                ".gemini/hooks/ruff-format.sh",
                {
                    "cwd": str(worktree),
                    "tool_name": tool_name,
                    "tool_input": {"TargetFile": str(target)},
                },
                worktree,
            )
            assert result.returncode == 0
            assert target.read_text() == "x = 1\n"

        # Test write_file (legacy format)
        target.write_text("x=1\n")
        result = _run_hook(
            ".gemini/hooks/ruff-format.sh",
            {
                "cwd": str(worktree),
                "tool_name": "write_file",
                "tool_input": {"file_path": str(target)},
            },
            worktree,
        )
        assert result.returncode == 0
        assert target.read_text() == "x = 1\n"
