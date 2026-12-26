from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.scripts.hooks import bash as _bash
from tests.scripts.hooks import git, git_worktree_pair, init_repo
from tests.scripts.hooks import jq_available as _jq_available
from tests.scripts.hooks import run_hook as _run_hook

PROJECT_ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.unit


def _run_fresh_worktree(
    args: list[str],
    cwd: Path,
    codex_home: Path,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CODEX_HOME"] = str(codex_home)
    return subprocess.run(
        [str(PROJECT_ROOT / "scripts/codex-fresh-worktree.sh"), *args],
        text=True,
        capture_output=True,
        cwd=cwd,
        env=env,
        check=False,
    )


@pytest.fixture
def launcher_repo(tmp_path: Path) -> tuple[Path, Path]:
    main = tmp_path / "Final-Project"
    remote = tmp_path / "remote.git"

    init_repo(main)
    (main / ".gitignore").write_text("data/raw/\ndata/splits/\n.venv/\n")
    (main / "README.md").write_text("test repo\n")
    git(main, "add", ".gitignore", "README.md")
    git(main, "commit", "-m", "init")
    git(tmp_path, "init", "--bare", str(remote))
    git(main, "remote", "add", "origin", str(remote))
    git(main, "push", "-u", "origin", "main")
    return main, remote


def _add_codex_worktree(main: Path, codex_home: Path, short_id: str, branch: str) -> Path:
    worktree = codex_home / "worktrees" / short_id / "Final-Project"
    git(main, "worktree", "add", "-b", branch, str(worktree), "main")
    return worktree


def _stub_open_pr(worktree: Path) -> Path:
    tools_dir = worktree / ".test-gh"
    tools_dir.mkdir()
    gh = tools_dir / "gh"
    gh.write_text('#!/bin/sh\ncat "$(dirname "$0")/pr.json"\n')
    gh.chmod(0o755)
    metadata = tools_dir / "pr.json"
    metadata.write_text(
        json.dumps(
            {
                "state": "OPEN",
                "baseRefName": "main",
                "headRefOid": git(worktree, "rev-parse", "HEAD"),
                "mergeCommit": None,
            }
        )
    )
    return metadata


def test_post_pr_followup_merges_only_the_confirmed_head():
    """The prompt is agent guidance, like Claude's injected recipe: a watch can
    return on the previous run's green (#689), so its merge must pin the head
    whose checks were confirmed (the approved one on audit tiers), every
    non-CLEAN state needs an exit, and deletion must still follow the merge."""
    text = (PROJECT_ROOT / ".codex/prompts/post-pr-followup.md").read_text()
    pinned_merge = "gh pr merge PR --squash --match-head-commit <headRefOid>"
    commands = re.findall(r"`([^`]+)`", text)
    merge_commands = {command for command in commands if command.startswith("gh pr merge")}
    # `--delete-branch` appears only in its prohibition.
    assert merge_commands == {pinned_merge, "gh pr merge --delete-branch"}
    assert "Do not use `gh pr merge --delete-branch` from a worktree" in text
    assert "do not use `--admin`" in text

    checks = text.index("`gh pr checks PR --watch`")
    signoff = text.index("explicit merge sign-off")
    head = text.index("`gh pr view PR --json headRefOid,mergeStateStatus`")
    merge = text.index(f"`{pinned_merge}`")
    delete = text.index("`git push origin --delete <headRefName>`")
    assert checks < signoff < head < merge < delete
    assert "(#689)" in text[checks:signoff]
    assert (
        "missing-checks triage in `agent-guides/operations.md#ci-training`" in text[checks:signoff]
    )
    assert "any other head needs green CI and fresh sign-off" in text[signoff:head]
    assert "`headRefOid` equal to `git rev-parse HEAD`" in text[head:merge]
    assert "`mergeStateStatus` `CLEAN`" in text[head:merge]
    assert "if the state is `DIRTY`, rebase as in step 1" in text[head:merge]
    assert "commits you did not push, or for any other state, stop and report" in text[head:merge]


def test_codex_review_quiet_filters_known_loader_noise(tmp_path: Path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_codex = fake_bin / "codex"
    fake_codex.write_text(
        """#!/bin/sh
printf '%s\\n' 'review finding'
printf '%s\\n' "2026-06-01T07:56:46Z  WARN codex_core_skills::loader: ignoring interface.icon_large: icon path with '..' must resolve under plugin assets/" >&2
printf '%s\\n' "2026-06-01T07:56:46Z  WARN codex_core_skills::loader: ignoring interface.icon_small: icon path with '..' must resolve under plugin assets/" >&2
printf '%s\\n' "2026-06-01T07:56:46Z ERROR codex_core::session::session: failed to load skill /tmp/SKILL.md: invalid name: exceeds maximum length of 64 characters" >&2
printf '%s\\n' 'real stderr problem' >&2
exit 7
"""
    )
    fake_codex.chmod(0o755)

    env = {**os.environ, "PATH": f"{fake_bin}{os.pathsep}{os.environ['PATH']}"}
    result = subprocess.run(
        [str(PROJECT_ROOT / "scripts/codex-review-quiet.sh"), "--base", "origin/main"],
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )

    assert result.returncode == 7
    assert result.stdout == "review finding\n"
    assert "real stderr problem" in result.stderr
    assert "codex_core_skills::loader" not in result.stderr
    assert "failed to load skill" not in result.stderr


def test_codex_json_context_uses_resolved_jq_path(tmp_path: Path):
    fake_jq = tmp_path / "jq-not-on-path"
    fake_jq.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' "
        '\'{"hookSpecificOutput":{"hookEventName":"SessionStart",'
        '"additionalContext":"ok"}}\'\n'
    )
    fake_jq.chmod(0o755)

    script = (
        f'. "{PROJECT_ROOT / "scripts/agent-hooks-lib.sh"}"; '
        f'agent_hooks_json_context "SessionStart" "ok" "{fake_jq}"'
    )
    result = subprocess.run(
        [_bash(), "-c", script],
        text=True,
        capture_output=True,
        env={**os.environ, "PATH": ""},
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": "ok",
        }
    }


def _call_codex_lib(func_call: str, *args: str, env=None) -> subprocess.CompletedProcess[str]:
    """Source .codex/hooks/lib.sh and run one function call, passing args as bash
    positionals ($1=lib path, $2.. = args) so payloads are never re-quoted."""
    lib = PROJECT_ROOT / ".codex/hooks/lib.sh"
    return subprocess.run(
        [_bash(), "-c", f'source "$1"; {func_call}', "_", str(lib), *args],
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )


@pytest.mark.parametrize(
    ("response", "success"),
    [
        ({"exit_code": 0}, True),
        ({"exit_code": 1}, False),
        ({"exit_code": None, "session_id": 42}, False),
        ({"exit_code": False}, False),
        (None, False),
        ('{"exit_code": 0}', True),
        ("Wall time: 0.1 seconds\nProcess exited with code 0\nOutput:\n", True),
        ("Wall time: 0.1 seconds\nProcess exited with code 1\nOutput:\nExit code: 0", True),
        ("Output:\nProcess exited with code 0", True),
        ("https://github.com/example/repo/pull/123\n", True),
        ("", True),
    ],
)
def test_codex_hook_allows_state_lookup_for_raw_stdout(response, success: bool):
    result = _call_codex_lib(
        'codex_hook_can_verify_pr "$2"', json.dumps({"tool_response": response})
    )
    assert (result.returncode == 0) is success


def test_native_windows_guard_compares_case_and_separator_aliases(monkeypatch, capsys):
    from pathlib import PureWindowsPath

    from scripts import agent_edit

    class WindowsPath(PureWindowsPath):
        def resolve(self):
            return self

    monkeypatch.setattr(agent_edit, "Path", WindowsPath)
    monkeypatch.setattr(
        agent_edit, "checkout", lambda *_: ("C:/WorkTree", "C:/WorkTree", "C:/Repo")
    )
    event = {"tool_input": {"file_path": r"c:\REPO\src\new.py"}}
    monkeypatch.setattr(agent_edit.json, "load", lambda _: event)
    assert agent_edit.main("codex", "guard") == 2
    assert r"C:\WorkTree\src\new.py" in capsys.readouterr().err
    event["tool_input"]["file_path"] = r"c:\worktree\src\new.py"
    assert agent_edit.main("codex", "guard") == 0


@pytest.mark.skipif(not _jq_available(), reason="Codex hooks need jq to parse hook JSON")
class TestCodexHooks:
    def test_guard_blocks_parent_checkout_file_path(self, git_worktree_pair: tuple[Path, Path]):
        main, worktree = git_worktree_pair
        parent_path = main / "src/qb/config.py"
        corrected_path = worktree / "src/qb/config.py"

        result = _run_hook(
            ".codex/hooks/guard-worktree-path.sh",
            {"cwd": str(worktree), "tool_input": {"file_path": str(parent_path)}},
            worktree,
        )

        assert result.returncode == 2
        assert "main checkout" in result.stderr
        assert str(parent_path) in result.stderr
        assert str(corrected_path) in result.stderr

    def test_guard_blocks_parent_checkout_apply_patch_header(
        self, git_worktree_pair: tuple[Path, Path]
    ):
        main, worktree = git_worktree_pair
        parent_path = main / "src/qb/config.py"
        patch = f"*** Begin Patch\n*** Update File: {parent_path}\n@@\n test\n*** End Patch\n"

        result = _run_hook(
            ".codex/hooks/guard-worktree-path.sh",
            {"cwd": str(worktree), "tool_input": {"command": patch}},
            worktree,
        )

        assert result.returncode == 2
        assert str(parent_path) in result.stderr

    def test_guard_allows_worktree_file_path(self, git_worktree_pair: tuple[Path, Path]):
        _, worktree = git_worktree_pair

        result = _run_hook(
            ".codex/hooks/guard-worktree-path.sh",
            {"cwd": str(worktree), "tool_input": {"file_path": str(worktree / "src/qb/config.py")}},
            worktree,
        )

        assert result.returncode == 0
        assert result.stderr == ""

    @pytest.mark.parametrize(
        "path_kind", ["relative", "absolute_dotdot", "symlink", "alias", "nested"]
    )
    @pytest.mark.parametrize("tool", ["file_path", "apply_patch_move"])
    def test_guard_blocks_resolved_parent_paths(
        self, git_worktree_pair: tuple[Path, Path], path_kind: str, tool: str
    ):
        main, worktree = git_worktree_pair
        cwd = worktree
        if path_kind == "relative":
            target = "../main/new.py"
        elif path_kind == "absolute_dotdot":
            target = str(worktree / "../main/new.py")
        elif path_kind == "symlink":
            (worktree / "linked").symlink_to(main, target_is_directory=True)
            target = "linked/new.py"
        elif path_kind == "alias":
            alias = worktree.parent / "parent-alias"
            alias.symlink_to(main, target_is_directory=True)
            target = str(alias / "new.py")
        else:
            cwd = worktree / "subdir"
            cwd.mkdir()
            target = "../../main/new.py"
        tool_input = {"file_path": target}
        if tool == "apply_patch_move":
            tool_input = {
                "command": f"*** Begin Patch\n*** Update File: old.py\n*** Move to: {target}\n*** End Patch\n"
            }
        result = _run_hook(
            ".codex/hooks/guard-worktree-path.sh",
            {"cwd": str(cwd), "tool_input": tool_input},
            cwd,
        )
        assert result.returncode == 2, result.stderr
        assert "main checkout" in result.stderr

    def test_guard_uses_event_cwd_over_inherited_parent_environment(
        self, git_worktree_pair: tuple[Path, Path]
    ):
        main, worktree = git_worktree_pair
        result = _run_hook(
            ".codex/hooks/guard-worktree-path.sh",
            {"cwd": str(worktree), "tool_input": {"file_path": str(main / "new.py")}},
            worktree,
            {"CLAUDE_PROJECT_DIR": str(main)},
        )
        assert result.returncode == 2

    def test_guard_allows_alias_into_own_worktree(self, git_worktree_pair: tuple[Path, Path]):
        _, worktree = git_worktree_pair
        alias = worktree.parent / "worktree-alias"
        alias.symlink_to(worktree, target_is_directory=True)
        result = _run_hook(
            ".codex/hooks/guard-worktree-path.sh",
            {"cwd": str(alias), "tool_input": {"file_path": str(alias / "new.py")}},
            worktree,
        )
        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize("parent_edit", [False, True])
    def test_guard_works_with_python_but_no_python3_command(
        self, git_worktree_pair: tuple[Path, Path], tmp_path: Path, parent_edit: bool
    ):
        main, worktree = git_worktree_pair
        tools = tmp_path / "python-only-bin"
        tools.mkdir()
        for name in ("bash", "dirname", "git", "cat", "sed", "awk", "tr", "jq"):
            executable = shutil.which(name)
            if executable:
                (tools / name).symlink_to(executable)
        (tools / "python").symlink_to(sys.executable)
        target = (main if parent_edit else worktree) / "new.py"
        result = _run_hook(
            ".codex/hooks/guard-worktree-path.sh",
            {"cwd": str(worktree), "tool_input": {"file_path": str(target)}},
            worktree,
            {"PATH": str(tools)},
        )
        assert result.returncode == (2 if parent_edit else 0), result.stderr

    @pytest.mark.parametrize("escape", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    def test_formatter_resolves_relative_paths_from_event_cwd(
        self, git_worktree_pair: tuple[Path, Path], escape: bool, nested: bool
    ):
        main, worktree = git_worktree_pair
        cwd = worktree / "subdir" if nested else worktree
        cwd.mkdir(exist_ok=True)
        (cwd / "local.py").write_text("x=1\n")
        (main / "parent.py").write_text("x=1\n")
        (cwd / "linked").symlink_to(main, target_is_directory=True)
        ruff = worktree / ".venv/bin/ruff"
        ruff.parent.mkdir(parents=True)
        calls = worktree / "ruff-calls"
        ruff.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$RUFF_CALLS"\n')
        ruff.chmod(0o755)
        path = "linked/parent.py" if escape else "local.py"
        result = _run_hook(
            ".codex/hooks/ruff-format.sh",
            {"cwd": str(cwd), "tool_input": {"file_path": path}},
            cwd,
            {"RUFF_CALLS": str(calls)},
        )
        assert result.returncode == 0, result.stderr
        if escape:
            assert not calls.exists()
        else:
            assert str((cwd / "local.py").resolve()) in calls.read_text().splitlines()

    def test_session_start_emits_codex_context(self, git_worktree_pair: tuple[Path, Path]):
        _, worktree = git_worktree_pair

        result = _run_hook(".codex/hooks/session-start.sh", {"cwd": str(worktree)}, worktree)

        assert result.returncode == 0
        context = json.loads(result.stdout)["hookSpecificOutput"]
        assert context["hookEventName"] == "SessionStart"
        assert "read AGENTS.md" in context["additionalContext"]

    def test_session_start_mentions_launcher_for_non_reusable_cwd(
        self, git_worktree_pair: tuple[Path, Path], tmp_path: Path
    ):
        main, _ = git_worktree_pair

        result = _run_hook(
            ".codex/hooks/session-start.sh",
            {"cwd": str(main)},
            main,
            {"CODEX_HOME": str(tmp_path / "codex-home")},
        )

        assert result.returncode == 0
        context = json.loads(result.stdout)["hookSpecificOutput"]
        assert "scripts/codex-fresh-worktree.sh" in context["additionalContext"]

    def test_session_start_omits_launcher_for_clean_codex_worktree(
        self, launcher_repo: tuple[Path, Path], tmp_path: Path
    ):
        main, _ = launcher_repo
        codex_home = tmp_path / "codex-home"
        worktree = _add_codex_worktree(main, codex_home, "abcd", "codex/existing")

        result = _run_hook(
            ".codex/hooks/session-start.sh",
            {"cwd": str(worktree)},
            worktree,
            {"CODEX_HOME": str(codex_home)},
        )

        assert result.returncode == 0
        context = json.loads(result.stdout)["hookSpecificOutput"]
        assert "scripts/codex-fresh-worktree.sh" not in context["additionalContext"]

    def test_fresh_worktree_reuses_clean_codex_worktree(
        self, launcher_repo: tuple[Path, Path], tmp_path: Path
    ):
        main, _ = launcher_repo
        codex_home = tmp_path / "codex-home"
        worktree = _add_codex_worktree(main, codex_home, "abcd", "codex/existing")

        result = _run_fresh_worktree(["--print-path"], worktree, codex_home)

        assert result.returncode == 0, result.stderr
        assert Path(result.stdout.strip()) == worktree

    def test_fresh_worktree_creates_from_main_and_links_data(
        self, launcher_repo: tuple[Path, Path], tmp_path: Path
    ):
        main, _ = launcher_repo
        codex_home = tmp_path / "codex-home"
        (main / "data/raw").mkdir(parents=True)
        (main / "data/splits").mkdir(parents=True)

        result = _run_fresh_worktree(["--print-path"], main, codex_home)

        assert result.returncode == 0, result.stderr
        target = Path(result.stdout.strip())
        assert target.parent.parent == codex_home / "worktrees"
        assert target.name == "Final-Project"
        assert re.fullmatch(r"codex/session-[0-9a-f]{4}", git(target, "branch", "--show-current"))
        assert (target / "data/raw").is_symlink()
        assert (target / "data/raw").resolve() == main / "data/raw"
        assert (target / "data/splits").is_symlink()
        assert (target / "data/splits").resolve() == main / "data/splits"
        assert not (target / ".venv").exists()

    def test_fresh_worktree_creates_when_codex_worktree_is_dirty(
        self, launcher_repo: tuple[Path, Path], tmp_path: Path
    ):
        main, _ = launcher_repo
        codex_home = tmp_path / "codex-home"
        dirty_worktree = _add_codex_worktree(main, codex_home, "abcd", "codex/existing")
        (dirty_worktree / "README.md").write_text("dirty\n")

        result = _run_fresh_worktree(["--print-path"], dirty_worktree, codex_home)

        assert result.returncode == 0, result.stderr
        target = Path(result.stdout.strip())
        assert target != dirty_worktree
        assert target.parent.parent == codex_home / "worktrees"
        assert re.fullmatch(r"codex/session-[0-9a-f]{4}", git(target, "branch", "--show-current"))

    def test_fresh_worktree_force_new_base_branch_no_fetch_print_path(
        self, launcher_repo: tuple[Path, Path], tmp_path: Path
    ):
        main, _ = launcher_repo
        codex_home = tmp_path / "codex-home"
        clean_worktree = _add_codex_worktree(main, codex_home, "abcd", "codex/existing")

        result = _run_fresh_worktree(
            [
                "--force-new",
                "--no-fetch",
                "--base",
                "main",
                "--branch",
                "codex/session-custom",
                "--print-path",
            ],
            clean_worktree,
            codex_home,
        )

        assert result.returncode == 0, result.stderr
        target = Path(result.stdout.strip())
        assert target == codex_home / "worktrees" / "session-custom" / "Final-Project"
        assert target != clean_worktree
        assert git(target, "branch", "--show-current") == "codex/session-custom"

    def test_pre_pr_hook_ignores_non_pr_create_commands(self):
        for command in (
            "git status --short",
            "echo gh pr create",
            'rg -n "post-pr|gh pr create|codex review" .codex',
            "# gh pr create\n git status --short",
            "bash -lc 'gh pr create --fill'",
        ):
            result = _run_hook(
                ".codex/hooks/pre-pr.sh",
                {"cwd": str(PROJECT_ROOT), "tool_input": {"command": command}},
                PROJECT_ROOT,
            )

            assert result.returncode == 0
            assert result.stdout == ""
            assert result.stderr == ""

    @pytest.mark.parametrize(
        "command",
        [
            "/opt/homebrew/bin/gh pr create --fill",
            "env GH_TOKEN=example gh pr create --fill",
        ],
    )
    def test_pre_pr_hook_normalizes_delegated_pr_create_command(
        self, git_worktree_pair: tuple[Path, Path], tmp_path: Path, command: str
    ):
        _, worktree = git_worktree_pair
        marker = tmp_path / "delegated-input.json"
        fake_hook = worktree / ".claude/hooks/pre-pr.sh"
        fake_hook.parent.mkdir(parents=True)
        fake_hook.write_text(f"#!/bin/sh\ncat > {marker}\nexit 43\n")
        fake_hook.chmod(0o755)

        result = _run_hook(
            ".codex/hooks/pre-pr.sh",
            {"cwd": str(worktree), "tool_input": {"command": command}},
            worktree,
        )

        assert result.returncode == 43
        delegated_payload = json.loads(marker.read_text())
        assert delegated_payload["tool_input"]["command"] == "gh pr create"

    def test_post_pr_hook_ignores_non_pr_create_commands(self):
        for command in (
            "git status --short",
            "echo gh pr create",
            'rg -n "post-pr|gh pr create|codex review" .codex',
            "# gh pr create\n git status --short",
            "bash -lc 'gh pr create --fill'",
        ):
            result = _run_hook(
                ".codex/hooks/post-pr-create.sh",
                {"cwd": str(PROJECT_ROOT), "tool_input": {"command": command}},
                PROJECT_ROOT,
            )

            assert result.returncode == 0
            assert result.stdout == ""
            assert result.stderr == ""

    @pytest.mark.parametrize(
        "command",
        [
            "gh pr create --fill",
            "env GH_TOKEN=example gh pr create --fill",
        ],
    )
    @pytest.mark.parametrize("response", ["", "https://github.com/example/repo/pull/123\n"])
    def test_post_pr_hook_injects_compact_codex_review_workflow(
        self, command: str, response: str, git_worktree_pair: tuple[Path, Path]
    ):
        _, worktree = git_worktree_pair
        _stub_open_pr(worktree)
        result = _run_hook(
            ".codex/hooks/post-pr-create.sh",
            {"cwd": str(worktree), "tool_input": {"command": command}, "tool_response": response},
            worktree,
        )

        assert result.returncode == 0
        context = json.loads(result.stdout)["hookSpecificOutput"]
        assert context["hookEventName"] == "PostToolUse"
        additional_context = context["additionalContext"]
        assert "post-pr-followup" in additional_context
        # Sessions that never open the (copied) prompt still see the head pin.
        assert "--match-head-commit <headRefOid>" in additional_context
        assert "scripts/codex-review-quiet.sh --base origin/main" in additional_context
        assert "audit/tier explicit merge sign-off" in additional_context
        assert "post-session-critique" in additional_context
        assert "Run this Codex post-create workflow now, in order" not in additional_context
        assert "1. Rebase onto latest main" not in additional_context

    @pytest.mark.parametrize("metadata", [{}, {"state": "CLOSED"}, {"headRefOid": "0" * 40}])
    def test_post_pr_hook_requires_a_verified_open_pr(
        self, git_worktree_pair: tuple[Path, Path], metadata
    ):
        _, worktree = git_worktree_pair
        path = _stub_open_pr(worktree)
        data = json.loads(path.read_text()) | metadata if metadata else {}
        path.write_text(json.dumps(data))
        result = _run_hook(
            ".codex/hooks/post-pr-create.sh",
            {
                "cwd": str(worktree),
                "tool_input": {"command": "gh pr create --fill"},
                "tool_response": "Exit code: 0\n",
            },
            worktree,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout == ""

    def test_stop_hook_emits_valid_stop_output_when_memory_sync_is_noop(self, tmp_path: Path):
        result = _run_hook(
            ".codex/hooks/memory-sync-stop.sh",
            {"cwd": str(tmp_path)},
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {"continue": True, "suppressOutput": True}

    def test_stop_hook_stdout_stays_pure_json_when_memory_sync_prints(self, tmp_path: Path):
        # aws s3 sync prints `upload: ...` lines to STDOUT on a real push
        # (--no-progress only hides the progress meter); the hook must route
        # them to stderr or the Stop-hook JSON is invalid exactly when memory
        # actually changed — the common case the no-op test above can't catch.
        scripts_dir = tmp_path / "scripts"
        scripts_dir.mkdir()
        sync = scripts_dir / "agent-memory-sync.sh"
        sync.write_text("#!/usr/bin/env bash\necho 'upload: memory/foo.md to s3://bucket/foo.md'\n")
        sync.chmod(0o755)

        result = _run_hook(
            ".codex/hooks/memory-sync-stop.sh",
            {"cwd": str(tmp_path)},
            tmp_path,
        )

        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == {"continue": True, "suppressOutput": True}
        assert "upload:" in result.stderr

    def test_post_pr_merge_hook_ignores_non_merge_commands(self):
        for command in (
            "git status --short",
            "echo gh pr merge",
            'rg -n "gh pr merge" .codex',
            "# gh pr merge\n git status --short",
            "bash -lc 'gh pr merge 1 --squash'",
        ):
            result = _run_hook(
                ".codex/hooks/post-pr-merge.sh",
                {"cwd": str(PROJECT_ROOT), "tool_input": {"command": command}},
                PROJECT_ROOT,
            )

            assert result.returncode == 0
            assert result.stdout == ""
            assert result.stderr == ""

    def test_post_pr_create_does_not_report_failed_creation(self):
        result = _run_hook(
            ".codex/hooks/post-pr-create.sh",
            {
                "cwd": str(PROJECT_ROOT),
                "tool_input": {"command": "gh pr create --fill"},
                "tool_response": {"exit_code": 1},
            },
            PROJECT_ROOT,
        )
        assert result.returncode == 0
        assert result.stdout == ""


class TestMainWorktreePipefailSafe:
    """Regression pin for #1369: agent_hooks_main_worktree must not abort under
    the launcher's `set -euo pipefail`. The old `git ... | awk '...exit'` pipeline
    made awk close git's stdout after line 1, so git took SIGPIPE (141) and, with
    pipefail, propagated it to `set -e` — killing codex-fresh-worktree.sh before a
    worktree was created."""

    def _call(self, root: Path) -> subprocess.CompletedProcess[str]:
        lib = PROJECT_ROOT / "scripts/agent-hooks-lib.sh"
        script = f'set -euo pipefail; . "{lib}"; agent_hooks_main_worktree "$1"'
        return subprocess.run(
            [_bash(), "-c", script, "agent-hooks-test", str(root)],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_returns_primary_worktree_under_pipefail(self, tmp_path: Path):
        main = tmp_path / "main"
        main.mkdir()
        subprocess.run(["git", "init", "-b", "main", str(main)], check=True, capture_output=True)
        result = self._call(main)
        assert result.returncode == 0, result.stderr  # 141 (SIGPIPE) was the bug
        assert Path(result.stdout.strip()).resolve() == main.resolve()

    def test_no_abort_when_not_a_git_repo(self, tmp_path: Path):
        # git worktree list fails here; the helper must swallow it, not abort (141/128).
        result = self._call(tmp_path)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == ""
