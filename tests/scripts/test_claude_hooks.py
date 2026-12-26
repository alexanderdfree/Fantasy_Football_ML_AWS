"""Claude review instructions, merge housekeeping and worktree setup."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.scripts.hooks import bash as _bash
from tests.scripts.hooks import git, init_repo
from tests.scripts.hooks import jq_available as _jq_available

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LIB = PROJECT_ROOT / ".claude/hooks/lib.sh"
pytestmark = pytest.mark.unit


def test_all_pr_hooks_source_the_shared_lib():
    """pre-pr.sh / post-pr-create.sh / post-pr-merge.sh must all wire the shared
    parser, not re-inline the flawed flat regex."""
    expected_matcher = {
        "pre-pr.sh": "agent_hooks_command_invokes_gh_pr_subcommand create",
        "post-pr-create.sh": "agent_hooks_command_invokes_gh_pr_subcommand create",
        "post-pr-merge.sh": "agent_hooks_command_invokes_gh_pr_subcommand merge",
    }
    for name, matcher in expected_matcher.items():
        text = (PROJECT_ROOT / ".claude/hooks" / name).read_text()
        assert "lib.sh" in text, f"{name} does not source lib.sh"
        assert matcher in text, f"{name} does not call {matcher}"
        assert "=~ (^|[[:space:]" not in text, f"{name} still has the flat regex"


@pytest.mark.skipif(not _jq_available(), reason="post-pr-create hook needs jq to emit context")
@pytest.mark.parametrize("branch", ["feature/review-workflow", "audit-123/tier-a"])
def test_post_pr_create_preserves_merge_gates_and_verifies_before_deletion(
    tmp_path: Path, branch: str
):
    """Check the emitted instructions, including branch-specific authorization.

    These commands are agent guidance, so parser tests alone cannot catch an
    unsafe merge recipe or deletion scheduled before merge verification.
    """
    git(tmp_path, "init", "-b", branch)
    env = os.environ.copy()
    for key in ("GIT_CEILING_DIRECTORIES", "GIT_DIR", "GIT_WORK_TREE"):
        env.pop(key, None)
    env["CLAUDE_PROJECT_DIR"] = str(tmp_path)
    result = subprocess.run(
        [_bash(), str(PROJECT_ROOT / ".claude/hooks/post-pr-create.sh")],
        input=json.dumps({"tool_input": {"command": "gh pr create --fill"}}),
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)["hookSpecificOutput"]
    assert output["hookEventName"] == "PostToolUse"
    context = output["additionalContext"]

    # The only merge recipe pins the confirmed head (#689: a watch can return on
    # the previous run's green).
    pinned_merge = "gh pr merge <N> --squash --match-head-commit <headRefOid>"
    commands = re.findall(r"`([^`]+)`", context)
    merge_commands = [command for command in commands if command.startswith("gh pr merge")]
    assert merge_commands == [pinned_merge]
    assert "use `--admin`" in context  # It remains explicitly prohibited.
    assert "CLAUDE.md's CI section" not in context
    assert "CLAUDE.md's worktree section" not in context
    assert "agent-guides/delivery.md#pr-and-merge-gates" in context

    checks = context.index("`gh pr checks <N> --watch`")
    head = context.index("`gh pr view <N> --json headRefOid,mergeStateStatus`")
    merge = context.index(f"`{pinned_merge}`")
    verify = context.index("`gh pr view <N> --json state,mergeCommit`")
    merged = context.index("must report `MERGED`")
    inspect = context.index("`git show <mergeCommit.oid> -- <changed-files>`")
    delete = context.index("`git push origin --delete <branch-name>`")
    assert checks < head < merge < verify < merged < inspect < delete
    assert "(#689)" in context[checks:head]
    assert "missing-checks triage in agent-guides/operations.md#ci-training" in context[checks:head]
    assert "`headRefOid` equal to `git rev-parse HEAD`" in context[head:merge]
    assert "`mergeStateStatus` `CLEAN`" in context[head:merge]
    # Every state that never becomes CLEAN needs an exit, not another watch.
    assert "if the state is `DIRTY`, rebase as in step 1" in context[head:merge]
    assert (
        "commits you did not push, or for any other state, stop and report" in (context[head:merge])
    )
    assert "latest fixes" in context[inspect:delete]
    assert "If verification fails, stop and report; do not delete the branch" in context
    assert "Only after that verification, separately delete" in context
    assert "5. If any architectural findings were surfaced" in context[:checks]
    assert "DO NOT merge. The user decides" in context[:checks]

    if branch.startswith("audit-"):
        assert "6. Do NOT auto-merge" in context
        assert "6. Otherwise, auto-merge" not in context
        signoff = context.index("EXPLICIT merge sign-off")
        assert checks < signoff < head < merge
        assert "regress-risk-high" in context[checks:signoff]
        assert "`headRefOid` (the head under review)" in context[checks:signoff]
        assert "Only after the user approves" in context[signoff:head]
        # The merge is bound to the approved head, not just the local one.
        assert "to the head the user approved" in context[head:merge]
        assert "fresh sign-off" in context[head:merge]
    else:
        assert "6. Otherwise, auto-merge" in context
        confirmation = context.index("only with user confirmation")
        local_tests = context.index("`pytest`")
        assert checks < confirmation < local_tests < head < merge
        assert "require it to pass" in context[local_tests:head]
        exception_link = "`Run Tests` silent-stop anomaly in agent-guides/operations.md#ci-training"
        assert exception_link in context[checks:confirmation]
        assert "does not authorize bypassing branch protection" in context[checks:merge]
        assert "or a different failing/pending check" in context[checks:merge]


def _run_link_worktree_data(worktree: Path) -> subprocess.CompletedProcess[str]:
    """Source lib.sh and call agent_hooks_link_worktree_data <worktree> directly."""
    script = f'. "{LIB}"; agent_hooks_link_worktree_data "$1"'
    return subprocess.run(
        [_bash(), "-c", script, "claude-hook-test", str(worktree)],
        text=True,
        capture_output=True,
        check=False,
    )


def _setup_link_repo(tmp_path: Path) -> tuple[Path, Path]:
    """A main checkout holding prebuilt (gitignored) data/{raw,splits} + a fresh
    feature worktree whose data/ has only the tracked README (no raw/splits) — the
    exact fresh-worktree state session-start.sh's auto-link targets."""
    main = tmp_path / "main"
    init_repo(main)
    (main / ".gitignore").write_text("data/raw/\ndata/splits/\n")
    (main / "data").mkdir()
    (main / "data" / "README.md").write_text("data dir\n")
    git(main, "add", "-A")
    git(main, "commit", "-m", "init")
    # parent's prebuilt gitignored data (what we link into worktrees)
    (main / "data" / "raw").mkdir()
    (main / "data" / "raw" / "weekly.parquet").write_text("RAW")
    (main / "data" / "splits").mkdir()
    for name in ("train", "val", "test"):
        (main / "data" / "splits" / f"{name}.parquet").write_text("SPLIT")
    worktree = tmp_path / "feature"
    git(main, "worktree", "add", "-b", "feature", str(worktree), "main")
    return main, worktree


class TestClaudeLinkWorktreeData:
    def test_links_both_data_dirs(self, tmp_path: Path):
        main, worktree = _setup_link_repo(tmp_path)
        # fresh worktree starts without raw/splits (gitignored, not checked out)
        assert not (worktree / "data" / "raw").exists()
        assert not (worktree / "data" / "splits").exists()
        result = _run_link_worktree_data(worktree)
        assert result.returncode == 0, result.stderr
        for d in ("raw", "splits"):
            link = worktree / "data" / d
            assert link.is_symlink(), f"{d} not symlinked"
            assert link.resolve() == (main / "data" / d).resolve()
        assert "linked raw splits" in result.stdout

    def test_idempotent_second_call(self, tmp_path: Path):
        main, worktree = _setup_link_repo(tmp_path)
        _run_link_worktree_data(worktree)
        result = _run_link_worktree_data(worktree)
        assert result.returncode == 0
        assert result.stdout == ""  # already linked → nothing new, no output
        for d in ("raw", "splits"):
            assert (worktree / "data" / d).is_symlink()

    def test_noop_in_main_checkout(self, tmp_path: Path):
        main, _ = _setup_link_repo(tmp_path)
        result = _run_link_worktree_data(main)
        assert result.returncode == 0
        assert result.stdout == ""
        # main's real data dirs must stay real dirs (never self-linked)
        assert (main / "data" / "raw").is_dir()
        assert not (main / "data" / "raw").is_symlink()
        assert not (main / "data" / "splits").is_symlink()

    def test_leaves_local_real_dir_alone(self, tmp_path: Path):
        main, worktree = _setup_link_repo(tmp_path)
        # worktree built its OWN splits locally (a real dir) — must not be shadowed
        (worktree / "data" / "splits").mkdir(parents=True)
        (worktree / "data" / "splits" / "train.parquet").write_text("LOCAL")
        result = _run_link_worktree_data(worktree)
        assert result.returncode == 0
        assert not (worktree / "data" / "splits").is_symlink()  # local real dir kept
        assert (worktree / "data" / "splits" / "train.parquet").read_text() == "LOCAL"
        assert (worktree / "data" / "raw").is_symlink()  # raw still linked
        assert "linked raw from" in result.stdout

    def test_replaces_dangling_symlink(self, tmp_path: Path):
        main, worktree = _setup_link_repo(tmp_path)
        dangling = worktree / "data" / "raw"
        dangling.symlink_to(tmp_path / "does-not-exist")
        assert dangling.is_symlink() and not dangling.exists()  # dangling
        result = _run_link_worktree_data(worktree)
        assert result.returncode == 0
        assert (worktree / "data" / "raw").is_symlink()
        assert (worktree / "data" / "raw").resolve() == (main / "data" / "raw").resolve()


# Claude may report a synthetic .claude/worktrees path without a Git checkout.
GUARD = PROJECT_ROOT / ".claude/hooks/guard-worktree-path.sh"
_FAKE_WORKTREE = "/fake/repo/.claude/worktrees/wt1"
_FAKE_PARENT = "/fake/repo"


def _run_guard(project_dir: str, tool_input: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [_bash(), str(GUARD)],
        input=json.dumps({"tool_input": tool_input}),
        env={**os.environ, "CLAUDE_PROJECT_DIR": project_dir},
        text=True,
        capture_output=True,
        check=False,
    )


def test_worktree_guard_blocks_parent_checkout_file_path():
    parent_path = f"{_FAKE_PARENT}/src/qb/config.py"
    result = _run_guard(_FAKE_WORKTREE, {"file_path": parent_path})
    assert result.returncode == 2
    assert "main checkout" in result.stderr
    assert parent_path in result.stderr
    # stderr suggests the re-prefixed worktree path to retry.
    assert f"{_FAKE_WORKTREE}/src/qb/config.py" in result.stderr


def test_worktree_guard_allows_in_worktree_file_path():
    result = _run_guard(_FAKE_WORKTREE, {"file_path": f"{_FAKE_WORKTREE}/src/qb/config.py"})
    assert result.returncode == 0
    assert result.stderr == ""


def test_worktree_guard_blocks_parent_checkout_notebook_path():
    # NotebookEdit carries notebook_path; the global precursor guard never covered
    # it, so this pins the superset behavior that justifies keeping this guard.
    nb_path = f"{_FAKE_PARENT}/notebooks/explore.ipynb"
    result = _run_guard(_FAKE_WORKTREE, {"notebook_path": nb_path})
    assert result.returncode == 2
    assert nb_path in result.stderr


def test_worktree_guard_noop_outside_worktree():
    # Not a worktree session → guard is a strict no-op even for a "parent" path.
    result = _run_guard(_FAKE_PARENT, {"file_path": f"{_FAKE_PARENT}/src/qb/config.py"})
    assert result.returncode == 0
    assert result.stderr == ""


def test_worktree_guard_allows_out_of_tree_path():
    # In an active worktree session, a path outside BOTH the worktree and the
    # parent (e.g. ~/.claude memory, /tmp) is allowed — the branch that lets
    # legitimate out-of-tree writes through (and why editing the global guard
    # itself is never blocked).
    result = _run_guard(_FAKE_WORKTREE, {"file_path": "/tmp/scratch/notes.md"})
    assert result.returncode == 0
    assert result.stderr == ""
