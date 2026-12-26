import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.unit
HAS_JQ = any(
    shutil.which(candidate)
    for candidate in (
        "jq",
        "/usr/bin/jq",
        "/usr/local/bin/jq",
        "/opt/homebrew/bin/jq",
        "/home/linuxbrew/.linuxbrew/bin/jq",
    )
)


def _git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, text=True, capture_output=True
    ).stdout.strip()


@pytest.fixture
def repos(tmp_path):
    main = tmp_path / "main"
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-b", "main", str(main)], check=True, capture_output=True)
    _git(main, "config", "user.name", "Hook Fixture")
    _git(main, "config", "user.email", "hooks@example.invalid")
    _git(main, "config", "commit.gpgsign", "false")
    (main / ".gitignore").write_text("data/\n.claude/worktrees/\n.test-gh/\n")
    (main / "src/scripts").mkdir(parents=True)
    shutil.copyfile(
        ROOT / "src/scripts/scope_positions.py", main / "src/scripts/scope_positions.py"
    )
    _git(main, "add", ".")
    _git(main, "commit", "-m", "initial fixture")
    (main / "src/features").mkdir()
    (main / "src/features/change.py").write_text("VALUE = 1\n")
    _git(main, "add", ".")
    _git(main, "commit", "-m", "merged fixture feature")
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    _git(main, "remote", "add", "origin", str(remote))
    _git(main, "push", "-u", "origin", "main")
    worktree = main / ".claude/worktrees/feature"
    _git(main, "worktree", "add", "-b", "feature", str(worktree))
    for root, text in [(main, "approved"), (worktree, "candidate")]:
        (root / "data/splits").mkdir(parents=True)
        for split in ["train", "val", "test"]:
            (root / f"data/splits/{split}.parquet").write_text(text)
    return main.resolve(), worktree.resolve()


def _guard(provider, tmp_path):
    if provider != "bootstrap":
        return ROOT / f".{provider}/hooks/guard-worktree-path.sh"
    template = (ROOT / "scripts/bootstrap-claude-wsl.sh").read_text()
    script = template.split("cat > \"$GUARD\" <<'GUARD_EOF'\n", 1)[1].split("\nGUARD_EOF", 1)[0]
    path = tmp_path / "installed-parent-guard.sh"
    path.write_text(script)
    return path


@pytest.mark.parametrize("provider", ["claude", "gemini", "bootstrap"])
@pytest.mark.parametrize(
    "case", ["direct", "dotdot", "relative", "symlink", "own_alias", "healthy", "outside"]
)
def test_guards_compare_resolved_paths(repos, tmp_path, provider, case):
    main, worktree = repos
    if case == "direct":
        path = main / "src/target.py"
    elif case == "dotdot":
        path = worktree / "../../../src/target.py"
    elif case == "relative":
        path = Path("../../../src/target.py")
    elif case == "symlink":
        (worktree / "parent-alias").symlink_to(main, target_is_directory=True)
        path = worktree / "parent-alias/src/target.py"
    elif case == "own_alias":
        (main / "worktree-alias").symlink_to(worktree, target_is_directory=True)
        path = main / "worktree-alias/src/target.py"
    elif case == "healthy":
        path = worktree / "src/target.py"
    else:
        path = tmp_path / "outside.py"
    key = "TargetFile" if provider == "gemini" else "file_path"
    event = {"cwd": str(worktree), "tool_input": {key: str(path)}}
    result = subprocess.run(
        ["bash", str(_guard(provider, tmp_path))],
        input=json.dumps(event),
        text=True,
        capture_output=True,
        cwd=worktree,
        env={
            **os.environ,
            "CLAUDE_PROJECT_DIR": str(worktree),
            "GEMINI_PROJECT_DIR": str(worktree),
        },
    )
    expected = 0 if case in {"own_alias", "healthy", "outside"} else 2
    assert result.returncode == expected, result.stderr


@pytest.mark.parametrize("provider", ["claude", "codex", "gemini"])
@pytest.mark.parametrize(
    "filename",
    [
        "my file.py",
        pytest.param(
            "first.py\nsecond.py",
            marks=pytest.mark.skipif(os.name == "nt", reason="Unix filename"),
        ),
    ],
)
def test_formatter_preserves_paths_and_skips_symlink_escape(repos, provider, filename):
    if provider != "gemini" and not HAS_JQ:
        pytest.skip("Claude and Codex formatter hooks require jq")
    main, worktree = repos
    target = worktree / filename
    for component in filename.splitlines():
        (worktree / component).touch()
    target.write_text("x=1")
    (main / "outside.py").write_text("x=1")
    (worktree / "escape.py").symlink_to(main / "outside.py")
    ruff = main / ".venv/Scripts/ruff.exe"
    ruff.parent.mkdir(parents=True)
    ruff.write_text('#!/bin/sh\nprintf "%s\\0" "$@" >> calls\n')
    ruff.chmod(0o755)
    key = "TargetFile" if provider == "gemini" else "file_path"
    for path in ["escape.py", target.name]:
        result = subprocess.run(
            ["bash", str(ROOT / f".{provider}/hooks/ruff-format.sh")],
            input=json.dumps({"cwd": str(worktree), "tool_input": {key: path}}),
            env={
                **os.environ,
                "CLAUDE_PROJECT_DIR": str(worktree),
                "GEMINI_PROJECT_DIR": str(worktree),
            },
            cwd=worktree,
            text=True,
            capture_output=True,
        )
        assert result.returncode == 0, result.stderr
    operation, flag, path, end = (worktree / "calls").read_text().split("\0")
    assert (operation, flag, end) == ("format", "--no-cache", "")
    # The hook emits forward slashes and folds case on native Windows.
    assert Path(path) == target


@pytest.mark.skipif(not HAS_JQ, reason="Codex formatter hook requires jq")
def test_codex_formatter_handles_multiple_patch_paths_once(repos):
    _, worktree = repos
    names = ["first.py", "file two.py"]
    for name in names:
        (worktree / name).touch()
    ruff = worktree / ".venv/bin/ruff"
    ruff.parent.mkdir(parents=True)
    ruff.write_text('#!/bin/sh\nprintf "%s\\n" "$3" >> calls\n')
    ruff.chmod(0o755)
    patch = "\n".join(
        ["*** Begin Patch", *(f"*** Update File: {name}" for name in names * 2), "*** End Patch"]
    )
    subprocess.run(
        ["bash", str(ROOT / ".codex/hooks/ruff-format.sh")],
        input=json.dumps({"cwd": str(worktree), "tool_input": {"command": patch}}),
        cwd=worktree,
        text=True,
        check=True,
    )
    calls = (worktree / "calls").read_text().splitlines()
    assert [Path(path) for path in calls] == [worktree / name for name in names]


def _merge_hook(provider, worktree, metadata, response):
    stub = worktree / ".test-gh"
    stub.mkdir(exist_ok=True)
    (stub / "pr.json").write_text(json.dumps(metadata))
    (stub / "gh").write_text('#!/bin/sh\ncat "$(dirname "$0")/pr.json"\n')
    (stub / "gh").chmod(0o755)
    event = {
        "tool_input": {"command": "gh pr merge 1 --auto --squash"},
        "cwd": str(worktree),
        "tool_response": response,
    }
    return subprocess.run(
        ["bash", str(ROOT / f".{provider}/hooks/post-pr-merge.sh")],
        input=json.dumps(event),
        text=True,
        capture_output=True,
        cwd=worktree,
        env={
            **os.environ,
            "CLAUDE_PROJECT_DIR": str(worktree),
            "PATH": f"{stub}{os.pathsep}{os.environ['PATH']}",
        },
    )


@pytest.mark.skipif(not HAS_JQ, reason="Merge hooks require jq to verify the PR")
@pytest.mark.parametrize("provider", ["claude", "codex"])
@pytest.mark.parametrize(
    "case",
    [
        "queued",
        "wrong_head",
        "wrong_base",
        "no_merge",
        "failed",
        "newer_main",
        "offline",
        "matching",
        "symlink",
        "linked_parent_data",
        "linked_parent_splits",
        "linked_parent_file",
        "linked_worktree_file",
        "docs",
        "sealed_parent",
        "sealed_worktree",
    ],
)
def test_only_matching_completed_merge_promotes_splits(repos, provider, case):
    main, worktree = repos
    if case == "docs":
        (main / "README.md").write_text("docs")
        _git(main, "add", "README.md")
        _git(main, "commit", "-m", "documentation only")
        _git(main, "push", "origin", "main")
        _git(worktree, "merge", "--ff-only", "main")
    elif case == "offline":
        _git(main, "remote", "set-url", "origin", str(main / "missing-remote.git"))
    elif case == "symlink":
        shutil.rmtree(worktree / "data/splits")
        (worktree / "data/splits").symlink_to(main / "data/splits")
    elif case.startswith("linked_"):
        # A single linked file must prevent the entire promotion, even if
        # earlier files in the copy order are regular local parquets.
        link = {
            "linked_parent_data": main / "data",
            "linked_parent_splits": main / "data/splits",
            "linked_parent_file": main / "data/splits/test.parquet",
            "linked_worktree_file": worktree / "data/splits/test.parquet",
        }[case]
        external = main.parent / "external"
        link.rename(external)
        link.symlink_to(external, target_is_directory=external.is_dir())
    elif case == "sealed_parent":
        (main / "data/splits/release-inputs.json").write_text("{}")
    elif case == "sealed_worktree":
        (worktree / "data/raw").mkdir()
        (worktree / "data/raw/.release.json").write_text("{}")

    head = _git(worktree, "rev-parse", "HEAD")
    metadata = {
        "state": "MERGED",
        "baseRefName": "main",
        "headRefOid": head,
        "mergeCommit": {"oid": head},
    }
    response = "" if provider == "codex" else {"stdout": "merge queued", "interrupted": False}
    if case == "queued":
        (worktree / "unmerged.py").write_text("VALUE = 2\n")
        _git(worktree, "add", "unmerged.py")
        _git(worktree, "commit", "-m", "unmerged fixture")
        metadata.update(
            state="OPEN", headRefOid=_git(worktree, "rev-parse", "HEAD"), mergeCommit=None
        )
    elif case == "wrong_head":
        metadata["headRefOid"] = "0" * 40
    elif case == "wrong_base":
        metadata["baseRefName"] = "another-branch"
    elif case == "no_merge":
        metadata["mergeCommit"] = None
    elif case == "failed":
        response = {"exit_code": 1, "stdout": "merge failed"}
    elif case == "newer_main":
        (main / "src/features/later.py").write_text("VALUE = 3\n")
        _git(main, "add", ".")
        _git(main, "commit", "-m", "later fixture")
        _git(main, "push", "origin", "main")
    result = _merge_hook(provider, worktree, metadata, response)
    assert result.returncode == 0, result.stderr
    expected = "candidate" if case == "matching" else "approved"
    assert {
        (main / f"data/splits/{split}.parquet").read_text() for split in ["train", "val", "test"]
    } == {expected}
    if case == "matching":
        assert (
            "splits promote: copied"
            in json.loads(result.stdout)["hookSpecificOutput"]["additionalContext"]
        )
    else:
        assert "splits promote: copied" not in result.stdout
    if case == "newer_main":
        assert "verified merge" in result.stderr
    elif case == "offline":
        assert "could not refresh main" in result.stderr
    elif case.startswith("sealed"):
        assert "sealed data" in result.stderr
    elif case.startswith("linked_"):
        assert "symlink" in result.stderr
        assert link.is_symlink()
