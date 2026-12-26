"""Exercise the real workflow scopes on linear histories and PR merge previews."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(sys.platform == "win32", reason="CI detection requires Bash"),
]


def _git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-qb", "main")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "user.email", "test@example.com")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/docs-only.sh", tmp_path / "scripts")
    _git(tmp_path, "commit", "--allow-empty", "-qm", "base")
    return tmp_path


def _commit(repo, name, subject):
    path = repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("change\n")
    _git(repo, "add", name)
    _git(repo, "commit", "-qm", subject)


def _scope(repo, workflow="tests", job="detect", **env):
    doc = yaml.safe_load((ROOT / f".github/workflows/{workflow}.yml").read_text())
    step = next(s for s in doc["jobs"][job]["steps"] if s.get("id") in {"scope", "check"})
    output = repo / "outputs"
    output.write_text("")
    subprocess.run(
        ["bash", "-e", "-c", step["run"]],
        cwd=repo,
        env={**os.environ, "GITHUB_OUTPUT": str(output), "PYTHONPATH": str(ROOT), **env},
        check=True,
    )
    return dict(line.split("=", 1) for line in output.read_text().splitlines())


@pytest.mark.parametrize(
    "subject,expected",
    [
        ("feat: app", ["serving"]),
        ("feat: app\n\ndescribe [docs-only] in prose", ["serving"]),
        ("[docs-only] comments", []),
        ("docs: squash\n\n* [docs-only] comments\n* rewrap", []),
    ],
)
def test_pr_excludes_unrelated_main_subjects_and_paths(repo, subject, expected):
    # The event base can lag HEAD^1. Including the main commit here caused
    # an unrelated PR to skip its test matrix and falsely pass (#367).
    _git(repo, "checkout", "-qb", "pr")
    _commit(repo, "src/serving/app.py", subject)
    _git(repo, "checkout", "-q", "main")
    _commit(repo, "src/qb/config.py", "[docs-only] explain config")
    _git(repo, "merge", "-q", "--no-ff", "-m", "Merge pr", "pr")
    assert json.loads(_scope(repo)["shards"]) == expected


@pytest.mark.parametrize("tagged", [False, True])
def test_linear_push_and_manual_override(repo, tagged):
    _commit(repo, "src/dst/config.py", "[docs-only] comment" if tagged else "change config")
    assert json.loads(_scope(repo)["shards"]) == ([] if tagged else ["DST"])
    assert _scope(repo, "_detect-positions", EVENT="workflow_run")["positions"] == (
        "" if tagged else "DST"
    )
    assert (
        _scope(repo, "_detect-positions", EVENT="workflow_dispatch", INPUT_POSITIONS="RB")[
            "positions"
        ]
        == "RB"
    )


def test_image_scan_checks_whole_push_but_dispatch_always_builds(repo):
    before = _git(repo, "rev-parse", "HEAD")
    _commit(repo, "src/dst/config.py", "[docs-only] explain config")
    _commit(repo, "notes.md", "follow-up")
    env = dict(MERGE_SHA=_git(repo, "rev-parse", "HEAD"), BEFORE_SHA=before)
    assert (
        _scope(repo, "batch-image", "check-docs-only", EVENT_NAME="push", **env)["skip"] == "true"
    )
    assert (
        _scope(repo, "batch-image", "check-docs-only", EVENT_NAME="workflow_dispatch", **env)[
            "skip"
        ]
        == "false"
    )


def test_bundle_verification_runs_even_on_opt_out(repo):
    _commit(repo, "src/serving/frontend/app.jsx", "[docs-only] explain app")
    assert _scope(repo) == {"frontend": "true", "shards": "[]"}


def test_first_commit_defaults_and_invalid_dispatch(repo):
    from src.scripts.scope_positions import ALL_POSITIONS, ALL_TEST_SHARDS

    assert json.loads(_scope(repo)["shards"]) == list(ALL_TEST_SHARDS)
    for event in ("workflow_run", "workflow_dispatch"):
        result = _scope(repo, "_detect-positions", EVENT=event, INPUT_POSITIONS="")
        assert result["positions"].split() == list(ALL_POSITIONS)
    with pytest.raises(subprocess.CalledProcessError):
        _scope(repo, "_detect-positions", EVENT="workflow_dispatch", INPUT_POSITIONS="K; BAD")
