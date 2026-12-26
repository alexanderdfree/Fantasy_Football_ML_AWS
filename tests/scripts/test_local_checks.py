"""Exercise local Git selection, command dispatch and automatic single-file mode."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import pytest_xdist_auto_num_workers
from src.scripts import local_checks

pytestmark = pytest.mark.unit


def test_diff_includes_commits_both_rename_paths_index_worktree_and_new_files(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    def git(*args):
        subprocess.run(["git", *args], check=True, capture_output=True)

    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.test")
    git("config", "commit.gpgsign", "false")
    for name in ("rb", "wr", "te", "k"):
        Path(name).mkdir()
        Path(name, "one.py").touch()
    Path(".gitignore").write_text("*.ignored\n")
    git("add", ".")
    git("commit", "-m", "base")
    git("switch", "-c", "topic")
    git("mv", "rb/one.py", "wr/moved.py")
    git("commit", "-m", "move")
    Path("te/one.py").write_text("staged")
    git("add", "te/one.py")
    Path("te/one.py").write_text("")  # Counters the staged change.
    Path("k/one.py").unlink()
    Path("new file.py").touch()
    Path("noise.ignored").touch()
    assert local_checks.changed_files("main") == {
        "rb/one.py",
        "wr/moved.py",
        "te/one.py",
        "k/one.py",
        "new file.py",
    }


def test_mixed_scopes_use_one_pytest_process_and_one_fixture_check():
    plan = local_checks.commands({"src/contracts/api.py", "src/rb/features.py"}, full=False)
    assert [cmd[2] for cmd in plan] == [
        "ruff",
        "ruff",
        "src.contracts.export",
        "unittest",
        "pytest",
    ]
    assert plan[-1][6:] == [
        "--durations=25",
        "tests/",
        "--ignore=tests/qb",
        "--ignore=tests/wr",
        "--ignore=tests/te",
        "--ignore=tests/k",
        "--ignore=tests/dst",
    ]


@pytest.mark.parametrize(
    "dashboard", ["src/serving/frontend/src/App.jsx", "src/serving/static/js/app.js"]
)
def test_frontend_and_position_union(dashboard):
    plan = local_checks.commands({dashboard, "tests/dst/test_features.py"}, full=False)
    assert plan[2][:2] == ["node", "--test"]
    assert "tests/dst/" in plan[-1]
    assert "tests/serving/" in plan[-1]
    assert "tests/test_client_fixture_generation.py" in plan[-1]
    assert "tests/rb/" not in plan[-1]


def test_docs_run_ruff_and_guidance_changes_also_check_links():
    assert len(local_checks.commands({"README.md"}, full=False)) == 2
    assert local_checks.commands({"AGENTS.md"}, full=False)[-1][-1] == "tests/test_agent_context.py"


@pytest.mark.parametrize(
    "files,full",
    [
        ({"src/qb/features.py", "unclassified.file"}, False),
        ({"src/shared/pipeline.py"}, False),
        ({"README.md"}, True),
    ],
)
def test_whole_suite_fallback(files, full):
    command = local_checks.commands(files, full=full)[-1]
    assert command[2:5] == ["pytest", "-m", "unit"]
    assert command[-1] == "tests/"
    assert not any(arg.startswith("--ignore") for arg in command)


def test_missing_base_dry_run_is_conservative(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    frontend = tmp_path / "src/serving/frontend/tests"
    frontend.mkdir(parents=True)
    (frontend / "view.test.js").touch()
    monkeypatch.setattr(sys, "argv", ["local_checks", "--dry-run", "--base", "missing"])
    assert local_checks.main() == 0
    output = capsys.readouterr()
    assert "Cannot determine" in output.err
    assert "node --test" in output.out
    assert "view.test.js" in output.out
    assert "src.contracts.export --check" in output.out
    assert "unittest discover" in output.out
    assert "pytest -m unit" in output.out
    assert "--ignore" not in output.out


def test_clean_tree_runs_all_python_units_without_requiring_node():
    plan = local_checks.commands(set(), full=False)
    assert [cmd[2] for cmd in plan] == ["ruff", "ruff", "pytest"]
    assert plan[-1][-1] == "tests/"


def test_failed_lint_stops_before_pytest(monkeypatch):
    calls = []
    monkeypatch.setattr(sys, "argv", ["local_checks"])
    monkeypatch.setattr(local_checks, "changed_files", lambda base: {"src/te/config.py"})

    def fail(command):
        calls.append(command)
        return SimpleNamespace(returncode=23)

    monkeypatch.setattr(subprocess, "run", fail)
    assert local_checks.main() == 23
    assert calls == [[sys.executable, "-m", "ruff", "check", "--no-cache", "."]]


def test_single_file_optimization_only_applies_to_local_loadfile_auto(tmp_path, monkeypatch):
    (tmp_path / "test_a.py").touch()
    config = SimpleNamespace(
        args=["test_a.py::test_one"],
        invocation_params=SimpleNamespace(dir=tmp_path),
        option=SimpleNamespace(numprocesses="auto", dist="loadfile"),
    )
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_AUTO_NUM_WORKERS", raising=False)
    assert pytest_xdist_auto_num_workers(config) == 0
    config.args = ["test_a.py", "test_b.py"]
    assert pytest_xdist_auto_num_workers(config) is None
    config.args = ["."]
    assert pytest_xdist_auto_num_workers(config) is None
    config.args = ["test_a.py"]
    config.option.dist = "worksteal"
    assert pytest_xdist_auto_num_workers(config) is None
    config.option.dist = "loadfile"
    monkeypatch.setenv("CI", "true")
    assert pytest_xdist_auto_num_workers(config) is None
    monkeypatch.delenv("CI")
    monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", "2")
    assert pytest_xdist_auto_num_workers(config) is None
