"""Tests for src/scripts/scope_positions.py — train-detect path → positions map.

Pins the contract called out of ``.github/workflows/train-batch.yml`` and
``train-ec2.yml``: tests/ stripping, global-trigger fan-out, per-position
scoping, path anchoring. A regression here would silently over- or
under-retrain in CI and burn GPU-hours or ship stale models, so the cases
below are intentionally thorough.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scripts import local_checks, scope_positions  # noqa: E402

pytestmark = pytest.mark.unit


ALL_SIX = ["QB", "RB", "WR", "TE", "K", "DST"]


@pytest.mark.parametrize("package", ["prediction", "training", "evaluation", "data/providers"])
def test_numerical_package_moves_preserve_full_dependency_scope(package):
    path = f"src/{package}/new_module.py"
    assert scope_positions.compute_positions([path]) == ALL_SIX
    assert scope_positions.compute_test_shards([path]) == list(scope_positions.ALL_TEST_SHARDS)
    assert scope_positions.compute_benchmark_scope([path])["shared"] is True


@pytest.mark.parametrize(
    "path",
    [
        "src/artifacts/model_sync.py",
        "src/artifacts/gc.py",
        "src/contracts/comparison.py",
    ],
)
def test_transport_and_http_packages_scope_serving_and_shared_without_retraining(path):
    assert scope_positions.compute_positions([path]) == []
    assert scope_positions.compute_test_shards([path]) == ["serving", "shared"]
    scope = scope_positions.compute_benchmark_scope([path])
    assert scope["shared"] is False
    assert scope["exempt"] == [path]


def test_orchestration_package_runs_shared_tests_without_numerical_retrain():
    path = "src/orchestration/build_plan.py"
    assert scope_positions.compute_positions([path]) == []
    assert scope_positions.compute_test_shards([path]) == ["shared"]


# --------------------------------------------------------------------------
# Empty / filter-only inputs — should return [] (skip training)
# --------------------------------------------------------------------------


class TestEmptyOrFiltered:
    def test_empty_input(self):
        assert scope_positions.compute_positions([]) == []

    def test_tests_only_single(self):
        assert scope_positions.compute_positions(["tests/qb/test_features.py"]) == []

    def test_tests_only_shared(self):
        assert scope_positions.compute_positions(["tests/shared/test_pipeline.py"]) == []

    def test_tests_only_multiple(self):
        assert (
            scope_positions.compute_positions(
                ["tests/qb/test_a.py", "tests/rb/test_b.py", "tests/shared/test_c.py"]
            )
            == []
        )

    def test_top_level_docs(self):
        assert scope_positions.compute_positions(["README.md"]) == []

    def test_docs_dir(self):
        assert scope_positions.compute_positions(["docs/batch_design.md"]) == []

    def test_random_top_level(self):
        # Files that match neither global nor per-position patterns don't
        # trigger retraining. Train detect ignores them; tests.yml detect
        # falls back to "all shards" for safety, but that's its own logic.
        assert scope_positions.compute_positions(["pyproject.toml"]) == []
        assert scope_positions.compute_positions([".gitignore"]) == []


# --------------------------------------------------------------------------
# Global triggers — each pattern should fan out to all six
# --------------------------------------------------------------------------


class TestGlobalTriggers:
    @pytest.mark.parametrize(
        "path",
        [
            "src/shared/pipeline.py",
            "src/shared/team_box_score.py",  # the e62807e trigger
            "src/batch/train.py",
            "src/data/loader.py",
            "src/features/foo.py",
            "src/config.py",
            # src/__init__.py is a top-level global like src/config.py — a
            # package-level constant or re-export added there affects every
            # position. Previously omitted from the train-mode regex (it
            # only matched src/config.py), so an edit silently skipped the
            # retrain; the train-detect path now mirrors the test-detect
            # regex's ^src/(__init__|config)\.py$.
            "src/__init__.py",
            "requirements.txt",
        ],
    )
    def test_global_path_fans_out_to_all_six(self, path):
        assert scope_positions.compute_positions([path]) == ALL_SIX

    def test_global_wins_over_per_position(self):
        # A diff that touches both a global path AND a single position dir
        # must retrain all six (shared change might invalidate every model).
        assert (
            scope_positions.compute_positions(["src/shared/pipeline.py", "src/qb/features.py"])
            == ALL_SIX
        )

    def test_global_wins_with_tests_present(self):
        assert (
            scope_positions.compute_positions(
                ["tests/qb/test_x.py", "src/shared/models.py", "src/qb/foo.py"]
            )
            == ALL_SIX
        )


# --------------------------------------------------------------------------
# Per-position scoping — each pos's dir scopes to that pos only
# --------------------------------------------------------------------------


class TestPerPositionScoping:
    @pytest.mark.parametrize("pos", ALL_SIX)
    def test_single_position_dir(self, pos):
        assert scope_positions.compute_positions([f"src/{pos.lower()}/features.py"]) == [pos]

    def test_two_positions(self):
        assert scope_positions.compute_positions(["src/qb/features.py", "src/rb/config.py"]) == [
            "QB",
            "RB",
        ]

    def test_all_six_per_position_dirs(self):
        # Touching every per-position dir without any global hit produces
        # the same list as a global hit (a sanity convergence check).
        assert (
            scope_positions.compute_positions([f"src/{p.lower()}/x.py" for p in ALL_SIX]) == ALL_SIX
        )

    def test_position_order_preserved(self):
        # Output ordering matches ALL_POSITIONS order, not the input order.
        # The workflow consumes this as a space-separated list and the order
        # affects log readability; deterministic output also helps diffing.
        result = scope_positions.compute_positions(
            ["src/dst/features.py", "src/qb/features.py", "src/k/features.py"]
        )
        assert result == ["QB", "K", "DST"]

    def test_position_dir_and_test_dir_strips_tests(self):
        # tests/qb/ is stripped; src/qb/ stays → only QB retrains.
        assert scope_positions.compute_positions(
            ["src/qb/features.py", "tests/qb/test_features.py"]
        ) == ["QB"]


# --------------------------------------------------------------------------
# Non-training src/ subdirs — should NOT trigger retraining
# --------------------------------------------------------------------------


class TestNonTrainingSrcDirs:
    @pytest.mark.parametrize(
        "path",
        [
            "src/scripts/promote.py",
            "src/scripts/scope_positions.py",
            "src/serving/app.py",
            "src/benchmarking/benchmark.py",
            "src/tuning/tune_lgbm.py",
            "src/tuning/launch_tune.py",  # moved from src/batch/ — see PR #280 retrospective
            "src/analysis/error_analysis.py",
        ],
    )
    def test_non_training_src_dir_returns_empty(self, path):
        # These dirs ship code that doesn't affect model training output
        # (serving, scripts, post-hoc analysis). The train detect job
        # correctly excludes them — verify the script does too.
        assert scope_positions.compute_positions([path]) == []


# --------------------------------------------------------------------------
# src/batch/ tune/ablate carve-out — hardening against the PR #280 regression
# --------------------------------------------------------------------------


class TestSrcBatchTuneAblateExcluded:
    """Files inside ``src/batch/`` whose name contains ``tune`` or ``ablate``
    are tuning/ablation infrastructure. They must NOT trigger a retrain.

    PR #280 (``chore(tuning): address second-round review nits``) touched
    ``src/batch/launch_tune.py`` and triggered a full 6-position retrain on
    AWS Batch — a wasteful false positive that motivated this carve-out and
    the file move to ``src/tuning/launch_tune.py``. The lookahead inside
    the regex (`(?!.*(?:tune|ablate))`) is belt-and-suspenders against a
    future file accidentally placed back under ``src/batch/``.
    """

    @pytest.mark.parametrize(
        "path",
        [
            "src/batch/launch_tune.py",  # original PR #280 file (now moved)
            "src/batch/tune_lgbm.py",  # hypothetical future move
            "src/batch/retune_helper.py",  # any tune-named helper
            "src/batch/ablate_thing.py",  # ablation studies
            "src/batch/sub/tune_thing.py",  # nested
        ],
    )
    def test_src_batch_tune_named_files_excluded(self, path):
        assert scope_positions.compute_positions([path]) == []

    @pytest.mark.parametrize(
        "path",
        [
            "src/batch/train.py",
            "src/batch/__init__.py",
            # "turnaround" contains "tur..." but NOT "tune" as a substring —
            # confirms the regex doesn't false-match on similar-looking names.
            "src/batch/turnaround.py",
            # Precision: the launch.py/benchmark.py carve-out is an EXACT
            # basename match, so a differently-named file still fans out.
            "src/batch/benchmark_runner.py",
        ],
    )
    def test_src_batch_real_training_still_triggers(self, path):
        assert scope_positions.compute_positions([path]) == ALL_SIX

    @pytest.mark.parametrize(
        "path",
        [
            "src/batch/launch.py",
            "src/batch/benchmark.py",
            # the local image build/push helper — packaging only, never trains (#362 F13)
            "src/batch/build_and_push.sh",
        ],
    )
    def test_src_batch_orchestration_files_excluded(self, path):
        # launch.py (job submission) and benchmark.py (read-only post-hoc
        # benchmark aggregation) never change a model artifact, so editing them
        # must NOT trigger a 6-position GPU retrain. Exact-basename match —
        # benchmark_runner.py above still fans out.
        assert scope_positions.compute_positions([path]) == []

    def test_mixed_tune_and_train_triggers(self):
        # A diff that touches both a tuning file AND a real training file
        # in src/batch/ must still retrain all six — the training change is
        # what matters; the tuning file is just along for the ride.
        assert (
            scope_positions.compute_positions(["src/batch/launch_tune.py", "src/batch/train.py"])
            == ALL_SIX
        )

    def test_tune_file_alone_no_retrain(self):
        # Sanity: the literal PR #280 scope (just src/batch/launch_tune.py
        # before the file move) would produce an empty list under the new
        # regex. Documents the regression.
        assert scope_positions.compute_positions(["src/batch/launch_tune.py"]) == []


# --------------------------------------------------------------------------
# Path-anchor sanity — defensive checks against accidental substring matches
# --------------------------------------------------------------------------


class TestPathAnchoring:
    def test_vendored_src_qb_does_not_match(self):
        # If a vendor tree mirrored our layout, we still wouldn't want to
        # treat its changes as ours.
        assert scope_positions.compute_positions(["vendor/src/qb/features.py"]) == []

    def test_position_dir_prefix_collision(self):
        # `src/qbsub/` is not `src/qb/`; the trailing slash on the prefix
        # check prevents an off-by-one. Same idea for `src/datasets/`.
        assert scope_positions.compute_positions(["src/qbsub/foo.py"]) == []
        assert scope_positions.compute_positions(["src/datasets/foo.py"]) == []

    def test_global_anchor_not_substring(self):
        # `infra/src/shared/x.py` shouldn't match the global pattern.
        assert scope_positions.compute_positions(["infra/src/shared/x.py"]) == []

    def test_config_py_match_is_exact(self):
        # `src/qb/config.py` should NOT match the `src/config.py` global,
        # only the per-position rule for QB.
        assert scope_positions.compute_positions(["src/qb/config.py"]) == ["QB"]

    def test_init_py_match_is_exact(self):
        # `src/__init__.py` is a top-level global → all six. A per-position
        # `src/qb/__init__.py` is NOT the top-level global; it matches only
        # the per-position prefix rule for QB (the `^src/(__init__|config)`
        # alternation is anchored with a trailing `$`, so `src/qb/__init__.py`
        # can't satisfy it).
        assert scope_positions.compute_positions(["src/__init__.py"]) == ALL_SIX
        assert scope_positions.compute_positions(["src/qb/__init__.py"]) == ["QB"]

    def test_requirements_dev_does_not_trigger_global(self):
        # Only top-level `requirements.txt` is the global; dev/test variants
        # affect the test image but not what trains. (`requirements-dev.txt`
        # is consumed by tests.yml and the train *job*, not the *detect*.)
        assert scope_positions.compute_positions(["requirements-dev.txt"]) == []


# --------------------------------------------------------------------------
# CLI smoke tests — exercise the actual __main__ entry point
# --------------------------------------------------------------------------


class TestCLI:
    def _run(self, stdin: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "src.scripts.scope_positions"],
            input=stdin,
            capture_output=True,
            text=True,
            cwd=str(PROJECT_ROOT),
            check=False,
        )

    def test_cli_multi_position(self):
        result = self._run("src/qb/features.py\nsrc/rb/config.py\n")
        assert result.returncode == 0
        assert result.stdout == "QB RB\n"
        assert result.stderr == ""

    def test_cli_global_trigger(self):
        result = self._run("src/shared/pipeline.py\n")
        assert result.returncode == 0
        assert result.stdout == "QB RB WR TE K DST\n"

    def test_cli_empty_input_empty_output(self):
        result = self._run("")
        assert result.returncode == 0
        assert result.stdout == ""

    def test_cli_tests_only_empty_output(self):
        result = self._run("tests/qb/test_x.py\ntests/shared/test_y.py\n")
        assert result.returncode == 0
        assert result.stdout == ""

    def test_cli_blank_lines_ignored(self):
        # `git diff --name-only` shouldn't emit blanks, but the bash invocation
        # `printf '%s\n' $files` collapses whitespace in ways that have caused
        # off-by-one issues elsewhere; defensive.
        result = self._run("\nsrc/qb/x.py\n\nsrc/dst/y.py\n\n")
        assert result.returncode == 0
        assert result.stdout == "QB DST\n"


# --------------------------------------------------------------------------
# Drift guard — keep the hardcoded list in sync with src.shared.registry
# --------------------------------------------------------------------------


class TestRegistryDriftGuard:
    def test_all_positions_matches_registry(self):
        # scope_positions.py hardcodes ALL_POSITIONS so it stays dep-free
        # (no `from src.shared.registry import ...`, which would pull torch
        # via aggregate_targets). This test runs in the `shared` shard which
        # already has torch, so we can do the equality check here.
        from src.shared.registry import ALL_POSITIONS as REG_ALL

        assert tuple(REG_ALL) == scope_positions.ALL_POSITIONS, (
            "src.shared.registry.ALL_POSITIONS and "
            "src.scripts.scope_positions.ALL_POSITIONS have drifted. "
            "Update scope_positions.ALL_POSITIONS (and the detect jobs' "
            'fallback `ALL="..."` lists) to match.'
        )

    def test_all_positions_matches_position_enum(self):
        """``Position`` enum is the canonical source of truth; this guard
        pins ``scope_positions.ALL_POSITIONS`` to its value set so adding,
        removing, or renaming a position has to touch the enum first."""
        from src.shared.position import Position

        assert tuple(p.value for p in Position) == scope_positions.ALL_POSITIONS, (
            "src.shared.position.Position members and "
            "src.scripts.scope_positions.ALL_POSITIONS have drifted. "
            "Update the Position enum first; scope_positions stays "
            "dep-free for the CI detect job."
        )


# --------------------------------------------------------------------------
# compute_test_shards — tests.yml `detect` path → matrix shards
# --------------------------------------------------------------------------


ALL_EIGHT = list(scope_positions.ALL_TEST_SHARDS)


class TestComputeTestShards:
    @pytest.mark.parametrize(
        "files",
        [
            ["README.md"],
            ["docs/batch_design.md"],
            ["benchmark_history/2026-05-21T05-00-00Z.json"],
            [".gitignore"],
            ["LICENSE"],
            [".github/ISSUE_TEMPLATE/bug.md"],
            ["README.md", "docs/batch_design.md", ".gitignore", "LICENSE"],
        ],
    )
    def test_docs_only_returns_empty(self, files):
        assert scope_positions.compute_test_shards(files) == []

    def test_benchmark_history_markdown_is_docs_only_not_all_shards(self):
        assert scope_positions.compute_test_shards(["benchmark_history/README.md"]) == []

    @pytest.mark.parametrize(
        "path",
        [
            "src/shared/pipeline.py",
            "src/data/loader.py",
            "src/features/foo.py",
            "src/__init__.py",
            "src/config.py",
            "conftest.py",
            "tests/conftest.py",
            "tests/_pipeline_e2e_utils.py",
            "tests/shared/position_fixtures.py",
            "tests/shared/test_position_models.py",
            "tests/__init__.py",
            "tests/fixtures/snap.parquet",
            "pyproject.toml",
            "requirements.txt",
            "requirements-dev.txt",
            ".github/workflows/tests.yml",
        ],
    )
    def test_global_path_fans_out_to_all_eight(self, path):
        assert scope_positions.compute_test_shards([path]) == ALL_EIGHT

    @pytest.mark.parametrize(
        "pos",
        ["QB", "RB", "WR", "TE", "K", "DST"],
    )
    def test_single_position_from_src(self, pos):
        assert scope_positions.compute_test_shards([f"src/{pos.lower()}/features.py"]) == [pos]

    @pytest.mark.parametrize(
        "path,expected",
        [
            ("tests/qb/test_features.py", ["QB"]),
            ("tests/rb/test_features.py", ["RB"]),
            ("tests/wr/test_features.py", ["WR"]),
            ("tests/te/test_features.py", ["TE"]),
            ("tests/k/test_features.py", ["K"]),
            ("tests/dst/test_run_pipeline.py", ["DST"]),
        ],
    )
    def test_single_position_from_tests(self, path, expected):
        assert scope_positions.compute_test_shards([path]) == expected

    def test_multiple_positions_ordered(self):
        assert scope_positions.compute_test_shards(
            ["src/qb/features.py", "tests/wr/test_x.py"]
        ) == ["QB", "WR"]

    def test_position_order_matches_all_positions(self):
        result = scope_positions.compute_test_shards(
            ["src/dst/features.py", "src/qb/features.py", "src/k/features.py"]
        )
        assert result == ["QB", "K", "DST"]

    @pytest.mark.parametrize(
        "path",
        [
            "src/batch/launch.py",
            "src/scripts/promote.py",
            "src/benchmarking/benchmark.py",
            "src/tuning/tune_lgbm.py",
            "src/analysis/error_analysis.py",
            "tests/batch/test_foo.py",
            "tests/scripts/test_foo.py",
            "tests/analysis/test_foo.py",
            "tests/tuning/test_foo.py",
            "tests/integration/test_foo.py",
            "tests/shared/test_foo.py",
            "tests/test_top_level.py",
        ],
    )
    def test_shared_shard(self, path):
        assert scope_positions.compute_test_shards([path]) == ["shared"]

    @pytest.mark.parametrize(
        "path",
        [
            "src/serving/app.py",
            "src/serving/state.py",
            "src/serving/routes.py",
            "src/serving/wiki.py",
            "tests/test_app.py",
            "tests/test_app_boot.py",
            "tests/test_app_comparison.py",
            "tests/test_app_warm.py",
            "tests/serving/test_state.py",
        ],
    )
    def test_serving_shard(self, path):
        assert scope_positions.compute_test_shards([path]) == ["serving"]

    def test_top_level_non_serving_py_still_shared(self):
        for p in [
            "tests/test_data_loader.py",
            "tests/test_engineer.py",
            "tests/test_pipeline_e2e.py",
            "tests/test_invariants.py",
        ]:
            assert scope_positions.compute_test_shards([p]) == ["shared"], p

    def test_nested_test_app_lookalike_falls_back_to_all_eight(self):
        # Anchored regexes: tests/sub/test_app_x.py matches neither serving
        # (^tests/test_app...) nor shared (not a top-level *.py, dir not listed)
        # -> conservative all-eight fallback, NOT ["shared"].
        assert scope_positions.compute_test_shards(["tests/sub/test_app_x.py"]) == ALL_EIGHT

    def test_position_plus_shared(self):
        assert scope_positions.compute_test_shards(
            ["src/qb/features.py", "src/batch/launch.py"]
        ) == ["QB", "shared"]

    def test_position_plus_serving(self):
        assert scope_positions.compute_test_shards(
            ["src/qb/features.py", "src/serving/app.py"]
        ) == ["QB", "serving"]

    def test_position_serving_shared_ordered(self):
        assert scope_positions.compute_test_shards(
            ["src/qb/features.py", "src/serving/app.py", "src/batch/launch.py"]
        ) == ["QB", "serving", "shared"]

    def test_mixed_docs_and_code(self):
        assert scope_positions.compute_test_shards(["README.md", "src/qb/features.py"]) == ["QB"]

    @pytest.mark.parametrize(
        "files",
        [
            [".github/workflows/deploy.yml"],
            ["Dockerfile"],
            ["unrelated/path/file.py"],
        ],
    )
    def test_unmatched_falls_back_to_all_eight(self, files):
        assert scope_positions.compute_test_shards(files) == ALL_EIGHT

    def test_empty_input(self):
        assert scope_positions.compute_test_shards([]) == []

    @pytest.mark.parametrize(
        "path",
        [
            ".codex/config.toml",
            ".codex/hooks.json",
            ".claude/settings.json",
            ".gemini/settings.json",
            ".codex/hooks/pre-pr.sh",
            ".claude/hooks/lib.sh",
            ".gemini/hooks/guard-worktree-path.sh",
        ],
    )
    def test_tooling_uses_shared_without_changing_training_scope(self, path):
        assert scope_positions.compute_test_shards(["README.md", path]) == ["shared"]
        assert scope_positions.compute_positions([path]) == []
        assert scope_positions.compute_benchmark_scope([path]) == {
            "positions": [],
            "shared": False,
            "exempt": [],
        }

    @pytest.mark.parametrize("pos", ALL_SIX)
    def test_tooling_and_position_union(self, pos):
        assert scope_positions.compute_test_shards(
            [".codex/config.toml", f"src/{pos.lower()}/config.py"]
        ) == [pos, "shared"]

    def test_tooling_and_serving_union(self):
        assert scope_positions.compute_test_shards(
            [".claude/settings.json", "src/serving/routes.py"]
        ) == ["serving", "shared"]

    def test_tooling_does_not_narrow_global_runtime_changes(self):
        assert (
            scope_positions.compute_test_shards([".gemini/settings.json", "src/shared/training.py"])
            == ALL_EIGHT
        )

    @pytest.mark.parametrize(
        "path",
        [
            "src/packaging/execution_bundle.py",
            "infra/foundation/templates.py",
            "infra/warm_ami/plan.py",
            "scripts/maintenance/check_docs.py",
            "scripts/validation/unit_tests.py",
            ".hadolint.yaml",
            ".github/actionlint.yaml",
            ".github/workflows/infrastructure.yml",
            ".github/workflows/image-promote.yml",
            "tests/tooling/test_check_docs.py",
            "tests/infrastructure/test_foundation.py",
        ],
    )
    def test_devops_tooling_and_infra_scope_shared_without_retraining(self, path):
        assert scope_positions.compute_positions([path]) == []
        assert scope_positions.compute_test_shards([path]) == ["shared"]
        scope = scope_positions.compute_benchmark_scope([path])
        assert scope["shared"] is False and scope["positions"] == []

    @pytest.mark.parametrize("path", ["uv.lock", "Makefile"])
    def test_lockfile_and_makefile_run_all_shards_without_retraining(self, path):
        assert scope_positions.compute_positions([path]) == []
        assert scope_positions.compute_test_shards([path]) == ALL_EIGHT

    @pytest.mark.parametrize(
        "unknown",
        [
            "Dockerfile",
            ".github/workflows/deploy.yml",
            "scripts/train-local-parallel.sh",
            "scripts/pytest-fair.sh",
            ".codex/unknown.toml",
            ".codex/config.toml.backup",
            "nested/.codex/hooks/pre-pr.sh",
            "unrelated/path/file.py",
        ],
    )
    @pytest.mark.parametrize(
        "known", [".codex/config.toml", "src/qb/config.py", "tests/scripts/test_scope_positions.py"]
    )
    def test_unclassified_file_cannot_hide_in_a_scoped_diff(self, unknown, known):
        assert scope_positions.compute_test_shards([known, unknown]) == ALL_EIGHT
        assert scope_positions.compute_test_shards([unknown, known]) == ALL_EIGHT


@pytest.mark.parametrize(
    "changed_path,shard,expected_files",
    [
        (
            path,
            "serving",
            {
                "tests/test_app.py",
                "tests/test_app_boot.py",
                "tests/serving/test_state.py",
                # The fixture-currency gate rides along in the serving shard (and shared).
                "tests/test_client_fixture_generation.py",
            },
        )
        for path in ("src/serving/state.py", "tests/serving/test_state.py")
    ]
    + [
        (
            "tests/shared/test_helpers.py",
            "shared",
            {
                "tests/test_other.py",
                "tests/shared/test_helpers.py",
                "tests/test_client_fixture_generation.py",
            },
        )
    ]
    + [
        (f"src/{pos.lower()}/features.py", pos, {f"tests/{pos.lower()}/test_features.py"})
        for pos in ALL_SIX
    ],
)
def test_workflow_shard_paths_collect_the_detected_suite(
    tmp_path, monkeypatch, changed_path, shard, expected_files
):
    """Execute the CI resolver and collect its shell-expanded paths on a tiny test tree."""
    assert scope_positions.compute_test_shards([changed_path]) == [shard]
    workflow = yaml.safe_load((PROJECT_ROOT / ".github/workflows/tests.yml").read_text())
    step = next(
        item
        for item in workflow["jobs"]["test"]["steps"]
        if item.get("name") == "Resolve shard test paths and coverage flags"
    )
    all_files = {
        "tests/test_app.py",
        "tests/test_app_boot.py",
        "tests/serving/test_state.py",
        "tests/test_client_fixture_generation.py",
        "tests/test_other.py",
        "tests/shared/test_helpers.py",
        *(f"tests/{pos.lower()}/test_features.py" for pos in ALL_SIX),
    }
    for name in all_files:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("def test_probe():\n    pass\n")
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    output_path = tmp_path / "github-output"
    env = {
        **os.environ,
        "GITHUB_OUTPUT": str(output_path),
        "PYTEST_ADDOPTS": "",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
    }
    subprocess.run(
        ["bash", "-euo", "pipefail", "-c", step["run"].replace("${{ matrix.shard }}", shard)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    outputs = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
    # The local command must select the same paths as the workflow. Python
    # expands the serving glob itself because it never invokes a shell.
    monkeypatch.chdir(tmp_path)
    expected_args = []
    for arg in shlex.split(outputs["paths"]):
        if arg == "tests/test_app*.py":
            expected_args.extend(sorted(p.as_posix() for p in Path("tests").glob("test_app*.py")))
        else:
            expected_args.append(arg)
    assert local_checks.pytest_paths([shard]) == expected_args
    # The CI Run Tests step lets bash expand the resolver's paths, including the
    # top-level app glob and shared shard ignore options. Exercise that behavior.
    collected = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f"{shlex.quote(sys.executable)} -m pytest --collect-only -q "
            f"--import-mode=importlib -c pytest.ini {outputs['paths']}",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    node_ids = [line for line in collected.stdout.splitlines() if line.endswith("::test_probe")]
    assert set(node_ids) == {f"{name}::test_probe" for name in expected_files}
    assert len(node_ids) == len(expected_files), "a test must not be collected by duplicate paths"


# --------------------------------------------------------------------------
# compute_benchmark_scope — the pre-PR B2 gate's scoping (single source of
# truth consumed by src/scripts/pre_pr_bench_check.py via .claude/hooks/pre-pr.sh)
# --------------------------------------------------------------------------


class TestComputeBenchmarkScope:
    def _scope(self, files):
        return scope_positions.compute_benchmark_scope(files)

    def test_per_position_prefix_covers_every_file_shape(self):
        """Unlike the old hook case-statement (5 enumerated basenames), ANY
        file under src/{pos}/ scopes that position — __init__.py, diagnostic
        CLIs, and future additions included."""
        for f in (
            "src/qb/config.py",
            "src/qb/__init__.py",
            "src/qb/diagnose_outliers.py",
            "src/qb/heads.py",
        ):
            s = self._scope([f])
            assert s["positions"] == ["QB"], f
            assert not s["shared"]
            assert s["exempt"] == []

    def test_shared_paths_including_nested(self):
        for f in (
            "src/shared/pipeline.py",
            "src/shared/nn/deep.py",
            "src/data/sources/foo.py",
            "src/features/engineer.py",
            "src/config.py",
            "src/__init__.py",
        ):
            s = self._scope([f])
            assert s["shared"], f
            assert s["positions"] == []

    def test_exempt_paths_reported_not_gated(self):
        s = self._scope(["src/batch/train.py", "requirements.txt"])
        assert s["positions"] == []
        assert not s["shared"]
        assert s["exempt"] == ["src/batch/train.py", "requirements.txt"]

    def test_all_batch_files_exempt_reported_including_lookahead_excluded(self):
        """EVERY src/batch/** path is exempt-reported — including the ones the
        train trigger's lookahead excludes (launch.py/benchmark.py/tune/ablate):
        they are equally un-gated locally, and the exempt report is the
        never-silent visibility contract."""
        s = self._scope(["src/batch/launch.py", "src/batch/benchmark.py", "src/batch/tune_x.py"])
        assert s["positions"] == []
        assert not s["shared"]
        assert s["exempt"] == [
            "src/batch/launch.py",
            "src/batch/benchmark.py",
            "src/batch/tune_x.py",
        ]

    def test_tests_are_stripped(self):
        s = self._scope(["tests/te/test_features.py", "tests/shared/test_training.py"])
        assert s == {"positions": [], "shared": False, "exempt": []}

    def test_mixed_change(self):
        s = self._scope(
            [
                "src/te/features.py",
                "src/rb/config.py",
                "src/shared/pipeline.py",
                "src/batch/train.py",
                "docs/foo.md",
            ]
        )
        assert s["positions"] == ["RB", "TE"]
        assert s["shared"]
        assert s["exempt"] == ["src/batch/train.py"]

    def test_gated_set_is_subset_of_train_trigger(self):
        """Everything the benchmark gate scopes must also retrain in CI —
        the gate may be more lenient (exemptions) but never stricter than
        the retrain trigger for shared paths."""
        for f in ("src/shared/x.py", "src/data/y.py", "src/features/z.py", "src/config.py"):
            assert scope_positions.compute_positions([f]) == ALL_SIX
            assert self._scope([f])["shared"]

    def test_cli_benchmark_mode(self):
        result = subprocess.run(
            [sys.executable, "-m", "src.scripts.scope_positions", "--mode", "benchmark"],
            input="src/te/features.py\nsrc/batch/train.py\n",
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            check=True,
        )
        import json as _json

        parsed = _json.loads(result.stdout)
        assert parsed == {
            "positions": ["TE"],
            "shared": False,
            "exempt": ["src/batch/train.py"],
        }
