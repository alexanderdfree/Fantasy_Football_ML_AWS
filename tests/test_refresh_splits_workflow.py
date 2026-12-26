"""Contract tests for [.github/workflows/refresh-splits.yml](
.github/workflows/refresh-splits.yml) — the workflow that regenerates
``data/splits/*.parquet`` in S3 and triggers a fresh ECS deploy so
serving containers re-sync their local splits.

The motivating bug (2026-05-21): refresh-splits.yml uploaded fresh
splits to S3 but did NOT kick the ECS service. The serving container's
in-flight refresh poller only watches model manifests, never the splits
parquet — so running tasks kept their boot-time stale copy of the
splits, ``_apply_position_models`` filtered ``attn_history_stats`` down
to the cols actually in their stale ``pos_test``, and the freshly-trained
model (with the new col set) hit a state_dict shape mismatch on the
in-flight model swap. A manual ``aws ecs update-service
--force-new-deployment`` cleared it.

This test pins the workflow's two coupled responsibilities so a future
edit can't silently break the contract:

1. Uploading splits to S3 (``upload_data``).
2. Kicking the ECS service so new tasks pick up those splits.

If either disappears in isolation, or the order ever flips, this test
catches it.
"""

from __future__ import annotations

import ast
import fnmatch
import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "refresh-splits.yml"

pytestmark = pytest.mark.unit


def _load_workflow() -> dict:
    """Parse the workflow YAML. ``yaml.safe_load`` returns the document
    with ``on:`` as the boolean ``True`` key (Python YAML quirk); callers
    that need the trigger block should fetch ``doc[True]`` or look it up
    via the helper below."""
    with WORKFLOW_PATH.open() as f:
        return yaml.safe_load(f)


def _refresh_job_steps() -> list[dict]:
    doc = _load_workflow()
    jobs = doc.get("jobs", {})
    refresh_job = jobs.get("refresh", {})
    return list(refresh_job.get("steps", []))


def _step_names() -> list[str]:
    """Step ``name:`` strings in order. ``uses:``-only steps return ''."""
    return [s.get("name", "") for s in _refresh_job_steps()]


def test_workflow_yaml_parses():
    """Smoke check: the workflow is valid YAML and has the expected
    top-level shape."""
    doc = _load_workflow()
    assert "jobs" in doc
    assert "refresh" in doc["jobs"]
    # Triggers — on: is the boolean True key under PyYAML.
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict)
    assert "workflow_dispatch" in triggers
    assert "push" in triggers


@pytest.mark.parametrize("path", ["src/config.py", "src/data/split.py", "src/features/engineer.py"])
def test_split_producer_inputs_trigger_refresh(path):
    """A season or feature change must refresh the parquets used by retraining."""
    from src.scripts.scope_positions import compute_positions

    doc = _load_workflow()
    paths = doc.get("on", doc.get(True))["push"]["paths"]
    assert compute_positions([path])
    assert any(fnmatch.fnmatchcase(path, pattern) for pattern in paths)


def test_upload_to_s3_step_exists():
    """The workflow MUST have a step that runs ``upload_data`` against S3.
    Otherwise the regen does nothing operationally — splits never land."""
    names = _step_names()
    matches = [n for n in names if n == "Upload to S3 with force"]
    assert len(matches) == 1, (
        f"expected exactly 1 'Upload to S3 with force' step, found {len(matches)} in: {names}"
    )


def test_splits_rebuild_markers_written_pending_then_ready():
    """PR #516's fail-safe gate: refresh-splits MUST write a per-SHA "pending"
    marker BEFORE the rebuild and a "ready" marker AFTER the S3 upload. The
    train workflows' "Wait for fresh data splits" gate keys off these (pending
    present ⇒ rebuild in flight ⇒ wait; ready present ⇒ splits fresh ⇒ proceed).
    If either write moves or disappears, the consumer gate silently degrades to
    the racy proceed-immediately path — the bug PR #516 closed."""
    steps = _refresh_job_steps()
    names = _step_names()
    regen_idx = names.index("Regenerate splits from nflverse + PBP")
    upload_idx = names.index("Upload to S3 with force")
    pending_idx = ready_idx = None
    for i, step in enumerate(steps):
        run_body = step.get("run", "") or ""
        if "splits-rebuild-markers/pending/" in run_body:
            pending_idx = i
        if "splits-rebuild-markers/ready/" in run_body:
            ready_idx = i
    assert pending_idx is not None, "missing the splits-rebuild 'pending' marker write"
    assert ready_idx is not None, "missing the splits-rebuild 'ready' marker write"
    assert pending_idx < regen_idx, (
        "the 'pending' marker must be written BEFORE the regenerate step so the "
        "train gate knows a rebuild is in flight for this SHA."
    )
    assert ready_idx > upload_idx, (
        "the 'ready' marker must be written AFTER 'Upload to S3 with force' so "
        "its presence means the S3 splits actually reflect this commit."
    )


def test_ecs_kick_step_exists_after_s3_upload():
    """The compatible data-pin rollout waits for successful publication/build."""
    document = _load_workflow()
    rollout = document["jobs"]["rollout"]
    assert rollout["needs"] == "refresh"
    assert (
        "steps.publish.outputs.release_id" in document["jobs"]["refresh"]["outputs"]["release_id"]
    )
    step = next(step for step in rollout["steps"] if "advance_data_release" in step.get("run", ""))
    assert "needs.refresh.outputs.release_id" in step["env"]["DATA_RELEASE"]
    assert "--release-id" in step["run"]
    deploy = yaml.safe_load((WORKFLOW_PATH.parent / "deploy.yml").read_text())
    assert rollout["concurrency"]["group"] == deploy["concurrency"]["group"]
    assert "github.ref" not in rollout["concurrency"]["group"]
    assert document["concurrency"]["group"] != rollout["concurrency"]["group"]


def test_ecs_kick_targets_correct_cluster_and_service():
    """The ECS kick must target the same cluster/service the rest of the
    serving infra deploys to. Hardcoded names match ``train-batch.yml`` /
    ``deploy.yml`` / the existing ECS service ARN."""
    doc = _load_workflow()
    env = doc.get("env", {})
    assert env.get("ECS_CLUSTER") == "fantasy-cluster", (
        f"ECS_CLUSTER must be 'fantasy-cluster' (matches train-batch.yml / "
        f"deploy.yml); got: {env.get('ECS_CLUSTER')!r}"
    )
    assert env.get("ECS_SERVICE") == "fantasy-service", (
        f"ECS_SERVICE must be 'fantasy-service' (matches train-batch.yml / "
        f"deploy.yml); got: {env.get('ECS_SERVICE')!r}"
    )


def test_regen_step_calls_build_features():
    """The ``Regenerate splits from nflverse + PBP`` step MUST call
    ``build_features`` between ``preprocess`` and ``temporal_split``.
    Origin: 8c46b59 (2026-05-21) trained on parquets missing 150 engineered
    cols because this step was ``preprocess(load_raw_data())`` →
    ``temporal_split`` with no ``build_features`` step in between. The
    ``build_position_features`` backfill silently zero-filled the missing
    cols. See TODO.md "[FIXED] refresh-splits.yml never called build_features"."""
    steps = _refresh_job_steps()
    regen_steps = [s for s in steps if s.get("name") == "Regenerate splits from nflverse + PBP"]
    assert len(regen_steps) == 1, (
        f"expected exactly 1 'Regenerate splits from nflverse + PBP' step, found {len(regen_steps)}"
    )
    run_body = regen_steps[0].get("run", "") or ""
    assert run_body.strip() == "python -m src.data.maintenance_build"
    # The shared producer's real call order is exercised in
    # tests/maintenance/test_worker.py, so CI and Fargate cannot drift apart.


def test_regen_http_timeout_reaches_nflreadpy_without_changing_cache_policy(monkeypatch):
    """Exercise the actual package boundary without HTTP, producers, or fitting."""
    import importlib
    from io import BytesIO
    from types import SimpleNamespace
    from unittest.mock import Mock

    import polars as pl

    config = importlib.import_module("nflreadpy.config")
    from nflreadpy.downloader import NflverseDownloader

    document = _load_workflow()
    step = next(
        s for s in _refresh_job_steps() if s.get("name") == "Regenerate splits from nflverse + PBP"
    )
    assert document["jobs"]["refresh"]["timeout-minutes"] == 45
    assert step["env"]["NFLREADPY_CACHE"] == "off"
    assert step["env"]["NFLREADPY_TIMEOUT"] == "120"
    for name in ("NFLREADPY_CACHE", "NFLREADPY_TIMEOUT"):
        monkeypatch.setenv(name, step["env"][name])
    monkeypatch.setattr(config, "config", config.NflreadpyConfig(_env_file=None))
    downloader = NflverseDownloader()
    downloader.cache = SimpleNamespace(get=lambda *a, **kw: None, set=lambda *a, **kw: None)
    buffer = BytesIO()
    pl.DataFrame({"season": [2012]}).write_parquet(buffer)
    response = SimpleNamespace(headers={}, content=buffer.getvalue(), raise_for_status=lambda: None)
    get = Mock(return_value=response)
    monkeypatch.setattr(downloader.session, "get", get)
    result = downloader.download("nflverse-data", "pbp/play_by_play_2012.parquet", season=2012)
    assert result["season"].to_list() == [2012]
    assert get.call_args.kwargs == {"timeout": 120, "stream": True}
    assert get.call_args.args == (
        "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2012.parquet",
    )


def test_verify_step_gates_s3_upload():
    """A ``Verify engineered columns present`` step MUST run between the
    regen and the S3 upload. Catches the 8c46b59 regression if a future
    edit drops the build_features call again — the upload won't go through
    if the column set is wrong."""
    names = _step_names()
    assert "Verify engineered columns present" in names, (
        "missing 'Verify engineered columns present' step — without it the "
        "regen-then-upload contract has no column-presence gate."
    )
    verify_idx = names.index("Verify engineered columns present")
    upload_idx = names.index("Upload to S3 with force")
    regen_idx = names.index("Regenerate splits from nflverse + PBP")
    assert regen_idx < verify_idx < upload_idx, (
        f"verify step must sit between regen (idx {regen_idx}) and upload "
        f"(idx {upload_idx}); got verify at idx {verify_idx}."
    )


def _verify_step_run_body() -> str:
    steps = _refresh_job_steps()
    verify_steps = [s for s in steps if s.get("name") == "Verify engineered columns present"]
    assert len(verify_steps) == 1, (
        f"expected exactly 1 'Verify engineered columns present' step, found {len(verify_steps)}"
    )
    return verify_steps[0].get("run", "") or ""


def _parsed_runtime_added_per_pos() -> dict[str, set[str]]:
    """Extract and evaluate the verify step's ``runtime_added_per_pos`` dict
    literal. The map is pure literals (dict of sets of str) by construction;
    the regex captures up to the first ``}`` at column 0 (entries inside the
    dict are indented, so inner ``},`` lines don't terminate the match)."""
    run_body = _verify_step_run_body()
    assert "runtime_added_per_pos" in run_body, (
        "verify step is missing the runtime_added_per_pos exception map; "
        "without it, every position whose features.py computes a whitelisted "
        "col at training time false-positive-fails the gate."
    )
    match = re.search(r"runtime_added_per_pos\s*=\s*(\{.*?\n\})", run_body, re.DOTALL)
    assert match is not None, (
        "could not extract the runtime_added_per_pos dict literal from the "
        "verify step — keep it a plain literal closed by a column-0 '}'."
    )
    return ast.literal_eval(match.group(1))


# Literal column-assignment in a position's features.py, e.g.
# ``df["prior_season_mean_catch_rate"] = ...``. ``(?!=)`` keeps ``==``
# comparisons out; ``+=``-style in-place tweaks of parquet-resident cols
# don't match either (the col already exists upstream, no carve-out needed).
_FEATURES_PY_ASSIGN_RE = re.compile(r"""df\[("|')(\w+)\1\]\s*=(?!=)""")


def test_verify_step_carves_out_runtime_computed_cols():
    """The verify step's ``runtime_added_per_pos`` map MUST exclude every
    ``include_features`` col that is computed at training time by a
    position's ``features.py`` rather than by ``build_features`` — those
    cols are never in the parquet, and without the carve-out the verify
    step false-positive-fails every refresh-splits run.

    Pinned entries: RB puts ``prior_season_mean_catch_rate`` /
    ``prior_season_mean_yards_per_carry`` under
    ``_INCLUDE_FEATURES["prior_season"]`` for semantic reasons but builds
    them in [src/rb/features.py](../src/rb/features.py)'s
    ``_compute_features`` (regression observed 2026-05-21 on PR #337's
    squash-merge ``6e82c2a``). WR/TE gained the same derived
    ``prior_season_mean_catch_rate`` in PRs #1061/#1082 *without* a
    carve-out — every refresh-splits run from 2026-06-08T08:32 failed the
    gate pre-upload and S3 splits went stale for two days."""
    carve_outs = _parsed_runtime_added_per_pos()
    assert carve_outs.get("RB", set()) >= {
        "prior_season_mean_catch_rate",
        "prior_season_mean_yards_per_carry",
    }, f"RB carve-out lost its runtime-computed cols: {carve_outs.get('RB')!r}"
    for pos in ("WR", "TE"):
        assert "prior_season_mean_catch_rate" in carve_outs.get(pos, set()), (
            f"{pos} carve-out is missing 'prior_season_mean_catch_rate' — it is "
            f"computed at training time by src/{pos.lower()}/features.py "
            f"(PRs #1061/#1082), never present in the parquet, so the verify "
            f"step false-positive-fails every refresh-splits run without it."
        )


def test_verify_step_carve_outs_cover_features_py_assignments():
    """Self-deriving guard for the #1061/#1082 recurrence class: any col a
    position's ``src/{pos}/features.py`` assigns literally
    (``df["col"] = ...``) that also appears in that position's
    ``include_features`` whitelist (and is not already excluded via
    ``specific_features``) MUST have a ``runtime_added_per_pos`` carve-out
    in the workflow — ``build_features`` never produces it, so the gate
    would false-positive-fail post-merge, silently blocking the S3 splits
    refresh. This test derives the required entries from the sources, so
    the *offending PR itself* fails the unit shard instead.

    One-directional on purpose (derived ⊆ carve-out map): non-literal
    assignment styles under-derive, so requiring set equality could
    false-fail a legitimate hand-added carve-out."""
    from src.features.engineer import flatten_include_features
    from src.qb.config import POSITION_CONFIG as QB_CFG
    from src.rb.config import POSITION_CONFIG as RB_CFG
    from src.te.config import POSITION_CONFIG as TE_CFG
    from src.wr.config import POSITION_CONFIG as WR_CFG

    carve_outs = _parsed_runtime_added_per_pos()
    for pos, cfg in [("qb", QB_CFG), ("rb", RB_CFG), ("wr", WR_CFG), ("te", TE_CFG)]:
        features_src = (REPO_ROOT / "src" / pos / "features.py").read_text()
        assigned = {m.group(2) for m in _FEATURES_PY_ASSIGN_RE.finditer(features_src)}
        whitelisted = set(flatten_include_features(cfg.include_features)) - set(
            cfg.specific_features or []
        )
        missing = sorted((assigned & whitelisted) - carve_outs.get(pos.upper(), set()))
        assert not missing, (
            f"{pos.upper()}: include_features col(s) {missing} are computed at "
            f"training time by src/{pos}/features.py but have no "
            f"runtime_added_per_pos carve-out in refresh-splits.yml's verify "
            f"step — build_features never produces them, so the gate will "
            f"false-positive-fail every refresh-splits run and S3 splits will "
            f"go stale (the #1061/#1082 regression). Add them to the "
            f"carve-out map."
        )


def test_failure_alert_step_exists_and_fires_late():
    """A ``File issue on failure`` step MUST exist with ``if: failure()``,
    positioned after 'Upload to S3 with force' so it catches failures in
    any operative step (regen, verify gate, upload, ECS kick), and the
    workflow MUST grant ``issues: write`` for its gh calls. Origin:
    2026-06-08→10, seven consecutive refresh-splits failures (the verify
    gate's #1061/#1082 false positive) went unnoticed for two days while
    S3 splits silently went stale — failures must land in the issue
    backlog, not an unread CI email."""
    steps = _refresh_job_steps()
    names = _step_names()
    upload_idx = names.index("Upload to S3 with force")
    alert_idx = None
    for idx, step in enumerate(steps):
        run_body = step.get("run", "") or ""
        if "gh issue create" in run_body and "gh issue comment" in run_body:
            alert_idx = idx
            alert_step = step
            break
    assert alert_idx is not None, (
        "no step files/refreshes a GitHub issue on failure — a failed "
        "refresh-splits run silently leaves S3 splits stale (2026-06-08→10 "
        "went unnoticed for two days)."
    )
    assert str(alert_step.get("if", "")).strip() == "failure()", (
        f"the issue-alert step must run on `if: failure()`; got {alert_step.get('if')!r}."
    )
    assert alert_idx > upload_idx, (
        f"the issue-alert step (idx {alert_idx}) must come AFTER 'Upload to "
        f"S3 with force' (idx {upload_idx}) so an upload failure is alerted too."
    )
    doc = _load_workflow()
    assert doc.get("permissions", {}).get("issues") == "write", (
        "workflow must grant `issues: write` for the failure-alert step's "
        "gh issue create/comment calls."
    )


def test_recovery_step_closes_stale_splits_issue_on_success():
    steps = _refresh_job_steps()
    names = _step_names()
    upload_idx = names.index("Upload to S3 with force")
    close_idx = None
    close_step = None
    for idx, step in enumerate(steps):
        run_body = step.get("run", "") or ""
        if "gh issue close" in run_body:
            close_idx = idx
            close_step = step
            break
    assert close_idx is not None, "refresh job must auto-close stale-splits alert on green recovery"
    assert str(close_step.get("if", "")).strip() == "success()"
    assert close_idx > upload_idx
    assert "gh issue create" not in (close_step.get("run", "") or "")


def test_build_position_features_raises_on_missing_whitelist_cols():
    """``build_position_features`` must raise ``KeyError`` when feature_cols
    references a column that the upstream pipeline didn't produce. Pre-fix
    behaviour silently back-filled the missing cols with constant zero and
    logged a print-statement warning, which is exactly how the 8c46b59
    regression went undetected in the Batch logs.

    This test bypasses the position-specific ``add_features_fn`` /
    ``fill_nans_fn`` to assert the contract directly on the broader
    whitelist back-fill block in ``src/shared/feature_build.py``.
    """
    import pandas as pd

    from src.shared.feature_build import build_position_features

    df = pd.DataFrame(
        {
            "season": [2024] * 4,
            "week": [1, 2, 3, 4],
            "recent_team": ["KC"] * 4,
            "player_id": ["pX"] * 4,
            "opponent_team": ["BUF"] * 4,
        }
    )
    feature_cols = ["should_have_been_engineered_by_build_features"]
    cfg = {
        "add_features_fn": lambda a, b, c, full_train=None: (a, b, c),
        "fill_nans_fn": lambda a, b, c, _cols: (a, b, c),
        "specific_features": [],
    }

    with pytest.raises(KeyError, match="whitelisted feature columns are missing"):
        build_position_features(df.copy(), df.copy(), df.copy(), cfg, feature_cols)
