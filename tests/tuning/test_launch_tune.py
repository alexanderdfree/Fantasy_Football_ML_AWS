"""Unit tests for src/tuning/launch_tune.py.

Tests don't hit AWS — `boto3.client` is mocked. We assert the *shape* of the
Batch submission (command, env, retry strategy) rather than verifying that
Batch itself works.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.tuning import launch_tune

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("launch_bucket")]


@pytest.mark.parametrize("graph", ["true", "false"])
def test_workflow_collects_the_same_namespaces_as_submitted_jobs(monkeypatch, tmp_path, graph):
    """The aggregate step must download exactly the per-position namespaces the
    submit job wrote (flat positions stack, K/DST stay eager) for either
    ``cuda_graph`` input. A hard-coded namespace aggregated stale or missing
    studies once stacking and full-graph capture became the submit defaults."""
    import json
    import os
    import shlex

    import yaml

    from src.tuning import aggregate_results
    from src.tuning.tune_nn_storage import nn_protocol

    workflow_path = Path(__file__).resolve().parents[2] / ".github/workflows/retune-nn-batch.yml"
    workflow = yaml.safe_load(workflow_path.read_text())
    step = next(
        s
        for s in workflow["jobs"]["aggregate"]["steps"]
        if s.get("name") == "Aggregate per-position results from S3"
    )
    script = step["run"].replace("\\\n", " ")
    command = next(line for line in script.splitlines() if "src.tuning.aggregate_results" in line)
    monkeypatch.setenv("POSITIONS", "RB K DST")
    monkeypatch.setenv("FF_DATA_RELEASE", "a" * 64)
    monkeypatch.delenv("FF_TUNE_RUN_ID", raising=False)
    monkeypatch.delenv("FF_DATASET_ID", raising=False)
    monkeypatch.setenv("CUDA_GRAPH", graph)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    assert 'read -r -a positions <<< "$POSITIONS"' in script
    argv = shlex.split(os.path.expandvars(command.replace('"${positions[@]}"', "$POSITIONS")))
    assert argv[:3] == ["python", "-m", "src.tuning.aggregate_results"]

    collected = {}

    def fake_download(bucket, positions, dest_dir, search_space_version):
        assert bucket == "test-bucket"
        paths = []
        for pos in positions:
            collected[pos] = (
                search_space_version[pos]
                if isinstance(search_space_version, dict)
                else search_space_version
            )
            protocol = nn_protocol(2023, "a" * 64, 42, 24 if pos == "RB" else 0)
            path = tmp_path / f"tune_nn_{pos.lower()}_results.json"
            path.write_text(
                json.dumps(
                    {
                        pos: {
                            "search_protocol": protocol,
                            "storage_version": collected[pos],
                            "objective_metric": "fantasy_rmse_ppr",
                            "scoring_format": "ppr",
                            "best_validation_rmse": 1.0,
                        }
                    }
                )
            )
            paths.append(str(path))
        return paths

    monkeypatch.setattr(aggregate_results, "_download_from_s3", fake_download)
    monkeypatch.setattr(sys, "argv", ["aggregate_results", *argv[3:]])
    monkeypatch.chdir(tmp_path)
    aggregate_results.main()

    assert set(collected) == {"RB", "K", "DST"}
    for position in ("RB", "K", "DST"):
        batch = MagicMock()
        batch.submit_job.return_value = {"jobId": "test-job"}
        launch_tune.submit_tune_job(
            position,
            batch_client=batch,
            cuda_graph=graph == "true",
            stacked_seeds=launch_tune.DEFAULT_STACKED_SEEDS,
        )
        env = {
            e["name"]: e["value"]
            for e in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
        }
        assert collected[position] == env["TUNE_NN_STORAGE_VERSION"]


def test_submit_tune_job_builds_expected_command():
    """The container command must dispatch into --mode=tune with the right
    forwarded args. This is the contract that src/batch/train.py's --mode=tune
    branch (PR 2) relies on."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "fake-job-id-123"}

    pos, job_id = launch_tune.submit_tune_job(
        "RB", n_trials=30, timeout=600, seed=42, batch_client=batch
    )

    assert pos == "RB"
    assert job_id == "fake-job-id-123"

    call = batch.submit_job.call_args
    kwargs = call.kwargs
    overrides = kwargs["containerOverrides"]
    assert overrides["command"] == [
        "--position",
        "RB",
        "--mode",
        "tune",
        "--seed",
        "42",
        "--n-trials",
        "30",
        "--parallel-backend",
        "auto",
        "--timeout",
        "600",
    ]
    # S3_BUCKET / S3_DATA_PREFIX must be in env so tune_nn's
    # ensure_data_from_s3 can populate data/splits + data/raw inside the
    # container.
    env_keys = {e["name"] for e in overrides["environment"]}
    assert {
        "S3_BUCKET",
        "S3_DATA_PREFIX",
        "LOG_EVERY",
        "FF_DEVICE",
        "FF_CUDA_GRAPH",
        "FF_AMP_DTYPE",
        "FF_COMPILE",
        "FF_TUNE_N_JOBS",
        "TUNE_NN_STORAGE_VERSION",
    } <= env_keys
    env = {e["name"]: e["value"] for e in overrides["environment"]}
    assert env["FF_DEVICE"] == "cuda"
    assert env["FF_TUNE_N_JOBS"] == "auto"
    assert env["FF_CUDA_GRAPH"] == "1"
    # Full-step capture is the tune-job default; studies land in the
    # *_graphfull namespace so they never mix with model-only-graph studies.
    assert env["FF_CUDA_GRAPH_FULL"] == "1"
    assert env["FF_COMPILE"] == "0"
    assert env["TUNE_NN_STORAGE_VERSION"] == "scheduler_v5_fp_rmse_ppr_v1_mps_graphfull"
    assert kwargs["timeout"] == {"attemptDurationSeconds": 7200}
    # Retry strategy comes from launch.py — Spot interruptions retry, other
    # errors exit fast.
    assert kwargs["retryStrategy"] == launch_tune.RETRY_STRATEGY
    # Job name is unique enough to coexist with concurrent submissions.
    assert kwargs["jobName"].startswith("ff-tune-rb-")


def test_submit_tune_job_stacked_default_per_position():
    """The CLI default stacked width (24) lands as FF_TUNE_STACKED_SEEDS + an
    _ens24x30 namespace for flat-history positions, but K/DST resolve to eager
    (explicit zero width, no suffix) so the predicted namespace matches the
    container's fallback."""
    from src.tuning.ab_ensemble_seeds import DEFAULT_STACKED_SEEDS

    # RB (flat-history): stacked at the default width.
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "j"}
    launch_tune.submit_tune_job(
        "RB", n_trials=5, stacked_seeds=DEFAULT_STACKED_SEEDS, batch_client=batch
    )
    env = {
        e["name"]: e["value"]
        for e in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert env["FF_TUNE_STACKED_SEEDS"] == "24"
    assert env["FF_TUNE_STACKED_EPOCHS"] == "30"
    assert env["TUNE_NN_STORAGE_VERSION"].endswith("_ens24x30")
    # Stacked forces graphs off in-container; the predicted base must match.
    assert env["FF_CUDA_GRAPH"] == "0" and env["FF_CUDA_GRAPH_FULL"] == "0"

    # K (nested history): the same submission resolves to eager — no stacked
    # env, no suffix, graphs back on.
    batch_k = MagicMock()
    batch_k.submit_job.return_value = {"jobId": "j"}
    launch_tune.submit_tune_job(
        "K", n_trials=5, stacked_seeds=DEFAULT_STACKED_SEEDS, batch_client=batch_k
    )
    env_k = {
        e["name"]: e["value"]
        for e in batch_k.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert env_k["FF_TUNE_STACKED_SEEDS"] == "0"
    assert "_ens" not in env_k["TUNE_NN_STORAGE_VERSION"]
    assert env_k["FF_CUDA_GRAPH"] == "1"


def test_submit_tune_job_history_scope_sets_env_and_namespace():
    """--scope history rides FF_TUNE_SCOPE (fixed ENTRYPOINT can't take --scope)
    and lands in the separate history_v5_fp_rmse_ppr_v1 root; with the default stacked width
    that's history_v5_fp_rmse_ppr_v1_mps_ens24x30."""
    from src.tuning.ab_ensemble_seeds import DEFAULT_STACKED_SEEDS

    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "j"}
    launch_tune.submit_tune_job(
        "RB", n_trials=5, stacked_seeds=DEFAULT_STACKED_SEEDS, scope="history", batch_client=batch
    )
    env = {
        e["name"]: e["value"]
        for e in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert env["FF_TUNE_SCOPE"] == "history"
    assert env["TUNE_NN_STORAGE_VERSION"] == "history_v5_fp_rmse_ppr_v1_mps_ens24x30"


def test_submit_tune_job_full_scope_omits_scope_env():
    """Full scope (default) must NOT emit FF_TUNE_SCOPE — the env stays
    byte-identical to pre-history submissions."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "j"}
    launch_tune.submit_tune_job("RB", n_trials=5, batch_client=batch)
    env_keys = {
        e["name"] for e in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert "FF_TUNE_SCOPE" not in env_keys


def test_submit_tune_job_history_root_applies_when_eager():
    """The history root applies regardless of stacking — eager lands in
    history_v5_fp_rmse_ppr_v1_mps_graphfull (graphs on)."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "j"}
    launch_tune.submit_tune_job(
        "WR", n_trials=5, stacked_seeds=0, scope="history", batch_client=batch
    )
    env = {
        e["name"]: e["value"]
        for e in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert env["FF_TUNE_SCOPE"] == "history"
    assert env["TUNE_NN_STORAGE_VERSION"] == "history_v5_fp_rmse_ppr_v1_mps_graphfull"


def test_submit_tune_job_history_scope_rejects_non_flat_position():
    batch = MagicMock()
    with pytest.raises(SystemExit, match="scope history"):
        launch_tune.submit_tune_job("K", scope="history", batch_client=batch)


def test_submit_tune_job_omits_timeout_when_none():
    """timeout=None should drop the --timeout flag from the command — Batch
    enforces its own wait-timeout layer via launch.py's WAIT_TIMEOUT_SECONDS."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "fake"}
    launch_tune.submit_tune_job("QB", n_trials=15, timeout=None, batch_client=batch)
    cmd = batch.submit_job.call_args.kwargs["containerOverrides"]["command"]
    assert "--timeout" not in cmd
    assert "--n-trials" in cmd
    assert cmd[cmd.index("--n-trials") + 1] == "15"
    assert cmd[cmd.index("--parallel-backend") + 1] == "auto"


@pytest.mark.parametrize("n_jobs", ["auto", 4])
def test_submit_tune_job_n_jobs_rides_env_never_argv(n_jobs):
    """--n-jobs must NEVER appear in the container command: the fixed
    ENTRYPOINT parses argv with src/batch/train.py, whose --n-jobs is
    type=int — the default "auto" sentinel died at argparse (exit 2, Batch,
    2026-06-11). The value rides FF_TUNE_N_JOBS instead, which
    feeds tune_nn's --n-jobs default (same env-over-argv channel as
    FF_TUNE_STACKED_SEEDS). Ints take the same path so there is exactly one
    channel to reason about."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "fake"}
    launch_tune.submit_tune_job("QB", n_trials=5, n_jobs=n_jobs, batch_client=batch)
    overrides = batch.submit_job.call_args.kwargs["containerOverrides"]
    assert "--n-jobs" not in overrides["command"]
    env = {e["name"]: e["value"] for e in overrides["environment"]}
    assert env["FF_TUNE_N_JOBS"] == str(n_jobs)


def test_cli_rejects_unknown_position_name(monkeypatch):
    """argparse ``choices`` pins ``--positions`` to ``ALL_POSITIONS`` so
    a typo'd position fails locally instead of submitting a Spot job that
    will eventually fail on ``get_config()``. All six real positions are now
    supported; only nonsense names should be rejected."""
    monkeypatch.setattr("sys.argv", ["launch_tune", "--positions", "FOO"])
    with pytest.raises(SystemExit):
        launch_tune.main()


@pytest.mark.parametrize("pos", list(launch_tune.ALL_POSITIONS))
def test_submit_tune_job_works_for_all_supported_positions(pos):
    """Every position in ALL_POSITIONS — including the K/DST additions
    in PR 3 — must round-trip through submit_tune_job without special-casing.
    Catches a regression if a future PR adds a position-type carve-out
    inside submit_tune_job."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": f"fake-{pos.lower()}"}
    returned_pos, job_id = launch_tune.submit_tune_job(pos, n_trials=5, batch_client=batch)
    assert returned_pos == pos
    assert job_id == f"fake-{pos.lower()}"
    cmd = batch.submit_job.call_args.kwargs["containerOverrides"]["command"]
    assert cmd[:6] == ["--position", pos, "--mode", "tune", "--seed", "42"]
    assert "--parallel-backend" in cmd


def test_dry_run_does_not_call_aws(monkeypatch, capsys):
    """--dry-run must print the plan and exit before any AWS call. Asserted
    by ensuring boto3.client is never invoked."""
    monkeypatch.setattr(
        "sys.argv",
        ["launch_tune", "--positions", "QB", "--parallel-backend", "auto", "--dry-run"],
    )
    with patch("src.tuning.launch_tune.boto3") as mock_boto3:
        launch_tune.main()
        mock_boto3.client.assert_not_called()
    out = capsys.readouterr().out
    assert "DRY RUN" in out
    assert "QB" in out
    assert "backend:      auto" in out
    assert "cuda graph:   True" in out
    # The plan must mirror the real submission shape: n_jobs rides the env,
    # never the command (train.py's --n-jobs is type=int; 'auto' would exit 2).
    assert "FF_TUNE_N_JOBS=auto" in out
    assert "--n-jobs" not in out


def test_default_all_six_run_does_not_reject_k_dst(monkeypatch, capsys):
    """GH #1439: the documented all-six invocation (no --stacked-seeds) must
    NOT be pre-rejected. Under the CLI default, K/DST resolve to eager inside
    submit_tune_job instead of raising at arg-validation. Regression guard: the
    old code applied DEFAULT_STACKED_SEEDS as the argparse default and then
    rejected any non-flat position, so `launch_tune` with no position filter
    (all six) exited 2 before submitting anything."""
    monkeypatch.setattr(
        "sys.argv",
        ["launch_tune", "--parallel-backend", "auto", "--dry-run"],
    )
    # No SystemExit — the default run plans all six positions.
    with patch("src.tuning.launch_tune.boto3") as mock_boto3:
        launch_tune.main()
        mock_boto3.client.assert_not_called()
    out = capsys.readouterr().out
    for pos in ("QB", "RB", "WR", "TE", "K", "DST"):
        assert pos in out
    # Flat positions plan a stacked width; K/DST are surfaced as eager.
    assert "stacked=" in out  # at least one flat position stacks
    assert " eager" in out  # K/DST resolved to eager, not rejected


def test_explicit_stacked_seeds_still_rejects_k_dst(monkeypatch):
    """GH #1439: an EXPLICIT --stacked-seeds >= 2 with K/DST selected is a real
    user error (they can't vmap-stack) and must still fail fast — only the
    silent default is exempt."""
    monkeypatch.setattr(
        "sys.argv",
        ["launch_tune", "--positions", "K", "--stacked-seeds", "24"],
    )
    with pytest.raises(SystemExit, match="QB/RB/WR/TE"):
        launch_tune.main()


def test_submit_tune_job_can_disable_cuda_graph_and_change_workers():
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "fake"}

    launch_tune.submit_tune_job(
        "QB",
        n_trials=6,
        n_jobs=2,
        parallel_backend="thread",
        cuda_graph=False,
        attempt_timeout=900,
        batch_client=batch,
    )

    kwargs = batch.submit_job.call_args.kwargs
    cmd = kwargs["containerOverrides"]["command"]
    assert cmd[cmd.index("--parallel-backend") + 1] == "thread"
    env = {e["name"]: e["value"] for e in kwargs["containerOverrides"]["environment"]}
    assert env["FF_TUNE_N_JOBS"] == "2"
    assert env["FF_CUDA_GRAPH"] == "0"
    # full_graph composes only WITH cuda_graph: graph disabled -> plain
    # eager namespace even though --cuda-graph-full defaults true.
    assert env["TUNE_NN_STORAGE_VERSION"] == "scheduler_v4_fp_rmse_ppr_v1"
    assert kwargs["timeout"] == {"attemptDurationSeconds": 900}


def test_submit_tune_job_can_disable_full_graph_only():
    """cuda_graph on + full off -> the model-only-graph mps namespace."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "fake"}
    launch_tune.submit_tune_job(
        "QB", n_trials=6, cuda_graph=True, cuda_graph_full=False, batch_client=batch
    )
    env = {
        e["name"]: e["value"]
        for e in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert env["FF_CUDA_GRAPH_FULL"] == "0"
    assert env["TUNE_NN_STORAGE_VERSION"] == "scheduler_v4_fp_rmse_ppr_v1_mps_graph"


def test_submit_tune_job_stacked_env_and_namespace():
    """stacked_seeds >= 2 forwards the env pair, forces the graphs off (the
    in-container apply_ensemble_env will anyway), and predicts the graph-less
    base namespace + _ens{N}x{E} suffix."""
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "job-stk"}

    launch_tune.submit_tune_job(
        "RB", n_trials=8, stacked_seeds=4, stacked_epochs=30, batch_client=batch
    )
    kwargs = batch.submit_job.call_args.kwargs
    env = {e["name"]: e["value"] for e in kwargs["containerOverrides"]["environment"]}
    assert env["FF_TUNE_STACKED_SEEDS"] == "4"
    assert env["FF_TUNE_STACKED_EPOCHS"] == "30"
    assert env["FF_CUDA_GRAPH"] == "0"
    assert env["FF_CUDA_GRAPH_FULL"] == "0"
    assert env["TUNE_NN_STORAGE_VERSION"].endswith("_ens4x30")
    assert "graph" not in env["TUNE_NN_STORAGE_VERSION"]

    with pytest.raises(SystemExit):
        launch_tune.submit_tune_job("RB", stacked_seeds=1, batch_client=batch)


def test_submit_tune_job_eager_explicitly_disables_container_default():
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "job-eager"}
    launch_tune.submit_tune_job("RB", n_trials=8, batch_client=batch)
    env = {
        e["name"]: e["value"]
        for e in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    assert env["FF_TUNE_STACKED_SEEDS"] == "0"
    assert "FF_TUNE_STACKED_EPOCHS" not in env


@pytest.mark.parametrize("position", launch_tune.ALL_POSITIONS)
@pytest.mark.parametrize("width", [None, 0, 4])
@pytest.mark.parametrize("graph", [False, True])
def test_batch_namespaces_match_effective_container_mode(position, width, graph):
    from src.tuning import tune_nn
    from src.tuning.ab_ensemble_seeds import resolve_default_stacked_seeds
    from src.tuning.tune_nn_storage import resolve_batch_storage_versions

    effective_request = launch_tune.DEFAULT_STACKED_SEEDS if width is None else width
    batch = MagicMock()
    batch.submit_job.return_value = {"jobId": "mode-probe"}
    launch_tune.submit_tune_job(
        position, stacked_seeds=effective_request, cuda_graph=graph, batch_client=batch
    )
    env = {
        item["name"]: item["value"]
        for item in batch.submit_job.call_args.kwargs["containerOverrides"]["environment"]
    }
    with patch("src.shared.utils.cuda_enabled", return_value=True):
        container_width = resolve_default_stacked_seeds(env.get("FF_TUNE_STACKED_SEEDS"))
    expected_width = effective_request if position in launch_tune.ENSEMBLE_POSITIONS else 0
    assert container_width == expected_width
    with (
        patch.object(tune_nn, "_cuda_graph_enabled", return_value=env["FF_CUDA_GRAPH"] == "1"),
        patch.object(
            tune_nn,
            "_cuda_graph_full_enabled",
            return_value=env["FF_CUDA_GRAPH"] == "1" and env["FF_CUDA_GRAPH_FULL"] == "1",
        ),
    ):
        version, _, _ = tune_nn._resolve_storage_version("mps", position=position)
    if container_width:
        version += f"_ens{container_width}x30"
    assert env["TUNE_NN_STORAGE_VERSION"] == version
    assert resolve_batch_storage_versions([position], stacked_seeds=width, cuda_graph=graph) == {
        position: version
    }


def test_launch_and_collection_metadata_do_not_import_torch():
    code = """
import sys
class WithoutTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise ImportError('torch is not installed on the orchestration runner')
sys.meta_path.insert(0, WithoutTorch())
import src.tuning.launch_tune
import src.tuning.aggregate_results
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
