"""Resume must retain completed work, enforce identity, and repair lost outputs."""

import json
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import optuna
import pytest

from src.tuning import campaign_worker as worker
from src.tuning.campaign_io import CellCheckpoint, Journal, atomic_json
from src.tuning.study_checkpoint import (
    CampaignBudget,
    recover_trials,
    remaining_attempts,
    sqlite_backup,
)

pytestmark = pytest.mark.unit


def test_sqlite_backup_includes_committed_wal_and_excludes_uncommitted_rows(tmp_path):
    path = tmp_path / "study.db"
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE evidence (trial INTEGER)")
        connection.execute("INSERT INTO evidence VALUES (1)")
        connection.commit()
        connection.execute("INSERT INTO evidence VALUES (2)")
        snapshot = Path(sqlite_backup(path))
        try:
            with sqlite3.connect(snapshot) as read:
                assert read.execute("SELECT trial FROM evidence").fetchall() == [(1,)]
        finally:
            snapshot.unlink()


def test_trial_budget_survives_restart_and_counts_interrupted_attempts():
    study = optuna.create_study()
    complete = study.ask()
    study.tell(complete, 1.0)
    abandoned = study.ask()
    recover_trials(study)
    assert study.trials[abandoned.number].state == optuna.trial.TrialState.FAIL
    assert remaining_attempts(study, 3) == 1
    recover_trials(study)
    assert len(study.trials) == 2


def test_active_timeout_resumes_without_charging_queue_time(monkeypatch):
    import src.tuning.study_checkpoint as checkpoint

    clock = [100.0]
    monkeypatch.setattr(checkpoint.time, "monotonic", lambda: clock[0])
    study = optuna.create_study()
    budget = CampaignBudget(study, 60)
    with budget:
        clock[0] += 20
        budget.save()
    clock[0] += 10000
    resumed = CampaignBudget(study, 60)
    assert resumed.remaining == 40
    with resumed:
        clock[0] += 10
    assert study.user_attrs["campaign_active_seconds"] == 30


def test_checkpoint_detects_tampering_and_other_manifest(tmp_path):
    journal = Journal(tmp_path)
    checkpoint = CellCheckpoint(journal, "cells", "identity-one")
    checkpoint.save("RB/baseline", {"metric": 1.2})
    assert checkpoint.load("RB/baseline") == {"metric": 1.2}
    with pytest.raises(ValueError, match="different campaign"):
        CellCheckpoint(journal, "cells", "identity-two").load("RB/baseline")
    name = checkpoint._name("RB/baseline")
    value, token = journal.read(name)
    value["result"]["metric"] = 4.5
    journal.write(name, value, token)
    with pytest.raises(ValueError, match="checksum"):
        checkpoint.load("RB/baseline")


@pytest.mark.parametrize("stacked", [False, True])
def test_ab_resume_keeps_successful_cells_when_another_cell_fails(tmp_path, monkeypatch, stacked):
    from src.shared import core_pool
    from src.tuning import ab_harness

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        core_pool, "start_coordinator", lambda *a: ("unused", lambda n: None, lambda: None)
    )
    spec = ab_harness.resolve_spec("src.tuning.ab_example", positions=["RB"], seeds=[42, 43])
    units = ab_harness.build_stacked_units(spec)[0] if stacked else ab_harness.build_cells(spec)
    calls = []
    fail = [True]

    def execute(spec, work, data_dir, epochs):
        key = work.key
        calls.append(key)
        ok = not (key == units[1].key and fail[0])
        if not ok:
            fail[0] = False
        return [
            {
                "position": work.position,
                "variant": work.variant,
                "seed": seed,
                "ok": ok,
                "metrics": {},
                "error": None if ok else "interrupted",
            }
            for seed in (work.seeds if stacked else [work.seed])
        ]

    monkeypatch.setattr(ab_harness, "run_unit", execute)
    checkpoint = CellCheckpoint(Journal(tmp_path / "journal"), "cells", "frozen")
    options = dict(
        positions=spec.positions,
        seeds=spec.seeds,
        jobs=1,
        data_dir=str(tmp_path),
        stacked_seeds=stacked,
        checkpoint=checkpoint,
    )
    first = ab_harness.run_ab(spec.dotted, **options)
    assert len(first["failed"]) == (2 if stacked else 1)
    second = ab_harness.run_ab(spec.dotted, **options)
    assert not second["failed"] and second["n_ok"] == len(ab_harness.build_cells(spec))
    assert calls == [u.key for u in units] + [units[1].key]


def test_holdout_cell_scores_with_campaign_seed_and_isolated_paths(tmp_path, monkeypatch):
    from src.benchmarking import benchmark
    from src.shared import registry, utils
    from src.training.context import current_context

    output, inputs = tmp_path / "cell", tmp_path / "inputs"
    task = dict(
        position="RB", origin=None, output=str(output), data=str(inputs), seed=17, significance=True
    )
    seed_rng = Mock()
    monkeypatch.setattr(utils, "seed_everything", seed_rng)

    def run(*, seed):
        context = current_context()
        assert seed == context.seed == 17
        assert not context.reuse_results
        assert context.output_root == output and context.data_root == inputs
        return {
            "ridge_metrics": {"total": {"mae": 4.2, "r2": 0.5}},
            "nn_metrics": {"total": {"mae": 4.0, "r2": 0.6}},
        }

    monkeypatch.setattr(registry, "get_runner", lambda pos: run)
    monkeypatch.setattr(benchmark, "_significance_block", lambda result: {"p": 0.1})
    row = worker._benchmark_cell(task)
    seed_rng.assert_called_once_with(17)
    assert row["summary"]["cohorts"]["elite_top24"]["status"] == "unavailable"
    assert row["summary"]["significance"] == {"p": 0.1}
    assert json.loads((output / "cell_result.json").read_text()) == row


def test_benchmark_resume_runs_only_missing_or_corrupt_folds(tmp_path, monkeypatch):
    from src import config
    from src.benchmarking import benchmark
    from src.shared import core_pool

    monkeypatch.setattr(config, "ROLLING_ORIGIN_TEST_SEASONS", [2024, 2025])
    monkeypatch.setattr(
        core_pool, "start_coordinator", lambda *a: ("unused", lambda n: None, lambda: None)
    )
    monkeypatch.setattr(
        benchmark, "finalize_rolling_origin", lambda pos, rows: {"position": pos, "rows": rows}
    )
    calls = []
    fail_once = [True]

    def train(task):
        calls.append(task["key"])
        if task["key"] == "RB-2025" and fail_once[0]:
            fail_once[0] = False
            raise RuntimeError("interrupted fold")
        row = {"position": task["position"], "origin": task["origin"], "summary": {"metric": 1}}
        atomic_json(Path(task["output"]) / "cell_result.json", row)
        return row

    monkeypatch.setattr(worker, "_benchmark_cell", train)
    checkpoint = CellCheckpoint(Journal(tmp_path / "journal"), "cells", "frozen")
    step = {"positions": ["RB", "WR"], "options": {"rolling_origin": True, "jobs": 1}}
    output = tmp_path / "output"
    with pytest.raises(RuntimeError, match="1 benchmark cells failed"):
        worker.benchmark_step(step, tmp_path, output, checkpoint)
    assert len(calls) == 4
    result = worker.benchmark_step(step, tmp_path, output, checkpoint)
    assert calls[-1] == "RB-2025" and len(calls) == 5
    assert len(result["results"]) == 2
    worker.benchmark_step(step, tmp_path, output, checkpoint)
    assert len(calls) == 5
    (output / "WR-2024/cell_result.json").write_text("corrupt")
    worker.benchmark_step(step, tmp_path, output, checkpoint)
    assert calls[-1] == "WR-2024" and len(calls) == 6


def minimal_manifest():
    return {
        "id": "test",
        "manifest_id": "identity",
        "backend": "local",
        "fresh": False,
        "code_sha": "a" * 40,
        "dataset_id": "b" * 64,
        "bucket": None,
        "execution_environment": {"FF_DEVICE": "cpu", "FF_NN_FIXED_EPOCHS": "2"},
        "spec": {
            "steps": [
                {"id": name, "kind": "benchmark", "positions": ["RB"], "options": {}, "env": {}}
                for name in ["first", "second"]
            ]
        },
    }


def test_resume_skips_verified_step_and_retries_failed_or_corrupt_output(tmp_path, monkeypatch):
    manifest = minimal_manifest()
    unit = {"id": "local", "position": None, "resource": "local", "steps": ["first", "second"]}
    journal = Journal(tmp_path / "journal")
    calls = []

    def launch(argv, **kwargs):
        name = argv[argv.index("--step") + 1]
        calls.append(name)
        code = 1 if calls == ["first", "second"] else 0
        if not code:
            atomic_json(Path(argv[argv.index("--output") + 1]) / "result.json", {"metric": 1})
        return Mock(wait=Mock(return_value=code), poll=Mock(return_value=code))

    monkeypatch.setattr(worker, "verify_runtime", lambda *a: None)
    monkeypatch.setattr(worker.subprocess, "Popen", launch)
    directory = tmp_path / "unit"
    args = dict(data_dir=tmp_path, directory=directory)
    assert worker.run_unit(manifest, unit, journal, **args) == 1
    assert worker.run_unit(manifest, unit, journal, **args) == 0
    assert calls == ["first", "second", "second"]
    (directory / "steps/first/result.json").write_text("tampered")
    assert worker.run_unit(manifest, unit, journal, **args) == 0
    assert calls == ["first", "second", "second", "first"]
    progress = json.loads((journal.root / "units/local/progress.json").read_text())
    assert all(s["state"] == "SUCCEEDED" for s in progress["steps"].values())


def test_child_cannot_inherit_unfrozen_model_or_dispatch_overrides(tmp_path, monkeypatch):
    manifest = minimal_manifest()
    monkeypatch.setenv("FF_NN_FIXED_EPOCHS", "900")
    monkeypatch.setenv("FF_TUNE_ABLATE_MOD", "src.tuning.unrelated")
    monkeypatch.setenv("FF_NEW_NUMERICAL_FLAG", "1")
    env = worker.child_environment(
        manifest,
        manifest["spec"]["steps"][0],
        {"id": "local", "resource": "local"},
        tmp_path,
        tmp_path,
    )
    assert env["FF_NN_FIXED_EPOCHS"] == "2"
    assert "FF_TUNE_ABLATE_MOD" not in env
    assert "FF_NEW_NUMERICAL_FLAG" not in env
    assert env["FF_FRESH"] == "1"
    assert env["FF_CACHE_DIR"] == str(tmp_path / "raw")


def test_batch_preserves_pinned_native_thread_defaults_and_applies_explicit_overrides(
    tmp_path, monkeypatch
):
    manifest = minimal_manifest()
    manifest.update(backend="batch", bucket="bucket")
    manifest["execution_environment"] = {"OMP_NUM_THREADS": "2"}
    for name in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        monkeypatch.setenv(name, "1")
    env = worker.child_environment(
        manifest,
        manifest["spec"]["steps"][0],
        {"id": "RB-gpu", "resource": "gpu"},
        tmp_path,
        tmp_path,
    )
    assert (
        env["OPENBLAS_NUM_THREADS"] == env["MKL_NUM_THREADS"] == env["NUMEXPR_NUM_THREADS"] == "1"
    )
    assert env["OMP_NUM_THREADS"] == "2"
    assert env["FF_DEVICE"] == "cuda"


def _reserve_trial_worker(db_path, limit):
    from src.tuning.study_checkpoint import claim_trial, run_claimed_trial

    study = optuna.load_study(study_name="budget", storage=f"sqlite:///{db_path}")
    while (trial := claim_trial(study, limit, db_path)) is not None:

        def objective(trial):
            if trial.number % 2:
                raise optuna.TrialPruned()
            return 1.0

        run_claimed_trial(study, trial, objective)


def test_parallel_mps_reservations_cannot_overrun_attempt_limit(tmp_path):
    import multiprocessing

    from src.tuning.study_checkpoint import claim_trial

    path = tmp_path / "budget.db"
    study = optuna.create_study(study_name="budget", storage=f"sqlite:///{path}")
    complete = study.ask()
    study.tell(complete, 1.0)
    failed = study.ask()
    study.tell(failed, state=optuna.trial.TrialState.FAIL)
    assert claim_trial(study, 2, path) is None
    processes = [
        multiprocessing.get_context("spawn").Process(
            target=_reserve_trial_worker, args=(str(path), 5)
        )
        for _ in range(2)
    ]
    for process in processes:
        process.start()
    try:
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
    assert len(study.trials) == 5
    assert any(trial.state == optuna.trial.TrialState.PRUNED for trial in study.trials)


def test_sqlite_backup_closes_both_handles_before_returning(tmp_path, monkeypatch):
    import src.tuning.study_checkpoint as checkpoint

    path = tmp_path / "live.db"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE evidence (value INTEGER)")
    original = sqlite3.connect
    opened = []

    def connect(*args, **kwargs):
        conn = original(*args, **kwargs)
        opened.append(conn)
        return conn

    monkeypatch.setattr(checkpoint.sqlite3, "connect", connect)
    snapshot = Path(checkpoint.sqlite_backup(path))
    try:
        assert len(opened) == 2
        for conn in opened:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")
    finally:
        snapshot.unlink()


def test_batch_ab_completion_uses_the_existing_s3_client(tmp_path, monkeypatch):
    import boto3

    from src.tuning import ab_batch, ab_harness, launch_ab

    manifest = minimal_manifest()
    manifest.update(backend="batch", bucket="bucket", region="us-east-1")
    step = {
        "id": "ab",
        "kind": "ab",
        "positions": ["RB"],
        "options": {"seeds": [42]},
        "spec": "src.tuning.ab_exact_reuse",
        "env": {},
    }
    source = tmp_path / "inputs"
    source.mkdir()
    client = Mock()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FF_CAMPAIGN_UNIT", "RB-gpu")
    monkeypatch.setenv("FF_DEVICE", "cpu")
    monkeypatch.setattr(worker, "verify_runtime", lambda *args: None)
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    monkeypatch.setattr(ab_batch, "run_batch_entry", lambda pos: None)
    monkeypatch.setattr(ab_harness, "aggregate", lambda spec, rows: {"ok": len(rows)})

    def collect(spec, *, bucket, s3_prefix, run_id, s3_client):
        assert s3_client is client
        return [{"ok": True}]

    monkeypatch.setattr(launch_ab, "collect_results", collect)
    output = tmp_path / "output"
    worker.execute_step(manifest, step, source, output)
    assert json.loads((output / "result.json").read_text()) == {"ok": 1}
