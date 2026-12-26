"""Unit tests for src.tuning.ablation_runner."""

from __future__ import annotations

import json
import os
import sys
import types

import pytest

from src.tuning import _execution
from src.tuning import ablation_runner as ar

pytestmark = pytest.mark.unit


def _ok_job(job: ar.AblationJob) -> dict:
    print(f"running {job.position} {job.variant}")
    return {
        "metrics": {"value": float(job.seed), "nested": {"mae": float(job.seed) + 0.5}},
        "timings": {"elapsed": float(job.seed) / 10.0},
        "metadata": {"seen_variant": job.variant},
    }


def _bad_job(job: ar.AblationJob) -> dict:
    raise RuntimeError(f"boom {job.variant}")


def _job(seed: int, variant: str = "baseline", run_fn=_ok_job) -> ar.AblationJob:
    return ar.AblationJob(
        position="QB",
        seed=seed,
        variant=variant,
        run_fn=run_fn,
        base_cfg={"x": 1},
        metadata={"run_kind": "test"},
    )


def test_parse_seed_list_and_variant_selection():
    assert ar.parse_seed_list("42, 7,123") == [42, 7, 123]
    with pytest.raises(ValueError, match="at least one seed"):
        ar.parse_seed_list("")

    parser = ar.ablation_parser("example", {"baseline": {}, "alt": {}}, log_dir=None)
    assert parser.parse_args([]).variants == ["baseline", "alt"]
    assert parser.parse_args(["--variants", "alt"]).variants == ["alt"]
    with pytest.raises(SystemExit):
        parser.parse_args(["--variants", "missing"])


def test_run_grid_serial_preserves_order_and_metadata():
    results = ar.run_grid([_job(2, "a"), _job(1, "b")])

    assert [(r.seed, r.variant) for r in results] == [(2, "a"), (1, "b")]
    assert results[0].metrics["value"] == 2.0
    assert results[0].timings["elapsed"] == 0.2
    assert results[0].metadata["run_kind"] == "test"
    assert results[0].metadata["seen_variant"] == "a"


def test_run_grid_captures_job_errors():
    result = ar.run_grid([_job(42, "bad", _bad_job)])[0]

    assert result.error == "RuntimeError: boom bad"
    assert result.metrics == {}
    assert "traceback" in result.metadata


def test_run_grid_can_capture_job_logs(tmp_path):
    result = ar.run_grid([_job(42, "logged")], log_dir=str(tmp_path), progress=True)[0]

    log_path = result.metadata["log_path"]
    assert log_path.startswith(str(tmp_path))
    with open(log_path) as f:
        assert "running QB logged" in f.read()


def test_run_grid_writes_job_errors_to_logs(tmp_path):
    result = ar.run_grid([_job(42, "bad", _bad_job)], log_dir=str(tmp_path))[0]

    log_path = result.metadata["log_path"]
    with open(log_path) as f:
        text = f.read()

    assert result.error == "RuntimeError: boom bad"
    assert "=== Job error ===" in text
    assert "RuntimeError: boom bad" in text


def test_run_grid_parallel_path_can_preserve_or_completion_order(monkeypatch):
    options = []

    def shared_executor(tasks, execute, **kwargs):
        options.append(kwargs)
        selected = tasks if kwargs["preserve_order"] else list(reversed(tasks))
        return [execute(task) for task in selected]

    monkeypatch.setattr(ar, "run_tasks", shared_executor)
    jobs = [_job(1, "a"), _job(2, "b")]
    preserved = ar.run_grid(jobs, max_workers=2, preserve_order=True)
    completed = ar.run_grid(jobs, max_workers=2, preserve_order=False)
    assert [(r.seed, r.variant) for r in preserved] == [(1, "a"), (2, "b")]
    assert [(r.seed, r.variant) for r in completed] == [(2, "b"), (1, "a")]
    assert [o["max_workers"] for o in options] == [2, 2]


def test_mean_std_and_paired_deltas():
    results = ar.run_grid(
        [
            _job(1, "baseline"),
            _job(1, "alt"),
            _job(2, "baseline"),
            _job(2, "alt"),
        ]
    )
    # Make alt worse by one point on both paired seeds.
    adjusted = []
    for result in results:
        metrics = dict(result.metrics)
        if result.variant == "alt":
            metrics["value"] += 1.0
        adjusted.append(
            ar.AblationResult(
                result.position,
                result.seed,
                result.variant,
                metrics,
                result.timings,
                result.metadata,
            )
        )

    assert ar.mean_std([1.0, 3.0]) == {"mean": 2.0, "std": pytest.approx(1.41421356), "n": 2}
    assert ar.paired_deltas(
        adjusted,
        variant="alt",
        baseline_variant="baseline",
        metric_key="value",
        position="QB",
    ) == [1.0, 1.0]


def test_format_dry_run_table_contains_grouped_counts():
    text = ar.format_dry_run_table([_job(1, "baseline"), _job(2, "alt")])

    assert "Planned ablation jobs: 2" in text
    assert "QB" in text
    assert "alt,baseline" in text


def _patch_jobs_platform(monkeypatch, *, cuda, backend="cuda", cpus=32, phys=16):
    # resolve_max_workers now delegates to ab_harness.resolve_jobs, which reads
    # cuda_enabled() + detect_platform() + physical_cores() — mock all three.
    monkeypatch.delenv("FF_AB_JOBS", raising=False)
    monkeypatch.setattr("src.shared.utils.cuda_enabled", lambda: cuda)
    monkeypatch.setattr(
        "src.shared.platform_detect.detect_platform",
        lambda: types.SimpleNamespace(backend=backend, cpu_count=cpus),
    )
    monkeypatch.setattr("src.benchmarking.parallel_train.physical_cores", lambda: list(range(phys)))


def test_resolve_max_workers_auto_uses_many_core_cuda(monkeypatch):
    _patch_jobs_platform(monkeypatch, cuda=True)
    assert ar.resolve_max_workers("auto", job_count=20) == 6  # share the one GPU (#670)
    assert ar.resolve_max_workers("auto", job_count=3) == 3


def test_resolve_max_workers_auto_parallel_on_many_core_cpu(monkeypatch):
    # Unified with the A/B harness: 'auto' now fans out across physical cores on the CPU
    # box (it used to stay serial). Timing ablations should pass --max-workers 1.
    _patch_jobs_platform(monkeypatch, cuda=False, backend="cpu", cpus=32, phys=16)
    assert ar.resolve_max_workers("auto", job_count=20) == 16  # one per physical core
    assert ar.resolve_max_workers("auto", job_count=5) == 5  # clamped to job count
    assert ar.resolve_max_workers("2", job_count=20) == 2  # explicit honoured
    with pytest.raises(ValueError, match="max_workers"):
        ar.resolve_max_workers("0", job_count=20)


def test_resolve_max_workers_env_override(monkeypatch):
    _patch_jobs_platform(monkeypatch, cuda=True)
    monkeypatch.setenv("FF_AB_JOBS", "3")  # shared override with the A/B harness
    assert ar.resolve_max_workers("auto", job_count=20) == 3


def test_run_grid_isolates_pos_outputs(tmp_path, monkeypatch):
    # A real data/ dir makes run_grid output-isolate each job: a job writing the hardcoded
    # {pos}/outputs must land in a tmp cwd, never clobber the served artifacts.
    (tmp_path / "data" / "splits").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    seen = {}

    def writer(job):
        seen["cwd"] = os.getcwd()
        os.makedirs("qb/outputs/models", exist_ok=True)
        with open("qb/outputs/models/sentinel.txt", "w") as f:
            f.write("x")
        assert os.path.isdir("data/splits")  # data symlinked into the isolated cwd
        return {"metrics": {"v": 1.0}, "timings": {}, "metadata": {}}

    results = ar.run_grid([_job(1, run_fn=writer)], max_workers=1)
    assert results[0].error is None
    assert seen["cwd"] != str(tmp_path)  # ran in an isolated tmp dir
    assert os.getcwd() == str(tmp_path)  # cwd restored
    assert not (tmp_path / "qb").exists()  # served {pos}/outputs untouched


def test_cap_worker_threads_bounds_lgbm_only_under_fanout(monkeypatch):
    # Serial leaves LGBM_N_JOBS to the env (one run uses all cores); fan-out bounds it per
    # worker so N workers don't oversubscribe LightGBM (BLAS/OMP are always pinned to 1).
    monkeypatch.setenv("LGBM_N_JOBS", "_restore_")  # registered for teardown restore
    monkeypatch.delenv("LGBM_N_JOBS", raising=False)
    ar._cap_worker_threads()
    assert "LGBM_N_JOBS" not in os.environ
    assert os.environ["OMP_NUM_THREADS"] == "1"
    ar._cap_worker_threads(lgbm_n_jobs=4)
    assert os.environ["LGBM_N_JOBS"] == "4"


@pytest.mark.parametrize(
    ("module", "flags", "count"),
    [
        ("attn_arch", ["--position", "RB", "--seeds", "42,43"], 18),
        ("attn_arch", ["--variants", "alibi,seqdrop"], 3),
        ("batch_lr", [], 90),
        ("batch_lr", ["--ridge-sentinel-preflight", "--positions", "QB", "RB"], 34),
        ("injury_features", [], 8),
        ("min_games", ["--variants", "thr1"], 4),
        ("rb_gate", ["--seeds", "42,43", "--variants", "A,C"], 4),
        ("ridge_pca", [], 16),
        ("ridge_pca", ["--positions", "QB", "--variants", "none,pca55"], 2),
    ],
)
def test_eager_dry_runs_preserve_experiment_grids(module, flags, count, monkeypatch, capsys):
    import importlib

    def unexpected(*args, **kwargs):
        pytest.fail("dry run attempted training or history write")

    monkeypatch.setattr(ar, "run_grid", unexpected)
    monkeypatch.setattr(ar, "append_ablation_run", unexpected)
    importlib.import_module(f"src.tuning.ablate_{module}").main(["--dry-run", *flags])
    out = capsys.readouterr().out
    assert f"Planned ablation jobs: {count}\n" in out
    assert "Experiment workers:" in out


@pytest.mark.parametrize(
    ("module", "variant"),
    [("ridge_pca", "pca55"), ("batch_lr", "b2_lr1"), ("injury_features", "without")],
)
def test_required_baseline_validated_before_dispatch(module, variant):
    import importlib

    with pytest.raises(SystemExit, match="2"):
        importlib.import_module(f"src.tuning.ablate_{module}").main(
            ["--dry-run", "--variants", variant]
        )


def test_experiment_records_failures_before_propagating(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    parser = ar.ablation_parser("example", {"baseline": {}}, log_dir=None, positions=["QB"])
    args = parser.parse_args(["--max-workers", "1", "--seeds", "42,43"])
    results = ar.run_experiment(parser, args, [_job(42), _job(43, run_fn=_bad_job)])
    with pytest.raises(SystemExit, match="1"):
        ar.finish_experiment("unit_ablation", args, results, summary={"QB": {"ok": False}})
    (path,) = (tmp_path / "benchmark_history" / "ablations").glob("*.json")
    payload = json.loads(path.read_text())
    assert payload["kind"] == "ablation"
    assert payload["name"] == "unit_ablation"
    assert payload["summary"] == {"QB": {"ok": False}}
    assert payload["max_workers"] == 1
    assert payload["seeds"] == [42, 43]
    assert payload["positions"] == ["QB"]
    assert payload["variants"] == ["baseline"]
    assert payload["results"][0]["position"] == "QB"
    assert payload["results"][0]["metrics"]["value"] == 42.0
    assert "boom" in payload["results"][1]["error"]
